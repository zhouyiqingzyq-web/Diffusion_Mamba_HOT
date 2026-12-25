"""Target-conditioned two-modality feature generation for DaSSP-Net.

The inference path uses only RGB/HSI template and search features plus the
first-frame target box. The frozen fused feature is a training target only.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .gmmt import ConditionalUNet, cosine_alpha_bar


def bbox_mask(boxes, size, minimum_width=1):
    """Rasterize normalized xywh boxes on a square feature grid."""
    if boxes is None or boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Target-aware GMMT requires normalized xywh boxes")
    boxes = boxes.float()
    coords = (torch.arange(size, device=boxes.device, dtype=boxes.dtype) + 0.5) / size
    left, top, width, height = boxes.unbind(-1)
    center_x = left + width / 2
    center_y = top + height / 2
    inside_x = (coords[None, :] >= left[:, None]) & (coords[None, :] < (left + width)[:, None])
    inside_y = (coords[None, :] >= top[:, None]) & (coords[None, :] < (top + height)[:, None])
    mask = inside_y[:, :, None] & inside_x[:, None, :]
    # Tiny objects still need enough template tokens for useful correlation.
    for sample in range(boxes.shape[0]):
        if mask[sample].sum() < minimum_width * minimum_width:
            ix = int((center_x[sample] * size).clamp(0, size - 1).item())
            iy = int((center_y[sample] * size).clamp(0, size - 1).item())
            x0 = min(max(ix - minimum_width // 2, 0), size - minimum_width)
            y0 = min(max(iy - minimum_width // 2, 0), size - minimum_width)
            mask[sample] = False
            mask[sample, y0:y0 + minimum_width, x0:x0 + minimum_width] = True
    return mask


class TemplateMatcher(nn.Module):
    """Match a search modality to its own first-frame target features."""

    def __init__(self, input_channels=768, condition_channels=128):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(input_channels, condition_channels, 1),
                                     nn.GroupNorm(8, condition_channels), nn.SiLU())
        self.fuse = nn.Sequential(nn.Conv2d(2 * condition_channels + 1, condition_channels, 3, padding=1),
                                  nn.GroupNorm(8, condition_channels), nn.SiLU(),
                                  nn.Conv2d(condition_channels, condition_channels, 3, padding=1))

    def forward(self, template, search, target_mask):
        z = self.project(template)
        x = self.project(search)
        batch, channels, height, width = x.shape
        z_tokens = z.flatten(2).transpose(1, 2)
        x_tokens = x.flatten(2).transpose(1, 2)
        roi = target_mask.flatten(1)
        query = F.normalize(x_tokens, dim=-1)
        key = F.normalize(z_tokens, dim=-1)
        logits = 10.0 * torch.matmul(query, key.transpose(1, 2))
        logits = logits.masked_fill(~roi[:, None, :], -1e4)
        matched = torch.matmul(logits.softmax(dim=-1), z_tokens)
        roi_count = roi.sum(dim=1, keepdim=True).clamp_min(1)
        prototype = (z_tokens * roi[:, :, None]).sum(dim=1) / roi_count
        similarity = (query * F.normalize(prototype, dim=-1)[:, None, :]).sum(dim=-1)
        matched = matched.transpose(1, 2).reshape(batch, channels, height, width)
        similarity = similarity.view(batch, 1, height, width)
        return x + self.fuse(torch.cat((x, matched, similarity), dim=1))


class TargetAwareFeatureGenerator(nn.Module):
    """Two target-aware conditions, a deterministic reference, and diffusion residual."""

    def __init__(self, feature_channels=768, condition_channels=128, width=128,
                 timesteps=1000, sample_steps=1, mode="reference"):
        super().__init__()
        if mode not in ("reference", "residual"):
            raise ValueError(f"Unknown target-aware GMMT mode: {mode}")
        if not 1 <= sample_steps <= timesteps:
            raise ValueError("sample_steps must be between 1 and timesteps")
        self.mode = mode
        self.timesteps = timesteps
        self.sample_steps = sample_steps
        self.rgb_matcher = TemplateMatcher(feature_channels, condition_channels)
        self.spectral_matcher = TemplateMatcher(feature_channels, condition_channels)
        self.reference = nn.Sequential(
            nn.Conv2d(2 * condition_channels, 2 * condition_channels, 3, padding=1),
            nn.GroupNorm(8, 2 * condition_channels), nn.SiLU(),
            nn.Conv2d(2 * condition_channels, feature_channels, 1))
        self.denoiser = ConditionalUNet(feature_channels, width, condition_channels)
        nn.init.zeros_(self.denoiser.output_conv.weight)
        nn.init.zeros_(self.denoiser.output_conv.bias)
        self.register_buffer("alpha_bar", cosine_alpha_bar(timesteps))
        if mode == "reference":
            self.denoiser.requires_grad_(False)
        else:
            # Preserve the validated deterministic condition path during
            # residual training. Only the denoiser and tracking head adapt.
            self.rgb_matcher.requires_grad_(False)
            self.spectral_matcher.requires_grad_(False)
            self.reference.requires_grad_(False)

    def condition_features(self, rgb_template, rgb_search, spectral_template,
                           spectral_search, template_bbox, strict_rgb_only=False):
        if rgb_template.shape[-2:] != spectral_template.shape[-2:] or \
                rgb_search.shape[-2:] != spectral_search.shape[-2:]:
            raise ValueError("RGB and spectral template/search grids must match")
        mask = bbox_mask(template_bbox, rgb_template.shape[-1], minimum_width=2)
        rgb = self.rgb_matcher(rgb_template, rgb_search, mask)
        spectral = (torch.zeros_like(rgb) if strict_rgb_only else
                    self.spectral_matcher(spectral_template, spectral_search, mask))
        reference = self.reference(torch.cat((rgb, spectral), dim=1))
        return rgb, spectral, reference

    def predict_x0(self, noisy, rgb, spectral, times, reference):
        if self.mode == "reference":
            return reference
        return reference + self.denoiser(noisy, rgb, spectral, times)

    @staticmethod
    def structured_loss(predicted, target, search_bbox, sample_weight=None,
                        foreground_valid=None):
        mask = bbox_mask(search_bbox, target.shape[-1]).to(target.dtype)[:, None]
        error = (predicted - target).square().mean(dim=1, keepdim=True)
        global_loss = error.flatten(1).mean(dim=1)
        foreground_loss = (error * mask).flatten(1).sum(dim=1) / mask.flatten(1).sum(dim=1)
        pred_energy = predicted.square().mean(dim=1, keepdim=True).add(1e-8).sqrt()
        target_energy = target.square().mean(dim=1, keepdim=True).add(1e-8).sqrt()
        energy_loss = (pred_energy - target_energy).abs().flatten(1).mean(dim=1)
        horizontal = ((pred_energy[..., 1:] - pred_energy[..., :-1]) -
                      (target_energy[..., 1:] - target_energy[..., :-1])).abs().flatten(1).mean(dim=1)
        vertical = ((pred_energy[..., 1:, :] - pred_energy[..., :-1, :]) -
                    (target_energy[..., 1:, :] - target_energy[..., :-1, :])).abs().flatten(1).mean(dim=1)
        spatial_loss = energy_loss + 0.5 * (horizontal + vertical)
        if sample_weight is None:
            sample_weight = torch.ones_like(global_loss)
        if foreground_valid is not None:
            valid = foreground_valid.reshape(-1).to(global_loss.dtype)
            foreground_term = (foreground_loss * sample_weight * valid).sum() / valid.sum().clamp_min(1)
        else:
            foreground_term = (foreground_loss * sample_weight).mean()
        return {"global": (global_loss * sample_weight).mean(),
                "foreground": foreground_term,
                "spatial": (spatial_loss * sample_weight).mean()}

    @staticmethod
    def combine_loss(parts):
        return parts["global"] + parts["foreground"] + 0.2 * parts["spatial"]

    def training_step_target(self, fused, rgb, spectral, reference, search_bbox,
                             foreground_valid=None):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused, rgb, spectral, reference = fused.float(), rgb.float(), spectral.float(), reference.float()
            if self.mode == "reference":
                parts = self.structured_loss(reference, fused, search_bbox,
                                             foreground_valid=foreground_valid)
                return reference, self.combine_loss(parts), parts

            batch = fused.shape[0]
            terminal_time = torch.full((batch,), self.timesteps - 1, device=fused.device, dtype=torch.long)
            generated = self.predict_x0(torch.randn_like(fused), rgb, spectral, terminal_time, reference)
            terminal = self.structured_loss(generated, fused, search_bbox,
                                            foreground_valid=foreground_valid)

            times = torch.randint(self.timesteps, (batch,), device=fused.device)
            alpha = self.alpha_bar[times][:, None, None, None]
            noisy = alpha.sqrt() * fused + (1 - alpha).sqrt() * torch.randn_like(fused)
            random_generated = self.predict_x0(noisy, rgb, spectral, times, reference)
            snr = self.alpha_bar[times] / (1 - self.alpha_bar[times]).clamp_min(1e-8)
            random_weight = 0.25 * (1 + snr.clamp(max=4))
            random_parts = self.structured_loss(random_generated, fused, search_bbox,
                                                random_weight, foreground_valid)
            parts = {**{f"terminal_{key}": value for key, value in terminal.items()},
                     **{f"random_{key}": value for key, value in random_parts.items()}}
            return generated, self.combine_loss(terminal) + self.combine_loss(random_parts), parts

    def training_feature_only(self, rgb, spectral, reference):
        """Differentiable one-step feature for frames with tracking loss only."""
        with torch.autocast(device_type=reference.device.type, enabled=False):
            rgb, spectral, reference = rgb.float(), spectral.float(), reference.float()
            if self.mode == 'reference':
                return reference
            terminal_time = torch.full((reference.shape[0],), self.timesteps - 1,
                                       device=reference.device, dtype=torch.long)
            return self.predict_x0(torch.randn_like(reference), rgb, spectral,
                                   terminal_time, reference)

    def sample(self, rgb, spectral, reference, ensemble_size=1):
        if ensemble_size < 1:
            raise ValueError("ensemble_size must be positive")
        with torch.autocast(device_type=reference.device.type, enabled=False):
            rgb, spectral, reference = rgb.float(), spectral.float(), reference.float()
            if self.mode == "reference":
                return reference
            batch = reference.shape[0]
            if ensemble_size > 1:
                rgb = rgb.repeat_interleave(ensemble_size, dim=0)
                spectral = spectral.repeat_interleave(ensemble_size, dim=0)
                reference = reference.repeat_interleave(ensemble_size, dim=0)
            x = torch.randn_like(reference)
            times = torch.linspace(self.timesteps - 1, -1, self.sample_steps + 1).round().long().tolist()
            for current, following in zip(times[:-1], times[1:]):
                timestep = torch.full((x.shape[0],), current, device=x.device, dtype=torch.long)
                predicted = self.predict_x0(x, rgb, spectral, timestep, reference)
                if following < 0:
                    return (predicted.reshape(batch, ensemble_size, *predicted.shape[1:]).mean(dim=1)
                            if ensemble_size > 1 else predicted)
                alpha = self.alpha_bar[current]
                next_alpha = self.alpha_bar[following]
                noise = (x - alpha.sqrt() * predicted) / (1 - alpha).sqrt()
                sigma = ((1 - alpha / next_alpha) * (1 - next_alpha) / (1 - alpha)).clamp_min(0).sqrt()
                x = next_alpha.sqrt() * predicted + (1 - next_alpha - sigma.square()).clamp_min(0).sqrt() * noise
                x = x + sigma * torch.randn_like(x)
        raise RuntimeError("Target-aware GMMT sampling did not reach its final step")
