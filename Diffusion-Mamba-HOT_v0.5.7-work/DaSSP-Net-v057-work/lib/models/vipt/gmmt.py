"""Two-condition feature diffusion for DaSSP-Net search features.

The frozen DaSSP backbone supplies an RGB feature, a spectral prompt, and the
original fused search feature. The latter is the diffusion training target.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def cosine_alpha_bar(timesteps):
    steps = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    values = torch.cos(((steps / timesteps) + 0.008) / 1.008 * math.pi / 2) ** 2
    values = values / values[0]
    betas = (1 - values[1:] / values[:-1]).clamp(0, 0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def timestep_embedding(timesteps, channels):
    half = channels // 2
    scale = math.log(10000) / max(half - 1, 1)
    frequencies = torch.exp(-scale * torch.arange(half, device=timesteps.device))
    angles = timesteps.float()[:, None] * frequencies[None]
    embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
    if channels % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_channels, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Conv2d(in_channels, out_channels, 1)
                     if in_channels != out_channels else nn.Identity())

    def forward(self, x, time_embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(time_embedding))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ConditionalUNet(nn.Module):
    """U-shaped predictor conditioned on exactly RGB and spectral features."""

    def __init__(self, feature_channels, width, condition_channels=None):
        super().__init__()
        if width % 8:
            raise ValueError("GMMT width must be divisible by 8")
        if condition_channels is None:
            condition_channels = feature_channels
        self.width = width
        self.time_mlp = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(),
                                      nn.Linear(width * 4, width))
        self.input_conv = nn.Conv2d(feature_channels + 2 * condition_channels, width, 1)
        self.high = ResidualBlock(width, width, width)
        self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.mid = ResidualBlock(width * 2, width * 2, width)
        self.down2 = nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1)
        self.low = ResidualBlock(width * 2, width * 2, width)
        self.up1 = ResidualBlock(width * 4, width * 2, width)
        self.up2 = ResidualBlock(width * 3, width, width)
        self.output_norm = nn.GroupNorm(8, width)
        self.output_conv = nn.Conv2d(width, feature_channels, 1)

    def forward(self, noisy_fused, rgb, spectral_prompt, timesteps):
        if noisy_fused.shape[0] != rgb.shape[0] or rgb.shape != spectral_prompt.shape or \
                noisy_fused.shape[-2:] != rgb.shape[-2:]:
            raise ValueError("GMMT fused, RGB, and spectral features must have matching batches and grids")
        # DaSSP's spectral prompt has a much smaller scale than RGB patch tokens.
        # Normalize each condition separately before the original 3C concatenation.
        rgb = F.group_norm(rgb, 1, eps=1e-8)
        spectral_prompt = F.group_norm(spectral_prompt, 1, eps=1e-8)
        time = self.time_mlp(timestep_embedding(timesteps, self.width).to(noisy_fused.dtype))
        h0 = self.high(self.input_conv(torch.cat((noisy_fused, rgb, spectral_prompt), dim=1)), time)
        h1 = self.mid(self.down1(h0), time)
        h2 = self.low(self.down2(h1), time)
        h = self.up1(torch.cat((F.interpolate(h2, size=h1.shape[-2:], mode="nearest"), h1), dim=1), time)
        h = self.up2(torch.cat((F.interpolate(h, size=h0.shape[-2:], mode="nearest"), h0), dim=1), time)
        return self.output_conv(F.silu(self.output_norm(h)))


class ConditionalFeatureDiffusion(nn.Module):
    """GMMT feature-space diffusion with two explicit modality conditions."""

    def __init__(self, feature_channels=768, width=128, timesteps=1000, sample_steps=1):
        super().__init__()
        if not 1 <= sample_steps <= timesteps:
            raise ValueError("sample_steps must be between 1 and timesteps")
        self.timesteps = timesteps
        self.sample_steps = sample_steps
        self.denoiser = ConditionalUNet(feature_channels, width)
        self.register_buffer("alpha_bar", cosine_alpha_bar(timesteps))

    def training_step(self, fused, rgb, spectral_prompt):
        """Predict x0; compute GMMT's equivalent noise prediction loss."""
        # alpha_bar near t=0 rounds to 1 in FP16, making the noise denominator zero.
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused, rgb, spectral_prompt = fused.float(), rgb.float(), spectral_prompt.float()
            batch = fused.shape[0]
            times = torch.randint(self.timesteps, (batch,), device=fused.device)
            alpha = self.alpha_bar[times][:, None, None, None]
            noise = torch.randn_like(fused)
            noisy = alpha.sqrt() * fused + (1 - alpha).sqrt() * noise
            predicted_fused = self.denoiser(noisy, rgb, spectral_prompt, times)
            predicted_noise = (noisy - alpha.sqrt() * predicted_fused) / (1 - alpha).sqrt()
            return predicted_fused, F.mse_loss(predicted_noise, noise)

    def training_step_terminal_x0(self, fused, rgb, spectral_prompt):
        """Train the head on the exact one-step inference distribution.

        The terminal branch starts from standard normal noise at t=T-1, just
        like sample(...). A second random-t branch keeps the full diffusion
        trajectory supervised with an unweighted x0 reconstruction loss.
        """
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused, rgb, spectral_prompt = fused.float(), rgb.float(), spectral_prompt.float()
            batch = fused.shape[0]
            terminal_time = torch.full((batch,), self.timesteps - 1,
                                       device=fused.device, dtype=torch.long)
            terminal_feature = self.denoiser(torch.randn_like(fused), rgb,
                                             spectral_prompt, terminal_time)
            terminal_loss = F.mse_loss(terminal_feature, fused)

            times = torch.randint(self.timesteps, (batch,), device=fused.device)
            alpha = self.alpha_bar[times][:, None, None, None]
            noise = torch.randn_like(fused)
            noisy = alpha.sqrt() * fused + (1 - alpha).sqrt() * noise
            random_feature = self.denoiser(noisy, rgb, spectral_prompt, times)
            random_loss = F.mse_loss(random_feature, fused)
            return terminal_feature, terminal_loss + random_loss, terminal_loss, random_loss

    def sample(self, rgb, spectral_prompt):
        """DDIM sampling with eta=1, matching GMMT's stochastic reverse process."""
        if rgb.shape != spectral_prompt.shape:
            raise ValueError("RGB and spectral prompt features must have identical shapes")
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            rgb, spectral_prompt = rgb.float(), spectral_prompt.float()
            x = torch.randn_like(rgb)
            times = torch.linspace(self.timesteps - 1, -1, self.sample_steps + 1).round().long().tolist()
            for current, following in zip(times[:-1], times[1:]):
                t = torch.full((rgb.shape[0],), current, device=rgb.device, dtype=torch.long)
                predicted_fused = self.denoiser(x, rgb, spectral_prompt, t)
                if following < 0:
                    return predicted_fused
                alpha = self.alpha_bar[current]
                next_alpha = self.alpha_bar[following]
                predicted_noise = (x - alpha.sqrt() * predicted_fused) / (1 - alpha).sqrt()
                sigma = ((1 - alpha / next_alpha) * (1 - next_alpha) / (1 - alpha)).clamp_min(0).sqrt()
                c = (1 - next_alpha - sigma.square()).clamp_min(0).sqrt()
                x = next_alpha.sqrt() * predicted_fused + c * predicted_noise + sigma * torch.randn_like(x)
        raise RuntimeError("GMMT sampling did not reach its final step")

    def predict_x0(self, noisy, rgb, spectral_prompt, times, reference=None):
        return self.denoiser(noisy, rgb, spectral_prompt, times)
