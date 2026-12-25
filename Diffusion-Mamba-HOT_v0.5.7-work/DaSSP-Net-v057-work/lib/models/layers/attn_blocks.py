import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import Mlp, DropPath, trunc_normal_, lecun_normal_

from lib.models.layers.attn import Attention
from lib.models.vipt.spectral_tmoe import LinearWithTMoE, QKVWithTMoE

def candidate_elimination_prompt(tokens: torch.Tensor, lens_t: int, global_index: torch.Tensor):
    # tokens: actually prompt_parameters
    tokens_t = tokens[:, :lens_t]
    tokens_s = tokens[:, lens_t:]

    B, L, C = tokens_s.shape
    attentive_tokens = tokens_s.gather(dim=1, index=global_index.unsqueeze(-1).expand(B, -1, C))
    tokens_new = torch.cat([tokens_t, attentive_tokens], dim=1)

    return tokens_new


def candidate_elimination(attn: torch.Tensor, tokens: torch.Tensor, lens_t: int, keep_ratio: float, global_index: torch.Tensor, box_mask_z: torch.Tensor):
    """
    Eliminate potential background candidates for computation reduction and noise cancellation.
    Args:
        attn (torch.Tensor): [B, num_heads, L_t + L_s, L_t + L_s], attention weights
        tokens (torch.Tensor):  [B, L_t + L_s, C], template and search region tokens
        lens_t (int): length of template
        keep_ratio (float): keep ratio of search region tokens (candidates)
        global_index (torch.Tensor): global index of search region tokens
        box_mask_z (torch.Tensor): template mask used to accumulate attention weights

    Returns:
        tokens_new (torch.Tensor): tokens after candidate elimination
        keep_index (torch.Tensor): indices of kept search region tokens
        removed_index (torch.Tensor): indices of removed search region tokens
    """
    lens_s = attn.shape[-1] - lens_t
    bs, hn, _, _ = attn.shape

    lens_keep = math.ceil(keep_ratio * lens_s)
    if lens_keep == lens_s:
        return tokens, global_index, None, None

    attn_t = attn[:, :, :lens_t, lens_t:]

    if box_mask_z is not None:
        box_mask_z = box_mask_z.unsqueeze(1).unsqueeze(-1).expand(-1, attn_t.shape[1], -1, attn_t.shape[-1])
        # attn_t = attn_t[:, :, box_mask_z, :]
        attn_t = attn_t[box_mask_z]
        attn_t = attn_t.view(bs, hn, -1, lens_s)
        attn_t = attn_t.mean(dim=2).mean(dim=1)  # B, H, L-T, L_s --> B, L_s
    else:
        attn_t = attn_t.mean(dim=2).mean(dim=1)  # B, H, L-T, L_s --> B, L_s

    # use sort instead of topk, due to the speed issue
    # https://github.com/pytorch/pytorch/issues/22812
    sorted_attn, indices = torch.sort(attn_t, dim=1, descending=True)

    topk_attn, topk_idx = sorted_attn[:, :lens_keep], indices[:, :lens_keep]
    non_topk_attn, non_topk_idx = sorted_attn[:, lens_keep:], indices[:, lens_keep:]

    keep_index = global_index.gather(dim=1, index=topk_idx)
    removed_index = global_index.gather(dim=1, index=non_topk_idx)

    # separate template and search tokens
    tokens_t = tokens[:, :lens_t]
    tokens_s = tokens[:, lens_t:]

    # obtain the attentive and inattentive tokens
    B, L, C = tokens_s.shape
    # topk_idx_ = topk_idx.unsqueeze(-1).expand(B, lens_keep, C)
    attentive_tokens = tokens_s.gather(dim=1, index=topk_idx.unsqueeze(-1).expand(B, -1, C))
    tokens_new = torch.cat([tokens_t, attentive_tokens], dim=1)

    return tokens_new, keep_index, removed_index, topk_idx


class CEBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, keep_ratio_search=1.0,):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.tmoe_mlp = None
        self.serial_tmoe = None
        self.trainable_transformer = None
        self.layerwise_interaction = None

        self.keep_ratio_search = keep_ratio_search

    def forward(self, x, global_index_template, global_index_search, mask=None,
                ce_template_mask=None, keep_ratio_search=None,
                spectral_prompt=None, state_tokens=None, rgb_tokens=None,
                memory_tokens=None, query_tokens=None, dynamic_tokens=None,
                spectral_tokens=None, spectral_prototype=None):
        query_count = 0 if query_tokens is None else query_tokens.shape[1]
        if query_count:
            x = torch.cat((query_tokens, x), dim=1)
            if mask is not None:
                mask = torch.cat((mask.new_zeros(mask.shape[0], query_count), mask), dim=1)
            if spectral_prompt is not None:
                spectral_prompt = torch.cat((torch.zeros_like(query_tokens), spectral_prompt), dim=1)
            if rgb_tokens is not None:
                rgb_tokens = torch.cat((torch.zeros_like(query_tokens), rgb_tokens), dim=1)
        x_attn, attn = self.attn(self.norm1(x), mask, True,
                                 spectral_prompt=spectral_prompt, state_tokens=state_tokens,
                                 rgb_tokens=rgb_tokens, memory_tokens=memory_tokens)
        x = x + self.drop_path(x_attn)
        if query_count:
            query_tokens, x = x[:, :query_count], x[:, query_count:]
            attn_image = attn[:, :, query_count:, query_count:]
            if spectral_prompt is not None:
                spectral_prompt = spectral_prompt[:, query_count:]
            if rgb_tokens is not None:
                rgb_tokens = rgb_tokens[:, query_count:]
        else:
            attn_image = attn
        lens_t = global_index_template.shape[1]

        removed_index_search = None
        keep_indices = None
        if self.keep_ratio_search < 1 and (keep_ratio_search is None or keep_ratio_search < 1):
            keep_ratio_search = self.keep_ratio_search if keep_ratio_search is None else keep_ratio_search
            x, global_index_search, removed_index_search, keep_indices = candidate_elimination(
                attn_image, x, lens_t, keep_ratio_search, global_index_search, ce_template_mask)
            if keep_indices is not None:
                def keep_route(route):
                    if route is None:
                        return None
                    search = route[:, lens_t:]
                    selected = search.gather(1, keep_indices.unsqueeze(-1).expand(-1, -1, search.shape[-1]))
                    return torch.cat((route[:, :lens_t], selected), dim=1)
                spectral_prompt = keep_route(spectral_prompt)
                rgb_tokens = keep_route(rgb_tokens)

        if query_count:
            mlp_tokens = torch.cat((query_tokens, x), dim=1)
            if spectral_prompt is not None:
                spectral_prompt = torch.cat((torch.zeros_like(query_tokens), spectral_prompt), dim=1)
            if rgb_tokens is not None:
                rgb_tokens = torch.cat((torch.zeros_like(query_tokens), rgb_tokens), dim=1)
        else:
            mlp_tokens = x
        mlp_input = self.norm2(mlp_tokens)
        mlp_output = self.mlp(mlp_input)
        if self.tmoe_mlp is not None:
            if spectral_prompt is None or spectral_prompt.shape != mlp_tokens.shape:
                raise ValueError('TMoE MLP prompt is not aligned after candidate elimination')
            mlp_output = mlp_output + self.tmoe_mlp(
                mlp_input, spectral_prompt, state_tokens, rgb_tokens=rgb_tokens)
        mlp_tokens = mlp_tokens + self.drop_path(mlp_output)
        if self.serial_tmoe is not None:
            # The frozen ViT attention and MLP finish before this trainable
            # block. Keep the query in the same token stream as the images.
            mlp_tokens = self.serial_tmoe(mlp_tokens)
        if self.trainable_transformer is not None:
            # Reuse the original DaSSP Block on the complete query/template/search
            # stream after CE. The additional block performs no second pruning.
            post_mask = None
            if mask is not None:
                image_mask = mask[:, query_count:]
                if keep_indices is not None:
                    image_mask = torch.cat((
                        image_mask[:, :lens_t],
                        image_mask[:, lens_t:].gather(1, keep_indices)), dim=1)
                post_mask = (torch.cat((mask[:, :query_count], image_mask), dim=1)
                             if query_count else image_mask)
            mlp_tokens = self.trainable_transformer(mlp_tokens, post_mask)
        spectral_candidate = None
        if self.layerwise_interaction is not None:
            if not query_count or spectral_tokens is None or spectral_prototype is None:
                raise ValueError('Layerwise interaction needs query and spectral state')
            aligned_spectral = spectral_tokens.gather(
                1, global_index_search.unsqueeze(-1).expand(
                    -1, -1, spectral_tokens.shape[-1]))
            mlp_tokens, spectral_candidate = self.layerwise_interaction(
                mlp_tokens, query_count, lens_t, dynamic_tokens,
                aligned_spectral, spectral_prototype)
        if query_count:
            query_tokens, x = mlp_tokens[:, :query_count], mlp_tokens[:, query_count:]
            if self.layerwise_interaction is not None:
                return (x, global_index_template, global_index_search,
                        removed_index_search, attn, query_tokens, spectral_candidate)
            return x, global_index_template, global_index_search, removed_index_search, attn, query_tokens
        return mlp_tokens, global_index_template, global_index_search, removed_index_search, attn


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class BlockWithTMoE(Block):
    """DaSSP Transformer with SPMTrack-style TMoE in its projections.

    This block is the trainable copy following a frozen ViPT CEBlock. Its
    TMoE modules belong to this block, not to the original frozen CEBlock.
    """

    def __init__(self, *args, tmoe_rank=64, tmoe_experts=4, tmoe_alpha=64.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.attn.qkv = QKVWithTMoE(self.attn.qkv, tmoe_rank,
                                    tmoe_experts, tmoe_alpha)
        self.attn.proj = LinearWithTMoE(self.attn.proj, tmoe_rank,
                                        tmoe_experts, tmoe_alpha)
        self.mlp.fc1 = LinearWithTMoE(self.mlp.fc1, tmoe_rank,
                                      tmoe_experts, tmoe_alpha)
        self.mlp.fc2 = LinearWithTMoE(self.mlp.fc2, tmoe_rank,
                                      tmoe_experts, tmoe_alpha)

    @torch.no_grad()
    def load_base_from(self, original):
        """Copy all original ViPT Block weights into the trainable projections."""
        self.norm1.load_state_dict(original.norm1.state_dict(), strict=True)
        self.norm2.load_state_dict(original.norm2.state_dict(), strict=True)
        self.attn.qkv.copy_base_from(original.attn.qkv)
        self.attn.proj.linear.load_state_dict(original.attn.proj.state_dict(), strict=True)
        self.mlp.fc1.linear.load_state_dict(original.mlp.fc1.state_dict(), strict=True)
        self.mlp.fc2.linear.load_state_dict(original.mlp.fc2.state_dict(), strict=True)

    def tmoe_projections(self):
        return {
            'q': self.attn.qkv.q.tmoe,
            'k': self.attn.qkv.k.tmoe,
            'v': self.attn.qkv.v.tmoe,
            'attn_proj': self.attn.proj.tmoe,
            'mlp_fc1': self.mlp.fc1.tmoe,
            'mlp_fc2': self.mlp.fc2.tmoe,
        }


class LayerwiseCrossAttention(nn.Module):
    """Project-specific directional attention after a trainable ViPT block.

    Query reads fixed template, optional dynamic template, and search. Search
    then reads the updated query and both templates. A learned additive bias
    uses the cosine of the HSI search embedding and an HSI target prototype.
    Neither the attention nor the prototype is a confidence prediction.
    """

    def __init__(self, dim=768, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.query_norm = nn.LayerNorm(dim)
        self.search_norm = nn.LayerNorm(dim)
        self.query_read = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.search_read = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.query_scale = nn.Parameter(torch.tensor(0.01))
        self.search_scale = nn.Parameter(torch.tensor(0.01))
        self.spectral_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, tokens, query_count, template_count, dynamic,
                spectral_search, prototype):
        # The two residual attention paths are deliberately small at ViPT
        # initialization. Evaluate them in fp32 so AMP does not underflow the
        # late-stage query gradient or the HSI cosine/softmax calculation.
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            updated, candidate = self._forward_fp32(
                tokens.float(), query_count, template_count,
                None if dynamic is None else dynamic.float(),
                spectral_search.float(), prototype.float())
        return updated.to(tokens.dtype), candidate

    def _forward_fp32(self, tokens, query_count, template_count, dynamic,
                      spectral_search, prototype):
        query = tokens[:, :query_count]
        fixed = tokens[:, query_count:query_count + template_count]
        search = tokens[:, query_count + template_count:]
        if search.shape[:2] != spectral_search.shape[:2]:
            raise ValueError('Spectral tokens must match surviving CE search tokens')
        templates = fixed if dynamic is None else torch.cat((fixed, dynamic), dim=1)
        key_value = torch.cat((templates, search), dim=1)
        cosine = (F.normalize(spectral_search, dim=-1) *
                  F.normalize(prototype, dim=-1)[:, None, :]).sum(-1)
        bias = F.pad(cosine * self.spectral_scale, (templates.shape[1], 0))
        bias = bias[:, None, None, :].expand(
            -1, self.num_heads, query_count, -1).reshape(
                -1, query_count, key_value.shape[1]).to(query.dtype)
        query_delta, weights = self.query_read(
            self.query_norm(query), key_value, key_value,
            attn_mask=bias, need_weights=True)
        updated_query = query + self.query_scale * query_delta
        search_delta, _ = self.search_read(
            self.search_norm(search),
            torch.cat((updated_query, templates), dim=1),
            torch.cat((updated_query, templates), dim=1),
            need_weights=False)
        updated_search = search + self.search_scale * search_delta
        search_weights = weights[:, :, templates.shape[1]:].mean(1)
        candidate = F.normalize(torch.bmm(search_weights[:, None],
                                         spectral_search).squeeze(1), dim=-1)
        return torch.cat((updated_query, fixed, updated_search), dim=1), candidate


class Cross_Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,
                 rpe=False, z_size=7, x_size=14):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.tau = 16

        self.q_network = nn.Linear(dim, dim//self.tau, bias=qkv_bias)
        self.k_network = nn.Linear(dim, dim//self.tau, bias=qkv_bias)
        self.v_network = nn.Linear(dim, dim//self.tau, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim//self.tau, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q=None, kv=None, return_attention=False):
        B, N_q, C = q.shape
        _, N_kv, _ = kv.shape
        q = self.q_network(q).reshape(B, N_q, self.num_heads, C // self.tau // self.num_heads).permute(0, 2, 1, 3)
        k = self.k_network(kv).reshape(B, N_kv, self.num_heads, C // self.tau // self.num_heads).permute(0, 2, 1, 3)
        v = self.v_network(kv).reshape(B, N_kv, self.num_heads, C // self.tau // self.num_heads).permute(0, 2, 1, 3)
    
        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C // self.tau)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Cross_Attention_for_HSI(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Cross_Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, q=None, kv=None):
        q = self.norm1(q)
        kv = self.norm1(kv)
        x = q + self.drop_path(self.attn(q=q, kv=kv))
        return x
