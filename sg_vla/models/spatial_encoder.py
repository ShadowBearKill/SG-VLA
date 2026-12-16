"""Trainable DINOv2-Large spatial backbone and Intent-Guided GridSampler (V_t stream).

Extracts high-resolution geometric patch grids from current multi-view RGB images via
DINOv2-with-registers-Large, then samples ``16`` coordinate-encoded geometric tokens per
view (``32`` total) steered jointly by the view features and Qwen3.5's decoupled
Semantic Intent representations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone_presets import VISION_ENCODER_PRESETS, vision_cache_dir, vision_cache_ready
from .blocks import RMSNorm

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DINO_V2_REGISTERS_LARGE = "facebook/dinov2-with-registers-large"


def _build_dino_backbone(model_name_or_path: str, *, load_pretrained: bool = True) -> nn.Module:
    from transformers import AutoConfig, AutoModel, Dinov2WithRegistersConfig

    source = Path(model_name_or_path).expanduser()
    if source.is_dir():
        if not load_pretrained or torch.get_default_device().type == "meta":
            return AutoModel.from_config(AutoConfig.from_pretrained(str(source), local_files_only=True))
        return AutoModel.from_pretrained(str(source), local_files_only=True, torch_dtype=torch.float32)

    for name, preset in VISION_ENCODER_PRESETS.items():
        if model_name_or_path == preset.model_id and vision_cache_ready(name):
            cache = str(vision_cache_dir(name))
            if not load_pretrained or torch.get_default_device().type == "meta":
                return AutoModel.from_config(AutoConfig.from_pretrained(cache, local_files_only=True))
            return AutoModel.from_pretrained(cache, local_files_only=True, torch_dtype=torch.float32)

    if model_name_or_path != _DINO_V2_REGISTERS_LARGE:
        raise ValueError(
            f"Unsupported DINOv2 path {model_name_or_path!r}; pass a local model directory "
            f"or {_DINO_V2_REGISTERS_LARGE!r}."
        )
    if load_pretrained:
        raise FileNotFoundError(
            f"Pretrained DINOv2 weights not found at {vision_cache_dir('dinov2_with_registers_large')}. "
            "Run `python scripts/download_weights.py vision --yes` first."
        )

    config = Dinov2WithRegistersConfig(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        image_size=518,
        patch_size=14,
        num_register_tokens=4,
        mlp_ratio=4,
        qkv_bias=True,
        layer_norm_eps=1e-6,
        layerscale_value=1.0,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        use_swiglu_ffn=False,
    )
    return AutoModel.from_config(config).to(dtype=torch.float32)


class LearnableDinoSpatialEncoder(nn.Module):
    """Trainable current-frame DINOv2-with-registers-Large multi-view spatial encoder."""

    def __init__(
        self,
        *,
        model_name_or_path: str = _DINO_V2_REGISTERS_LARGE,
        num_views: int = 2,
        per_view_grid_sizes: tuple[tuple[int, int], ...] = ((14, 14), (14, 14)),
        use_gradient_checkpointing: bool = False,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.model_name_or_path = str(model_name_or_path)
        self.num_views = int(num_views)
        self.per_view_grid_sizes = tuple((int(h), int(w)) for h, w in per_view_grid_sizes)
        if len(self.per_view_grid_sizes) != self.num_views or len(set(self.per_view_grid_sizes)) != 1:
            raise ValueError(f"Expected {self.num_views} identical grid sizes, got {self.per_view_grid_sizes}")
        self.per_view_spatial_tokens = tuple(h * w for h, w in self.per_view_grid_sizes)
        self.expected_spatial_tokens = int(sum(self.per_view_spatial_tokens))

        self.model = _build_dino_backbone(self.model_name_or_path, load_pretrained=load_pretrained)
        self.hidden_dim = int(self.model.config.hidden_size)
        self.patch_size = int(getattr(self.model.config, "patch_size", 14) or 14)
        self.target_image_size = (
            self.per_view_grid_sizes[0][0] * self.patch_size,
            self.per_view_grid_sizes[0][1] * self.patch_size,
        )

        # Freeze unused masked-image-modeling token so DDP sees zero unused parameters
        mask_token = getattr(getattr(self.model, "embeddings", None), "mask_token", None)
        if isinstance(mask_token, nn.Parameter):
            mask_token.requires_grad_(False)

        self.register_buffer(
            "imagenet_mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=True
        )
        self.register_buffer(
            "imagenet_std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=True
        )
        self.set_gradient_checkpointing(use_gradient_checkpointing)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.use_gradient_checkpointing = bool(enabled)
        if self.use_gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.model.gradient_checkpointing_enable()
        elif (not self.use_gradient_checkpointing) and hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()

    def forward(self, input_pixels: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(input_pixels) != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {len(input_pixels)}")
        batch_size = int(input_pixels[0].shape[0])
        stacked = torch.stack(list(input_pixels), dim=1)  # [B, V, 3, H, W]
        flat = stacked.reshape(batch_size * self.num_views, 3, stacked.shape[-2], stacked.shape[-1])
        flat = flat.to(device=self.imagenet_mean.device, dtype=self.imagenet_mean.dtype)

        if tuple(flat.shape[-2:]) != self.target_image_size:
            interp_in = flat.float() if (flat.device.type == "cpu" and flat.dtype != torch.float32) else flat
            flat = F.interpolate(
                interp_in, size=self.target_image_size, mode="bilinear", align_corners=False, antialias=True
            ).to(dtype=self.imagenet_mean.dtype)
        flat = (flat * 0.5 + 0.5 - self.imagenet_mean) / self.imagenet_std

        seq = self.model(pixel_values=flat).last_hidden_state
        expected_tokens = self.per_view_spatial_tokens[0]
        num_extra = int(seq.shape[1]) - expected_tokens
        if num_extra < 0:
            raise ValueError(f"DINO output tokens {seq.shape[1]} < expected {expected_tokens}")
        spatial = seq[:, num_extra:, :]
        return spatial.reshape(batch_size, self.num_views * expected_tokens, self.hidden_dim)


class IntentGuidedGridSampler(nn.Module):
    """Intent-steered differentiable bilinear sampler over per-view DINOv2 feature grids.

    Uses attention-pooled Qwen3.5 decoupled semantic intent tokens to predict per-view
    conditioning offsets for ``coord_head``, steering where the 16 geometric keypoints per
    view are sampled on the 14x14 DINOv2 feature map.
    """

    def __init__(
        self,
        *,
        source_dim: int = 1024,
        hidden_dim: int = 1280,
        conditioning_dim: int = 2048,
        num_views: int = 2,
        num_tokens: int = 16,
        per_view_grid_sizes: tuple[tuple[int, int], ...] = ((14, 14), (14, 14)),
        coord_embed: bool = True,
    ):
        super().__init__()
        self.source_dim = int(source_dim)
        self.hidden_dim = int(hidden_dim)
        self.conditioning_dim = int(conditioning_dim)
        self.num_views = int(num_views)
        self.num_tokens = int(num_tokens)
        self.per_view_grid_sizes = tuple((int(h), int(w)) for h, w in per_view_grid_sizes)
        self.per_view_spatial_tokens = tuple(h * w for h, w in self.per_view_grid_sizes)
        offsets: list[int] = []
        cursor = 0
        for n in self.per_view_spatial_tokens:
            offsets.append(cursor)
            cursor += n
        self.per_view_offsets = tuple(offsets)
        self.total_spatial_tokens = int(cursor)

        self.coord_head = nn.Sequential(
            nn.Linear(self.source_dim, 512),
            nn.ReLU(),
            nn.Linear(512, self.num_tokens * 2),
            nn.Sigmoid(),
        )
        self.sampled_visual_proj = nn.Linear(self.source_dim, self.hidden_dim)
        self.view_type_embed_for_coord = nn.Embedding(self.num_views, self.source_dim)
        self.view_type_embed_for_token = nn.Embedding(self.num_views, self.hidden_dim)
        nn.init.zeros_(self.view_type_embed_for_coord.weight)
        nn.init.zeros_(self.view_type_embed_for_token.weight)

        self.coord_encoder: Optional[nn.Sequential] = (
            nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Linear(256, self.hidden_dim))
            if coord_embed
            else None
        )

        # Semantic-intent conditioning head (view-specific attention pooling over [Text, Intent])
        if self.conditioning_dim > 0:
            self.cond_norm: Optional[RMSNorm] = RMSNorm(self.conditioning_dim, eps=1e-6)
            self.cond_view_score: Optional[nn.Linear] = nn.Linear(self.conditioning_dim, self.num_views, bias=True)
            self.cond_to_coord: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(self.conditioning_dim, 512),
                nn.SiLU(),
                nn.Linear(512, self.source_dim),
            )
            nn.init.normal_(self.cond_to_coord[-1].weight, std=1.0e-3)
            nn.init.zeros_(self.cond_to_coord[-1].bias)
        else:
            self.cond_norm = None
            self.cond_view_score = None
            self.cond_to_coord = None
        self.last_cond_delta_rms: Optional[torch.Tensor] = None

    def _compute_view_cond_delta(
        self,
        conditioning_context: torch.Tensor,
        conditioning_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert self.cond_norm is not None and self.cond_view_score is not None and self.cond_to_coord is not None
        target_dtype = self.cond_view_score.weight.dtype
        c = self.cond_norm(conditioning_context.to(dtype=target_dtype))
        logits = self.cond_view_score(c).float()
        has_valid: Optional[torch.Tensor] = None
        if conditioning_mask is not None:
            valid = conditioning_mask.to(device=c.device, dtype=torch.bool)
            has_valid = valid.any(dim=-1)
            col0_safe = torch.zeros_like(valid)
            col0_safe[:, 0] = ~has_valid
            logits = logits.masked_fill(~(valid | col0_safe).unsqueeze(-1), float("-inf"))
        weights = torch.softmax(logits, dim=1).to(dtype=c.dtype)
        pooled = torch.einsum("blv,bld->bvd", weights, c)
        delta = self.cond_to_coord(pooled)
        if has_valid is not None:
            delta = delta * has_valid.view(-1, 1, 1).to(device=delta.device, dtype=delta.dtype)
        return delta

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        *,
        conditioning_context: Optional[torch.Tensor] = None,
        conditioning_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if spatial_tokens.ndim != 3 or spatial_tokens.shape[1] != self.total_spatial_tokens:
            raise ValueError(
                f"Expected spatial_tokens [B, {self.total_spatial_tokens}, {self.source_dim}], "
                f"got {tuple(spatial_tokens.shape)}"
            )
        batch_size = int(spatial_tokens.shape[0])

        cond_delta: Optional[torch.Tensor] = None
        if self.cond_to_coord is not None and conditioning_context is not None:
            cond_delta = self._compute_view_cond_delta(conditioning_context, conditioning_mask)
            self.last_cond_delta_rms = cond_delta.detach().float().pow(2).mean().sqrt()
        else:
            self.last_cond_delta_rms = None

        sampled_per_view: list[torch.Tensor] = []
        coords_per_view: list[torch.Tensor] = []
        for view_idx in range(self.num_views):
            gh, gw = self.per_view_grid_sizes[view_idx]
            start = self.per_view_offsets[view_idx]
            end = start + self.per_view_spatial_tokens[view_idx]
            feat_tokens = spatial_tokens[:, start:end, :]
            pooled = feat_tokens.mean(dim=1)
            view_cond = pooled + self.view_type_embed_for_coord.weight[view_idx].view(1, -1).to(
                device=pooled.device, dtype=pooled.dtype
            )
            if cond_delta is not None:
                view_cond = view_cond + cond_delta[:, view_idx, :].to(
                    device=view_cond.device, dtype=view_cond.dtype
                )
            pred_coords_01 = self.coord_head(view_cond).view(batch_size, self.num_tokens, 2)
            coords_norm = pred_coords_01 * 2.0 - 1.0

            feature_map = feat_tokens.reshape(batch_size, gh, gw, self.source_dim).permute(0, 3, 1, 2).contiguous()
            sampled_raw = (
                F.grid_sample(feature_map, coords_norm.unsqueeze(1), align_corners=False, mode="bilinear")
                .squeeze(2)
                .transpose(1, 2)
            )
            tok = self.sampled_visual_proj(sampled_raw)
            if self.coord_encoder is not None:
                tok = tok + self.coord_encoder(coords_norm)
            tok = tok + self.view_type_embed_for_token.weight[view_idx].view(1, 1, -1).to(
                device=tok.device, dtype=tok.dtype
            )
            sampled_per_view.append(tok)
            coords_per_view.append(coords_norm)

        return torch.cat(sampled_per_view, dim=1), torch.stack(coords_per_view, dim=1)
