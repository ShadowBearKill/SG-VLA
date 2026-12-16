"""Language- and intent-conditioned 7h+7v Axis-Spatial V-JEPA 2.1 Compactor.

Compresses dense frozen V-JEPA 2.1 spatial patch features (``2 views x 14x14 = 392``
tokens) into ``28`` axis-decomposed physical control latents (``2 views x (7 horizontal
bands + 7 vertical bands)``), using Qwen3.5's decoupled semantic intent tokens as
patch-level key motivation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .blocks import (
    CrossAttention,
    FeedForward,
    RMSNorm,
    scaled_dot_product_attention,
    sinusoidal_embedding_1d,
)

QUERY_TYPE_H = 0
QUERY_TYPE_V = 1


class TaskAwareSlotReadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim

        self.q = nn.Linear(self.dim, self.inner_dim)
        self.k = nn.Linear(self.dim, self.inner_dim)
        self.v = nn.Linear(self.dim, self.inner_dim)
        self.o = nn.Linear(self.inner_dim, self.dim)
        self.norm_q = RMSNorm(self.inner_dim, eps=eps)
        self.norm_k = RMSNorm(self.inner_dim, eps=eps)

    def forward(
        self,
        query_tokens: torch.Tensor,
        *,
        key_tokens: torch.Tensor,
        value_tokens: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(self.q(query_tokens))
        k = self.norm_k(self.k(key_tokens))
        v = self.v(value_tokens)

        if attn_bias is None:
            return self.o(scaled_dot_product_attention(q, k, v, num_heads=self.num_heads))

        batch_size, q_len, _ = q.shape
        kv_len = k.shape[1]
        q = q.view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        logits = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5) + attn_bias
        out = logits.softmax(dim=-1) @ v
        out = out.transpose(1, 2).reshape(batch_size, q_len, self.inner_dim)
        return self.o(out)


class TaskAwareResamplerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        *,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, eps=eps)
        self.read_attn = TaskAwareSlotReadAttention(dim=dim, num_heads=num_heads, head_dim=head_dim, eps=eps)
        self.norm_ffn = nn.LayerNorm(dim, eps=eps)
        self.ffn = FeedForward(dim, int(dim * mlp_ratio), dropout=dropout)

    def forward(
        self,
        query_tokens: torch.Tensor,
        *,
        key_tokens: torch.Tensor,
        value_tokens: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query_tokens = query_tokens + self.read_attn(
            self.norm_q(query_tokens),
            key_tokens=key_tokens,
            value_tokens=value_tokens,
            attn_bias=attn_bias,
        )
        return query_tokens + self.ffn(self.norm_ffn(query_tokens))


class AxisSpatialPhysicsCompactor(nn.Module):
    """Intent-conditioned 7h+7v Axis-Spatial Compactor over frozen V-JEPA 2.1 patches.

    For two 14x14 camera views with 2-row horizontal bands and 2-col vertical bands,
    produces ``2 x (7 + 7) = 28`` compact physical tokens (``Z_t``).
    """

    def __init__(
        self,
        *,
        input_dim: int = 1024,
        output_dim: int = 384,
        conditioning_dim: int = 2048,
        num_tokens: int = 28,
        depth: int = 4,
        num_heads: int = 6,
        head_dim: int = 64,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        eps: float = 1e-6,
        norm_output: bool = True,
        num_views: int = 2,
        per_view_grid_sizes: tuple[tuple[int, int], ...] = ((14, 14), (14, 14)),
        spatial_band_rows: int = 2,
        spatial_band_cols: int = 2,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.conditioning_dim = int(conditioning_dim)
        self.num_tokens = int(num_tokens)
        self.num_views = int(num_views)
        self.per_view_grid_sizes = tuple((int(h), int(w)) for h, w in per_view_grid_sizes)
        self.spatial_band_rows = int(spatial_band_rows)
        self.spatial_band_cols = int(spatial_band_cols)

        self.per_view_tokens = tuple(h * w for h, w in self.per_view_grid_sizes)
        offsets: list[int] = []
        cursor = 0
        for n in self.per_view_tokens:
            offsets.append(cursor)
            cursor += n
        self.per_view_offsets = tuple(offsets)
        self.total_spatial_tokens = int(cursor)

        self.per_view_spatial_h_tokens = tuple(
            (h + self.spatial_band_rows - 1) // self.spatial_band_rows for h, _ in self.per_view_grid_sizes
        )
        self.per_view_spatial_v_tokens = tuple(
            (w + self.spatial_band_cols - 1) // self.spatial_band_cols for _, w in self.per_view_grid_sizes
        )

        expected = sum(
            self.per_view_spatial_h_tokens[v] + self.per_view_spatial_v_tokens[v]
            for v in range(self.num_views)
        )
        if expected != self.num_tokens:
            raise ValueError(f"Axis-spatial layout expects num_tokens={expected}, got {self.num_tokens}")

        self._init_axis_spatial_layout()

        # Patch-motivation-key conditioning modules
        comparator_hidden = max(self.output_dim * 4, 1536)
        self.conditioning_patch_proj = nn.Linear(self.input_dim, self.output_dim)
        self.conditioning_motivation_proj = nn.Linear(self.conditioning_dim, self.output_dim)
        self.conditioning_patch_to_motivation = CrossAttention(
            hidden_dim=self.output_dim,
            context_dim=self.output_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
        )
        self.conditioning_key_mlp = nn.Sequential(
            nn.Linear(self.output_dim * 3, comparator_hidden),
            nn.GELU(),
            nn.Linear(comparator_hidden, self.output_dim),
        )
        self.conditioning_value_proj = nn.Linear(self.output_dim, self.output_dim)
        self.conditioning_read_blocks = nn.ModuleList(
            [
                TaskAwareResamplerBlock(
                    dim=self.output_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                    dropout=dropout,
                )
                for _ in range(int(depth))
            ]
        )
        self.norm_output = nn.LayerNorm(self.output_dim, eps=eps) if norm_output else nn.Identity()

    def _init_axis_spatial_layout(self) -> None:
        def _h_band(view_idx: int, slot_idx: int) -> torch.Tensor:
            gh, gw = self.per_view_grid_sizes[view_idx]
            r0 = slot_idx * self.spatial_band_rows
            r1 = min(r0 + self.spatial_band_rows, gh)
            base = self.per_view_offsets[view_idx]
            return torch.cat(
                [torch.arange(base + r * gw, base + (r + 1) * gw, dtype=torch.long) for r in range(r0, r1)]
            )

        def _v_band(view_idx: int, slot_idx: int) -> torch.Tensor:
            gh, gw = self.per_view_grid_sizes[view_idx]
            c0 = slot_idx * self.spatial_band_cols
            c1 = min(c0 + self.spatial_band_cols, gw)
            base = self.per_view_offsets[view_idx]
            return torch.cat(
                [torch.arange(base + r * gw + c0, base + r * gw + c1, dtype=torch.long) for r in range(gh)]
            )

        def _mask_row(visible: torch.Tensor) -> torch.Tensor:
            row = torch.full((self.total_spatial_tokens,), float("-inf"), dtype=torch.float32)
            row[visible] = 0.0
            return row

        query_type_ids: list[int] = []
        query_slot_ids: list[int] = []
        query_view_ids: list[int] = []
        mask_rows: list[torch.Tensor] = []

        for view_idx in range(self.num_views):
            for slot_idx in range(self.per_view_spatial_h_tokens[view_idx]):
                query_type_ids.append(QUERY_TYPE_H)
                query_slot_ids.append(slot_idx)
                query_view_ids.append(view_idx)
                mask_rows.append(_mask_row(_h_band(view_idx, slot_idx)))
            for slot_idx in range(self.per_view_spatial_v_tokens[view_idx]):
                query_type_ids.append(QUERY_TYPE_V)
                query_slot_ids.append(slot_idx)
                query_view_ids.append(view_idx)
                mask_rows.append(_mask_row(_v_band(view_idx, slot_idx)))

        self.query_content = nn.Parameter(torch.zeros(1, self.num_tokens, self.output_dim))
        nn.init.normal_(self.query_content, std=0.02)
        self.query_type_embed = nn.Embedding(3, self.output_dim)
        self.query_view_embed = nn.Embedding(self.num_views, self.output_dim)
        nn.init.normal_(self.query_type_embed.weight, std=0.02)
        nn.init.normal_(self.query_view_embed.weight, std=0.02)

        self.register_buffer("layout_query_type_ids", torch.tensor(query_type_ids, dtype=torch.long), persistent=False)
        self.register_buffer("layout_query_slot_ids", torch.tensor(query_slot_ids, dtype=torch.long), persistent=False)
        self.register_buffer("layout_query_view_ids", torch.tensor(query_view_ids, dtype=torch.long), persistent=False)
        self.register_buffer(
            "layout_query_attn_mask",
            torch.stack(mask_rows, dim=0).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _build_queries(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        type_ids = self.layout_query_type_ids.to(device=device)
        slot_ids = self.layout_query_slot_ids.to(device=device)
        view_ids = self.layout_query_view_ids.to(device=device)

        query = self.query_content.to(device=device, dtype=dtype)
        query = query + self.query_type_embed(type_ids).unsqueeze(0).to(dtype=dtype)

        h_mask = (type_ids == QUERY_TYPE_H).to(dtype=dtype).view(1, -1, 1)
        h_embed = sinusoidal_embedding_1d(
            self.output_dim, (slot_ids * self.spatial_band_rows).float(), out_dtype=dtype
        ).unsqueeze(0)
        v_mask = (type_ids == QUERY_TYPE_V).to(dtype=dtype).view(1, -1, 1)
        v_embed = sinusoidal_embedding_1d(
            self.output_dim, (slot_ids * self.spatial_band_cols).float(), out_dtype=dtype
        ).unsqueeze(0)
        query = query + h_embed * h_mask + v_embed * v_mask
        query = query + self.query_view_embed(view_ids).unsqueeze(0).to(dtype=dtype)
        return query.expand(batch_size, -1, -1)

    @staticmethod
    def _build_conditioning_mask(
        conditioning_mask: torch.Tensor,
        *,
        num_queries: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = conditioning_mask.to(device=device, dtype=torch.bool)
        has_valid = mask.any(dim=-1)
        safe_mask = mask.clone()
        if (~has_valid).any():
            safe_mask[~has_valid, 0] = True
        attn_mask = torch.zeros(safe_mask.shape[0], 1, num_queries, safe_mask.shape[1], device=device, dtype=dtype)
        attn_mask.masked_fill_(~safe_mask[:, None, None, :], float("-inf"))
        return attn_mask, has_valid.to(device=device)

    def forward(
        self,
        tokens: torch.Tensor,
        conditioning_context: torch.Tensor,
        conditioning_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[1] != self.total_spatial_tokens:
            raise ValueError(
                f"Expected V-JEPA tokens [B, {self.total_spatial_tokens}, {self.input_dim}], got {tuple(tokens.shape)}"
            )

        query_tokens = self._build_queries(tokens.shape[0], tokens.device, tokens.dtype)
        query_attn_bias = self.layout_query_attn_mask.to(device=tokens.device, dtype=tokens.dtype).expand(
            tokens.shape[0], -1, -1, -1
        )

        x = self.conditioning_patch_proj(tokens)
        motivation = self.conditioning_motivation_proj(conditioning_context.to(device=x.device, dtype=x.dtype))

        patch_attn_mask = None
        valid_samples = None
        if conditioning_mask is not None:
            patch_attn_mask, valid_samples = self._build_conditioning_mask(
                conditioning_mask, num_queries=x.shape[1], device=x.device, dtype=x.dtype
            )
        patch_context = self.conditioning_patch_to_motivation(x, motivation, context_mask=patch_attn_mask)
        if valid_samples is not None and (~valid_samples).any():
            patch_context = patch_context.clone()
            patch_context[~valid_samples] = 0

        fused = torch.cat([x, patch_context, x * patch_context], dim=-1)
        key_tokens = self.conditioning_key_mlp(fused)
        value_tokens = self.conditioning_value_proj(x)

        for block in self.conditioning_read_blocks:
            query_tokens = block(
                query_tokens,
                key_tokens=key_tokens,
                value_tokens=value_tokens,
                attn_bias=query_attn_bias,
            )
        return self.norm_output(query_tokens)
