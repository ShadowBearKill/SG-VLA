"""30-layer Flow-Matching Cross-Attention Action Expert for SG-VLA.

Each layer applies:
1. Block-causal Self-Attention over ``[Z_t (28), V_t (32), A_noisy (32)]`` with
   Wan2.2-compatible 3D/1D RoPE and AdaLN modulation (``t=0`` on clean visual
   prefix ``[Z_t, V_t]``, ``t=t_act`` on noisy action chunk ``A``).
2. Cross-Attention to 6-interval Full-Attention-anchored fused Qwen3.5 semantic
   hidden states ``[Text, Intent]`` (with proprioceptive token appended for action
   queries only — zero VLM visual-patch leakage).
3. AdaLN-modulated FeedForward network.

During inference, ``prefill_cache`` computes the static ``[Z_t, V_t]`` self-attention KV
and all 30 layers' cross-attention KV once, so each Flow-Matching denoising step runs
``denoise_action_tokens`` on the 32 noisy action tokens only.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import FeedForward, PerHeadRMSNorm, RMSNorm, SelfAttention, modulate


def build_action_expert_internal_mask(
    batch_size: int,
    physics_len: int,
    spatial_len: int,
    action_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Block-causal mask over ``[Z_t, V_t, A]``: visual prefix is blind to noisy actions."""
    vis_end = int(physics_len) + int(spatial_len)
    total = vis_end + int(action_len)
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)
    if vis_end > 0:
        mask[:vis_end, :vis_end] = True
    if action_len > 0:
        mask[vis_end:total, :total] = True
    return mask.unsqueeze(0).unsqueeze(0).expand(int(batch_size), 1, total, total)


def resize_wan22_tensor(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Dimension-adaptive Wan2.2-TI2V-5B weight interpolation with fan-in variance preservation."""
    t = src.float()
    if tuple(t.shape) == tuple(target_shape):
        return t
    if len(target_shape) == 1:
        return F.interpolate(t.view(1, 1, -1), size=target_shape[0], mode="linear", align_corners=False).view(
            target_shape
        )
    if len(target_shape) == 2:
        resized = (
            F.interpolate(t.unsqueeze(0).unsqueeze(0), size=target_shape, mode="bilinear", align_corners=False)
            .squeeze(0)
            .squeeze(0)
        )
        if t.shape[1] != target_shape[1]:
            resized = resized * ((float(t.shape[1]) / float(target_shape[1])) ** 0.5)
        return resized
    if len(target_shape) == 3:
        return F.interpolate(t, size=target_shape[-1], mode="linear", align_corners=False)
    raise ValueError(f"Unsupported Wan2.2 resize rank: src={tuple(t.shape)} -> target={tuple(target_shape)}")


class QwenHiddenIntervalFusion(nn.Module):
    """6-interval Full-Attention-anchored fusion across all 24 Qwen3.5 layers.

    Partitions Qwen3.5's 24 layers into 6 contiguous intervals of 4 layers each
    (each ending on a Full-Attention layer: 3, 7, 11, 15, 19, 23). Applies per-layer
    ``RMSNorm(2048)`` prior to learned softmax fusion so deeper layers do not drown out
    earlier semantic abstractions.
    """

    def __init__(
        self,
        num_qwen_layers: int = 24,
        qwen_hidden_dim: int = 2048,
        num_action_layers: int = 30,
        num_intervals: int = 6,
        *,
        eps: float = 1e-6,
        init_off_anchor_logit: float = -6.0,
    ):
        super().__init__()
        self.num_qwen_layers = int(num_qwen_layers)
        self.qwen_hidden_dim = int(qwen_hidden_dim)
        self.num_action_layers = int(num_action_layers)
        self.num_intervals = int(num_intervals)
        if self.num_intervals <= 0 or self.num_intervals > self.num_qwen_layers:
            raise ValueError(f"num_intervals must be in [1, {self.num_qwen_layers}], got {self.num_intervals}")

        edges = [int(round(i * self.num_qwen_layers / self.num_intervals)) for i in range(self.num_intervals + 1)]
        self.intervals: tuple[tuple[int, ...], ...] = tuple(
            tuple(range(edges[i], edges[i + 1])) for i in range(self.num_intervals)
        )
        self.action_layer_to_interval: tuple[int, ...] = tuple(
            min(self.num_intervals - 1, (layer_idx * self.num_intervals) // self.num_action_layers)
            for layer_idx in range(self.num_action_layers)
        )

        self.layer_norms = nn.ModuleList(
            [RMSNorm(self.qwen_hidden_dim, eps=eps) for _ in range(self.num_qwen_layers)]
        )
        self.interval_logits = nn.ParameterList()
        for iv in self.intervals:
            logits = torch.full((len(iv),), float(init_off_anchor_logit), dtype=torch.float32)
            logits[-1] = 0.0  # Anchor initialization on interval tail (Full-Attention layer)
            self.interval_logits.append(nn.Parameter(logits))

    def forward(self, qwen_hidden_states: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if len(qwen_hidden_states) != self.num_qwen_layers:
            raise ValueError(f"Expected {self.num_qwen_layers} Qwen hidden states, got {len(qwen_hidden_states)}")
        fused_contexts: list[torch.Tensor] = []
        for iv_idx, iv_layers in enumerate(self.intervals):
            weights = torch.softmax(self.interval_logits[iv_idx].float(), dim=0)
            acc: Optional[torch.Tensor] = None
            for w, q_layer in zip(weights, iv_layers):
                h_norm = self.layer_norms[q_layer](qwen_hidden_states[q_layer])
                term = h_norm * w.to(device=h_norm.device, dtype=h_norm.dtype)
                acc = term if acc is None else acc + term
            assert acc is not None
            fused_contexts.append(acc)
        return fused_contexts


class PerHeadCrossAttention(nn.Module):
    """Cross-Attention from Action Expert to interval-fused Qwen3.5 semantic states."""

    def __init__(
        self,
        hidden_dim: int = 1280,
        context_dim: int = 2048,
        num_heads: int = 10,
        head_dim: int = 128,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim

        self.q = nn.Linear(self.hidden_dim, self.inner_dim)
        self.k = nn.Linear(self.context_dim, self.inner_dim)
        self.v = nn.Linear(self.context_dim, self.inner_dim)
        self.o = nn.Linear(self.inner_dim, self.hidden_dim)
        self.norm_q = PerHeadRMSNorm(self.head_dim, eps=eps)
        self.norm_k = PerHeadRMSNorm(self.head_dim, eps=eps)
        # Zero-init output projection preserves Wan2.2 residual stream at step 0
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_kv, _ = context.shape
        k = self.k(context).view(bsz, seq_kv, self.num_heads, self.head_dim)
        k = self.norm_k(k).transpose(1, 2)
        v = self.v(context).view(bsz, seq_kv, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        bsz, seq_q, _ = x.shape
        q = self.q(x).view(bsz, seq_q, self.num_heads, self.head_dim)
        q = self.norm_q(q).transpose(1, 2)

        if cached_kv is not None:
            k, v = cached_kv
        else:
            if context is None:
                return torch.zeros_like(x)
            k, v = self.project_kv(context)

        attn_mask = None
        if context_mask is not None:
            valid = context_mask.to(device=x.device, dtype=torch.bool)
            if valid.ndim == 2:
                has_valid = valid.any(dim=-1)
                if (~has_valid).any():
                    valid = valid.clone()
                    valid[~has_valid, 0] = True
                attn_mask = valid[:, None, None, :]
            else:
                attn_mask = valid

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_q, self.inner_dim)
        return self.o(out)


class SGActionBlock(nn.Module):
    """Single Action Expert DiT block: AdaLN Self-Attn -> Semantic Cross-Attn -> AdaLN FFN."""

    def __init__(
        self,
        *,
        hidden_dim: int = 1280,
        ffn_dim: int = 5120,
        num_heads: int = 10,
        head_dim: int = 128,
        cross_context_dim: int = 2048,
        eps: float = 1e-6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(self.hidden_dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(self.hidden_dim, eps=eps, elementwise_affine=False)
        self.self_attn = SelfAttention(self.hidden_dim, num_heads, head_dim, eps=eps)
        self.cross_attn = PerHeadCrossAttention(
            hidden_dim=self.hidden_dim,
            context_dim=cross_context_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            eps=eps,
        )
        self.ffn = FeedForward(self.hidden_dim, int(ffn_dim), dropout=dropout)
        self.modulation = nn.Parameter(torch.randn(1, 6, self.hidden_dim) / math.sqrt(self.hidden_dim))

    def _split_modulation(self, time_mod: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if time_mod.ndim == 3:
            base = self.modulation.to(device=time_mod.device, dtype=time_mod.dtype).unsqueeze(1)
            mod = base + time_mod.view(time_mod.shape[0], time_mod.shape[1], 6, -1)
            return tuple(t.squeeze(2) for t in mod.chunk(6, dim=2))
        base = self.modulation.to(device=time_mod.device, dtype=time_mod.dtype)
        mod = base + time_mod.view(time_mod.shape[0], 6, -1)
        return tuple(t.squeeze(1) for t in mod.chunk(6, dim=1))

    def forward(
        self,
        x: torch.Tensor,
        time_mod: torch.Tensor,
        *,
        internal_mask: Optional[torch.Tensor] = None,
        self_freqs: Optional[torch.Tensor] = None,
        cross_context: Optional[torch.Tensor] = None,
        cross_context_mask: Optional[torch.Tensor] = None,
        cross_cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        prefix_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(time_mod)
        attn_in = modulate(self.norm1(x), shift_msa, scale_msa)

        q, k, v = self.self_attn.project_qkv(attn_in, freqs=self_freqs)
        bsz, seq_q, _ = q.shape
        nh, hd = self.self_attn.num_heads, self.self_attn.head_dim
        qh = q.view(bsz, seq_q, nh, hd).transpose(1, 2)
        kh = k.view(bsz, seq_q, nh, hd).transpose(1, 2)
        vh = v.view(bsz, seq_q, nh, hd).transpose(1, 2)
        saved_kv = (kh, vh) if return_kv else None

        if prefix_kv is not None:
            k_cat = torch.cat((prefix_kv[0], kh), dim=2)
            v_cat = torch.cat((prefix_kv[1], vh), dim=2)
        else:
            k_cat, v_cat = kh, vh

        out_h = F.scaled_dot_product_attention(qh, k_cat, v_cat, attn_mask=internal_mask)
        attn_out = self.self_attn.o(out_h.transpose(1, 2).contiguous().view(bsz, seq_q, nh * hd))

        while gate_msa.ndim < x.ndim:
            gate_msa = gate_msa.unsqueeze(1)
        x = x + gate_msa * attn_out

        if cross_cached_kv is not None or cross_context is not None:
            x = x + self.cross_attn(
                self.norm3(x),
                context=cross_context,
                context_mask=cross_context_mask,
                cached_kv=cross_cached_kv,
            )

        mlp_in = modulate(self.norm2(x), shift_mlp, scale_mlp)
        while gate_mlp.ndim < x.ndim:
            gate_mlp = gate_mlp.unsqueeze(1)
        x = x + gate_mlp * self.ffn(mlp_in)

        if return_kv:
            assert saved_kv is not None
            return x, saved_kv
        return x


class SGActionExpertStack(nn.Module):
    """30-layer Cross-Attention Action Expert with 6-interval Qwen3.5 hidden fusion."""

    def __init__(
        self,
        *,
        num_layers: int = 30,
        hidden_dim: int = 1280,
        ffn_dim: int = 5120,
        num_heads: int = 10,
        head_dim: int = 128,
        num_qwen_layers: int = 24,
        qwen_hidden_dim: int = 2048,
        cross_num_intervals: int = 6,
        cross_init_off_anchor_logit: float = -6.0,
        eps: float = 1e-6,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.hidden_fusion = QwenHiddenIntervalFusion(
            num_qwen_layers=num_qwen_layers,
            qwen_hidden_dim=qwen_hidden_dim,
            num_action_layers=self.num_layers,
            num_intervals=cross_num_intervals,
            eps=eps,
            init_off_anchor_logit=float(cross_init_off_anchor_logit),
        )
        self.blocks = nn.ModuleList(
            [
                SGActionBlock(
                    hidden_dim=self.hidden_dim,
                    ffn_dim=ffn_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    cross_context_dim=qwen_hidden_dim,
                    eps=eps,
                    dropout=dropout,
                )
                for _ in range(self.num_layers)
            ]
        )

    def _run_block(
        self,
        layer_idx: int,
        x: torch.Tensor,
        time_mod: torch.Tensor,
        internal_mask: torch.Tensor,
        self_freqs: torch.Tensor,
        cross_context: torch.Tensor,
        cross_context_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.blocks[layer_idx](
            x,
            time_mod,
            internal_mask=internal_mask,
            self_freqs=self_freqs,
            cross_context=cross_context,
            cross_context_mask=cross_context_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        time_mod: torch.Tensor,
        *,
        internal_mask: torch.Tensor,
        self_freqs: torch.Tensor,
        qwen_hidden_states: Sequence[torch.Tensor],
        cross_extra_context: Optional[torch.Tensor] = None,
        cross_context_mask: torch.Tensor,
    ) -> torch.Tensor:
        fused_contexts = self.hidden_fusion(qwen_hidden_states)
        if cross_extra_context is not None:
            fused_contexts = [
                torch.cat((ctx, cross_extra_context.to(device=ctx.device, dtype=ctx.dtype)), dim=1)
                for ctx in fused_contexts
            ]

        h = x
        for layer_idx in range(self.num_layers):
            cross_ctx = fused_contexts[self.hidden_fusion.action_layer_to_interval[layer_idx]]
            if self.use_gradient_checkpointing and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(
                    self._run_block,
                    layer_idx,
                    h,
                    time_mod,
                    internal_mask,
                    self_freqs,
                    cross_ctx,
                    cross_context_mask,
                    use_reentrant=False,
                )
            else:
                h = self._run_block(
                    layer_idx,
                    h,
                    time_mod,
                    internal_mask,
                    self_freqs,
                    cross_ctx,
                    cross_context_mask,
                )
        return h

    @torch.no_grad()
    def prefill_cache(
        self,
        prefix_tokens: torch.Tensor,
        prefix_time_mod: torch.Tensor,
        *,
        prefix_internal_mask: torch.Tensor,
        prefix_self_freqs: torch.Tensor,
        qwen_hidden_states: Sequence[torch.Tensor],
        cross_extra_context: Optional[torch.Tensor],
        prefix_cross_context_mask: torch.Tensor,
        action_cross_context_mask: torch.Tensor,
    ) -> dict:
        """Prefill static visual prefix KV and Cross-Attn KV caches once per action chunk."""
        fused_contexts = self.hidden_fusion(qwen_hidden_states)
        if cross_extra_context is not None:
            fused_contexts = [
                torch.cat((ctx, cross_extra_context.to(device=ctx.device, dtype=ctx.dtype)), dim=1)
                for ctx in fused_contexts
            ]

        cross_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        prefix_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        h = prefix_tokens
        for layer_idx, block in enumerate(self.blocks):
            iv_idx = self.hidden_fusion.action_layer_to_interval[layer_idx]
            cross_kv = block.cross_attn.project_kv(fused_contexts[iv_idx])
            cross_kv_cache.append(cross_kv)
            h, layer_kv = block(
                h,
                prefix_time_mod,
                internal_mask=prefix_internal_mask,
                self_freqs=prefix_self_freqs,
                cross_context_mask=prefix_cross_context_mask,
                cross_cached_kv=cross_kv,
                return_kv=True,
            )
            prefix_kv_cache.append(layer_kv)

        return {
            "prefix_kv_cache": tuple(prefix_kv_cache),
            "cross_kv_cache": tuple(cross_kv_cache),
            "action_cross_context_mask": action_cross_context_mask,
            "prefix_len": int(prefix_tokens.shape[1]),
        }

    @torch.no_grad()
    def denoise_action_tokens(
        self,
        action_tokens: torch.Tensor,
        action_time_mod: torch.Tensor,
        cache: dict,
        *,
        action_self_freqs: torch.Tensor,
    ) -> torch.Tensor:
        """Run one Flow-Matching denoising step over noisy action tokens using cached KV."""
        bsz, act_len, _ = action_tokens.shape
        prefix_len = int(cache["prefix_len"])
        act_internal_mask = torch.ones(
            (bsz, 1, act_len, prefix_len + act_len), dtype=torch.bool, device=action_tokens.device
        )
        prefix_kv_cache = cache["prefix_kv_cache"]
        cross_kv_cache = cache["cross_kv_cache"]
        action_cross_mask = cache["action_cross_context_mask"]

        h = action_tokens
        for layer_idx, block in enumerate(self.blocks):
            h = block(
                h,
                action_time_mod,
                internal_mask=act_internal_mask,
                self_freqs=action_self_freqs,
                cross_context_mask=action_cross_mask,
                cross_cached_kv=cross_kv_cache[layer_idx],
                prefix_kv=prefix_kv_cache[layer_idx],
            )
        return h
