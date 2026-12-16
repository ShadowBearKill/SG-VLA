"""Core transformer primitives, RoPE helpers, and Flow-Matching scheduler for SG-VLA."""

from __future__ import annotations

import math
from typing import Optional

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    while shift.ndim < x.ndim:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return x * (1.0 + scale) + shift


def sinusoidal_embedding_1d(
    dim: int,
    position: torch.Tensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    half = dim // 2
    device = position.device
    dtype = position.dtype if out_dtype is None else out_dtype
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
    )
    angles = position.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb.to(dtype)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0) -> torch.Tensor:
    """Precompute 1D complex RoPE frequencies ``[end, dim // 2]``."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def _precompute_axis_rope_freqs(num_pairs: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    if num_pairs <= 0:
        return torch.empty(end, 0, dtype=torch.complex128)
    real_dim = num_pairs * 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, real_dim, 2, dtype=torch.float64) / real_dim))
    angles = torch.outer(torch.arange(end, dtype=torch.float64), inv_freq)
    return torch.polar(torch.ones_like(angles), angles)


def precompute_video_rope_freqs(
    head_dim: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute 3-axis (frame, height, width) RoPE frequencies summing to ``head_dim // 2`` pairs."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
    total_pairs = head_dim // 2
    f_pairs = (head_dim - 2 * (head_dim // 3)) // 2
    h_pairs = (head_dim // 3) // 2
    w_pairs = total_pairs - f_pairs - h_pairs
    return (
        _precompute_axis_rope_freqs(f_pairs, end),
        _precompute_axis_rope_freqs(h_pairs, end),
        _precompute_axis_rope_freqs(w_pairs, end),
    )


def rope_apply(x: torch.Tensor, freqs: torch.Tensor, num_heads: int) -> torch.Tensor:
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bsz, seq_q, _ = q.shape
    _, seq_k, _ = k.shape
    head_dim = q.shape[-1] // num_heads
    q = q.view(bsz, seq_q, num_heads, head_dim).transpose(1, 2)
    k = k.view(bsz, seq_k, num_heads, head_dim).transpose(1, 2)
    v = v.view(bsz, seq_k, num_heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return out.transpose(1, 2).contiguous().view(bsz, seq_q, num_heads * head_dim)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x.float() * scale).to(x.dtype) * self.weight).to(x.dtype)


class PerHeadRMSNorm(nn.Module):
    """Per-head RMSNorm operating on the trailing ``head_dim`` axis."""

    def __init__(self, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        scale = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_fp32 * scale) * self.weight.float()).to(dtype=x.dtype)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim

        self.q = nn.Linear(hidden_dim, self.inner_dim)
        self.k = nn.Linear(hidden_dim, self.inner_dim)
        self.v = nn.Linear(hidden_dim, self.inner_dim)
        self.o = nn.Linear(self.inner_dim, hidden_dim)
        self.norm_q = RMSNorm(self.inner_dim, eps=eps)
        self.norm_k = RMSNorm(self.inner_dim, eps=eps)

    def project_qkv(
        self,
        x: torch.Tensor,
        freqs: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        if freqs is not None:
            q = rope_apply(q, freqs, self.num_heads)
            k = rope_apply(k, freqs, self.num_heads)
        return q, k, v


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, context_dim: int, num_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim

        self.q = nn.Linear(hidden_dim, self.inner_dim)
        self.k = nn.Linear(context_dim, self.inner_dim)
        self.v = nn.Linear(context_dim, self.inner_dim)
        self.o = nn.Linear(self.inner_dim, hidden_dim)
        self.norm_q = RMSNorm(self.inner_dim, eps=eps)
        self.norm_k = RMSNorm(self.inner_dim, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if context is None:
            return torch.zeros_like(x)
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(context))
        v = self.v(context)
        return self.o(
            scaled_dot_product_attention(q, k, v, num_heads=self.num_heads, attn_mask=context_mask)
        )


class ContinuousFlowMatcher(nn.Module):
    """Continuous-time Flow-Matching scheduler with shift-based timestep sampling."""

    def __init__(self, eps: float = 1e-5, shift: float = 5.0, num_train_timesteps: int = 1000):
        super().__init__()
        if num_train_timesteps <= 0:
            raise ValueError(f"num_train_timesteps must be positive, got {num_train_timesteps}")
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)
        self._y_min, self._weight_norm_const = self._precompute_training_weight_stats()

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def _precompute_training_weight_stats(self) -> tuple[float, float]:
        steps = self.num_train_timesteps
        u_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64, device="cpu")[:-1]
        t_grid = self._phi(u_grid, self.shift) * float(steps)
        y_grid = torch.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
        y_min = float(y_grid.min().item())
        norm_const = float((y_grid - y_min).mean().item())
        return y_min, norm_const

    def sample_training_t(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        u = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
        return (self._phi(u, self.shift) * float(self.num_train_timesteps)).to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.to(dtype=torch.float32)
        steps = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        weight = (y - self._y_min) / (self._weight_norm_const + self.eps)
        return weight.reshape(()) if weight.numel() == 1 else weight

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        sigma = (timestep.to(dtype=torch.float32) / float(self.num_train_timesteps)).to(
            original_samples.device, dtype=original_samples.dtype
        )
        if sigma.ndim > 0:
            sigma = sigma.view(-1, *([1] * (original_samples.ndim - 1)))
        return (1.0 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return noise - sample

    def build_inference_schedule(
        self,
        num_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        u_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
        sigma_steps = self._phi(u_steps, self.shift)
        timesteps = sigma_steps[:-1] * float(self.num_train_timesteps)
        deltas = sigma_steps[1:] - sigma_steps[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(x_t: torch.Tensor, pred_velocity: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        delta = delta.to(x_t.device, dtype=x_t.dtype)
        if delta.ndim > 0:
            delta = delta.view(-1, *([1] * (x_t.ndim - 1)))
        return x_t + pred_velocity * delta
