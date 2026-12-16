"""Configuration dataclasses for SG-VLA (Semantic-Geometric Decoupled VLA)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union, get_args, get_origin, get_type_hints

ALL_LIBERO_SUITES: Tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

DEFAULT_QWEN35_DIR = "pretrained_weights/qwen3_5_2b"
DEFAULT_DINO_MODEL = "facebook/dinov2-with-registers-large"
DEFAULT_VJEPA_MODEL = "vjepa2_1_vit_large_384"


@dataclass
class SGVLAConfig:
    """Model architecture configuration for SG-VLA.

    Default values define the canonical 3.40B (2.88B trainable) SG-VLA model:
    - VLM semantic backbone: Qwen3.5-2B with K=8 learnable Semantic Intent Queries
      and ``semantic_only`` Action Cross-Attention (zero VLM visual-patch leakage).
    - Geometric spatial stream: trainable DINOv2-with-registers-Large +
      Intent-Guided GridSampler (16 coords/view x 2 views = 32 tokens).
    - Physical dynamics stream: frozen V-JEPA 2.1 ViT-L/16 + language/intent-
      conditioned 7h+7v Axis-Spatial Compactor (14 tokens/view x 2 views = 28 tokens).
    - Action Expert: 30-layer, 1280-dim Flow-Matching DiT (Wan2.2-TI2V-5B init)
      attending to 6-interval Full-Attention-anchored fused Qwen3.5 semantic states
      plus proprioceptive context token.
    """

    # Identity
    model_family: str = "sg_vla"

    # Qwen3.5-2B VLM semantic backbone + Semantic-Geometric Decoupling
    qwen_model_name_or_path: str = DEFAULT_QWEN35_DIR
    qwen_hidden_dim: int = 2048
    qwen_num_layers: int = 24
    qwen_full_attn_layers: Tuple[int, ...] = (3, 7, 11, 15, 19, 23)
    qwen_cross_num_intervals: int = 6
    qwen_cross_init_off_anchor_logit: float = -6.0
    qwen_image_size: Optional[int] = 256
    qwen_num_intent_queries: int = 8
    qwen_freeze_backbone: bool = False
    qwen_freeze_vision: bool = False
    qwen_freeze_embed_tokens: bool = True

    # Multi-view geometry & V-JEPA teacher
    per_view_image_size: Tuple[int, int] = (224, 224)
    per_view_image_sizes: Tuple[Tuple[int, int], ...] = ((224, 224), (224, 224))
    num_views: int = 2
    image_patch_size: int = 16
    teacher_dim: int = 1024
    teacher_latent_norm_enabled: bool = True
    dino_spatial_mean: Optional[Tuple[float, ...]] = None
    dino_spatial_global_scale: float = 1.0

    # V-JEPA 2.1 Axis-Spatial Compactor (Z_t: 2 views x (7h + 7v) = 28 tokens)
    compact_num_tokens: int = 28
    compact_dim: int = 384
    compact_depth: int = 4
    compact_num_heads: int = 6
    compact_head_dim: int = 64
    compact_mlp_ratio: float = 4.0
    compact_dropout: float = 0.0
    compact_norm_output: bool = True
    compact_spatial_h_tokens: int = 7
    compact_spatial_v_tokens: int = 7
    compact_spatial_band_rows: int = 2
    compact_spatial_band_cols: int = 2
    compact_conditioning_dim: int = 2048

    # DINOv2-Large + Intent-Guided GridSampler (V_t: 2 views x 16 = 32 tokens)
    current_spatial_dino_model_name_or_path: str = DEFAULT_DINO_MODEL
    grid_sampler_num_tokens: int = 16
    grid_sampler_coord_embed: bool = True
    grid_sampler_task_conditioned: bool = True

    # Action & proprioceptive state
    action_dim: int = 7
    used_action_channel_ids: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    action_per_frame: int = 2
    future_blocks: int = 16
    proprio_dim: int = 8
    use_proprio: bool = True

    # 30-layer Flow-Matching Cross-Attn Action Expert
    action_hidden_dim: int = 1280
    num_layers: int = 30
    num_heads: int = 10
    head_dim: int = 128
    action_mlp_ratio: float = 4.0
    dropout: float = 0.0
    eps: float = 1e-6

    # Continuous-time Flow Matching scheduler
    flow_shift: float = 5.0
    flow_num_train_timesteps: int = 1000
    flow_eps: float = 1e-5

    # Runtime
    use_gradient_checkpointing: bool = False

    def resolved(self) -> "SGVLAConfig":
        cfg = SGVLAConfig(**asdict(self))
        cfg.per_view_image_sizes = tuple((int(h), int(w)) for h, w in cfg.per_view_image_sizes)
        cfg.per_view_image_size = cfg.per_view_image_sizes[0]
        cfg.qwen_full_attn_layers = tuple(int(i) for i in cfg.qwen_full_attn_layers)
        cfg.used_action_channel_ids = tuple(int(i) for i in cfg.used_action_channel_ids)
        if cfg.dino_spatial_mean is not None:
            cfg.dino_spatial_mean = tuple(float(v) for v in cfg.dino_spatial_mean)
        cfg.dino_spatial_global_scale = float(cfg.dino_spatial_global_scale or 1.0)
        cfg.qwen_num_intent_queries = int(cfg.qwen_num_intent_queries)
        if cfg.qwen_num_intent_queries < 0:
            raise ValueError(f"qwen_num_intent_queries must be >= 0, got {cfg.qwen_num_intent_queries}")
        if not bool(cfg.use_proprio):
            cfg.proprio_dim = 0
        return cfg

    @property
    def action_horizon(self) -> int:
        return int(self.future_blocks) * int(self.action_per_frame)


@dataclass
class TrainConfig:
    """Canonical LIBERO training hyperparameters for SG-VLA (Global BS=128, 30K steps)."""

    dataset_root: str = "data/libero_cached"
    suites: Tuple[str, ...] = ALL_LIBERO_SUITES
    output_dir: str = "train_out/sg_vla_libero"

    # Optimization (clean recipe: no destructive image/proprio aug, gentle VLM fine-tuning)
    max_steps: int = 30_000
    warmup_ratio: float = 0.05
    learning_rate: float = 1.0e-4
    qwen_lr_scale: float = 0.2
    qwen_vision_lr_scale: float = 0.1
    dino_lr_scale: float = 1.0
    action_lr_scale: float = 1.0
    weight_decay: float = 1.0e-3
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1.0e-8
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    min_lr_ratio: float = 0.1
    use_flow_training_weight: bool = True

    # Data normalization & format
    action_norm_mode: str = "z-score"
    action_clip_norm: float = 5.0
    proprio_norm_mode: str = "min/max"
    proprio_norm_clip: float = 5.0
    instruction_template: str = "{task}"
    teacher_type: str = "vjepa"
    teacher_compression_frames: int = 2
    teacher_compression_skip: int = 1
    eval_vjepa_anchor_temporal_mode: str = "prev_or_self"
    eval_vjepa_anchor_prev_offset: int = 1
    seed: int = 42


def _coerce_field(val: Any, annotation: Any, default: Any, field_name: str) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    is_optional = (origin is Union) and (type(None) in args)
    target_type = next((a for a in args if a is not type(None)), annotation) if is_optional else annotation

    if val is None:
        if field_name == "proprio_dim":
            return 0
        if field_name == "dino_spatial_global_scale":
            return 1.0
        return None if is_optional else default

    if target_type is bool:
        return bool(val)
    if target_type is int:
        return int(val)
    if target_type is float:
        return float(val)
    if target_type is str:
        return str(val)
    if get_origin(target_type) is tuple:
        t_args = get_args(target_type)
        if t_args and t_args[0] is int:
            return tuple(int(v) for v in val)
        if t_args and t_args[0] is float:
            return tuple(float(v) for v in val)
        if t_args and get_origin(t_args[0]) is tuple:
            return tuple((int(h), int(w)) for h, w in val)
    return val


_SGVLA_TYPE_HINTS: Optional[Dict[str, Any]] = None


def build_sg_vla_config(cfg_like: Any) -> SGVLAConfig:
    """Build a validated ``SGVLAConfig`` from a dict, checkpoint payload, or config object.

    Extra keys from legacy Copper-Policy / Qwen3.5-Copper checkpoints are safely ignored,
    allowing direct loading of exported ``policy_step_*.pt`` checkpoints.
    """
    global _SGVLA_TYPE_HINTS
    if isinstance(cfg_like, SGVLAConfig):
        return cfg_like.resolved()

    if _SGVLA_TYPE_HINTS is None:
        _SGVLA_TYPE_HINTS = get_type_hints(SGVLAConfig)

    is_dict = isinstance(cfg_like, dict)
    kwargs: Dict[str, Any] = {}
    for f in fields(SGVLAConfig):
        if f.name in {"model_family", "per_view_image_size", "per_view_image_sizes"}:
            continue
        present = (f.name in cfg_like) if is_dict else hasattr(cfg_like, f.name)
        if not present:
            continue
        raw_val = cfg_like[f.name] if is_dict else getattr(cfg_like, f.name)
        kwargs[f.name] = _coerce_field(raw_val, _SGVLA_TYPE_HINTS[f.name], f.default, f.name)

    num_views = int(kwargs.get("num_views", SGVLAConfig.num_views))
    raw_sizes = cfg_like.get("per_view_image_sizes") if is_dict else getattr(cfg_like, "per_view_image_sizes", None)
    if raw_sizes is None:
        raw_single = (
            cfg_like.get("per_view_image_size", SGVLAConfig.per_view_image_size)
            if is_dict
            else getattr(cfg_like, "per_view_image_size", SGVLAConfig.per_view_image_size)
        )
        base_sz = tuple(raw_single if raw_single is not None else SGVLAConfig.per_view_image_size)
        per_view_sizes = tuple((int(base_sz[0]), int(base_sz[1])) for _ in range(num_views))
    else:
        per_view_sizes = tuple((int(h), int(w)) for h, w in raw_sizes)

    kwargs["model_family"] = "sg_vla"
    kwargs["per_view_image_size"] = per_view_sizes[0]
    kwargs["per_view_image_sizes"] = per_view_sizes
    return SGVLAConfig(**kwargs).resolved()


__all__ = [
    "ALL_LIBERO_SUITES",
    "DEFAULT_DINO_MODEL",
    "DEFAULT_QWEN35_DIR",
    "DEFAULT_VJEPA_MODEL",
    "SGVLAConfig",
    "TrainConfig",
    "build_sg_vla_config",
]
