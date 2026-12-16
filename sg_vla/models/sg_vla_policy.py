"""Unified SG-VLA (Semantic-Geometric Decoupled Vision-Language-Action) Policy.

Architecture overview:
1. **Semantic Stream (Qwen3.5-2B + K=8 Semantic Intent Queries)**:
   Processes multi-view RGB images and natural-language instructions once, appends
   ``K=8`` learnable Semantic Intent Queries, and slices out strictly post-vision
   semantic tokens ``[Text, Intent]`` (zero VLM visual-patch leakage to the action head).
2. **Physical Dynamics Stream (Z_t, 28 tokens)**:
   Frozen V-JEPA 2.1 spatial features compressed by the intent-conditioned 7h+7v
   ``AxisSpatialPhysicsCompactor``.
3. **Geometric Spatial Stream (V_t, 32 tokens)**:
   Trainable DINOv2-Large spatial features sampled at 16 intent-steered coordinates per
   view by ``IntentGuidedGridSampler``.
4. **Action Expert (30-layer Flow-Matching DiT, Wan2.2-TI2V-5B initialized)**:
   Attends over ``[Z_t, V_t, A_noisy]`` with block-causal self-attention and cross-attends
   to 6-interval fused Qwen3.5 semantic states + proprioceptive context token.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn

from sg_vla.config import SGVLAConfig, build_sg_vla_config

from .action_expert import (
    SGActionExpertStack,
    build_action_expert_internal_mask,
    resize_wan22_tensor,
)
from .backbone_presets import qwen35_cache_dir, wan_source_dir
from .blocks import (
    ContinuousFlowMatcher,
    precompute_freqs_cis,
    precompute_video_rope_freqs,
    sinusoidal_embedding_1d,
)
from .physics_compactor import AxisSpatialPhysicsCompactor
from .precision import enforce_fp32_precision, preserve_fp32_across_apply
from .qwen35_backbone import Qwen35SemanticBackbone
from .spatial_encoder import IntentGuidedGridSampler, LearnableDinoSpatialEncoder


class SGVLAPolicy(nn.Module):
    """Semantic-Geometric Decoupled VLA policy for continuous robot manipulation."""

    def __init__(
        self,
        config: SGVLAConfig,
        *,
        load_pretrained_backbones: bool = True,
        qwen_custom_config=None,
        qwen_tokenizer=None,
        dino_override: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.config = config.resolved()
        cfg = self.config

        self.num_views = int(cfg.num_views)
        self.teacher_dim = int(cfg.teacher_dim)
        self.action_dim = int(cfg.action_dim)
        self.action_hidden_dim = int(cfg.action_hidden_dim)
        self.action_per_frame = int(cfg.action_per_frame)
        self.future_blocks = int(cfg.future_blocks)
        self.proprio_dim = int(cfg.proprio_dim) if bool(cfg.use_proprio) else 0

        self.per_view_image_sizes = cfg.per_view_image_sizes
        self.per_view_grid_sizes = tuple(
            (h // int(cfg.image_patch_size), w // int(cfg.image_patch_size))
            for h, w in self.per_view_image_sizes
        )
        self.virtual_grid_h = max(gh for gh, _ in self.per_view_grid_sizes)
        self.virtual_grid_w = sum(gw for _, gw in self.per_view_grid_sizes)

        action_channel_mask = torch.zeros(self.action_dim, dtype=torch.bool)
        action_channel_mask[list(cfg.used_action_channel_ids)] = True
        self.register_buffer("action_channel_mask", action_channel_mask, persistent=False)

        # 1. Qwen3.5-2B VLM semantic backbone + K=8 Semantic Intent Queries
        self.qwen = Qwen35SemanticBackbone(
            cfg.qwen_model_name_or_path,
            load_pretrained=load_pretrained_backbones,
            freeze_backbone=cfg.qwen_freeze_backbone,
            freeze_vision=cfg.qwen_freeze_vision,
            freeze_embed_tokens=cfg.qwen_freeze_embed_tokens,
            image_size=cfg.qwen_image_size,
            num_intent_queries=cfg.qwen_num_intent_queries,
            custom_config=qwen_custom_config,
            tokenizer=qwen_tokenizer,
        )
        qwen_hidden_dim = int(self.qwen.hidden_size)
        qwen_num_layers = int(self.qwen.num_layers)
        self.config.qwen_hidden_dim = qwen_hidden_dim
        self.config.qwen_num_layers = qwen_num_layers
        self.config.qwen_full_attn_layers = self.qwen.full_attn_layer_indices
        self.config.compact_conditioning_dim = qwen_hidden_dim

        # 2. Geometric spatial encoder (DINOv2-Large)
        if dino_override is not None:
            self.current_spatial_dino_encoder = dino_override
            spatial_source_dim = int(getattr(dino_override, "hidden_dim", self.teacher_dim))
        else:
            self.current_spatial_dino_encoder = LearnableDinoSpatialEncoder(
                model_name_or_path=str(cfg.current_spatial_dino_model_name_or_path),
                num_views=self.num_views,
                per_view_grid_sizes=self.per_view_grid_sizes,
                use_gradient_checkpointing=bool(cfg.use_gradient_checkpointing),
                load_pretrained=load_pretrained_backbones,
            )
            spatial_source_dim = int(self.current_spatial_dino_encoder.hidden_dim)

        # 3. Physical dynamics compactor (V-JEPA 2.1 -> 28 axis-spatial tokens Z_t)
        self.compactor = AxisSpatialPhysicsCompactor(
            input_dim=self.teacher_dim,
            output_dim=int(cfg.compact_dim),
            conditioning_dim=qwen_hidden_dim,
            num_tokens=int(cfg.compact_num_tokens),
            depth=int(cfg.compact_depth),
            num_heads=int(cfg.compact_num_heads),
            head_dim=int(cfg.compact_head_dim),
            mlp_ratio=float(cfg.compact_mlp_ratio),
            dropout=float(cfg.compact_dropout),
            eps=float(cfg.eps),
            norm_output=bool(cfg.compact_norm_output),
            num_views=self.num_views,
            per_view_grid_sizes=self.per_view_grid_sizes,
            spatial_band_rows=int(cfg.compact_spatial_band_rows),
            spatial_band_cols=int(cfg.compact_spatial_band_cols),
        )
        self.compact_anchor_proj = nn.Linear(int(cfg.compact_dim), self.action_hidden_dim)
        self.compact_hidden_query_embed = nn.Parameter(
            torch.zeros(1, int(cfg.compact_num_tokens), self.action_hidden_dim)
        )
        nn.init.normal_(self.compact_hidden_query_embed, std=0.02)

        # 4. Intent-Guided DINOv2 GridSampler (32 geometric tokens V_t)
        self.abstract_grid_sampler = IntentGuidedGridSampler(
            source_dim=spatial_source_dim,
            hidden_dim=self.action_hidden_dim,
            conditioning_dim=(qwen_hidden_dim if bool(cfg.grid_sampler_task_conditioned) else 0),
            num_views=self.num_views,
            num_tokens=int(cfg.grid_sampler_num_tokens),
            per_view_grid_sizes=self.per_view_grid_sizes,
            coord_embed=bool(cfg.grid_sampler_coord_embed),
        )

        # 5. Proprio context projection, action projections, and AdaLN Time MLP
        self.context_proprio_in: Optional[nn.Linear] = (
            nn.Linear(self.proprio_dim, qwen_hidden_dim) if self.proprio_dim > 0 else None
        )
        self.action_in = nn.Linear(self.action_dim, self.action_hidden_dim)
        self.action_type_embed = nn.Parameter(torch.zeros(1, 1, self.action_hidden_dim))
        self.action_head = nn.Linear(self.action_hidden_dim, self.action_dim)
        self.action_time_mlp = nn.Sequential(
            nn.Linear(self.action_hidden_dim, self.action_hidden_dim),
            nn.SiLU(),
            nn.Linear(self.action_hidden_dim, self.action_hidden_dim * 6),
        )

        # 6. 30-layer Cross-Attention Flow-Matching Action Expert
        self.action_expert = SGActionExpertStack(
            num_layers=int(cfg.num_layers),
            hidden_dim=self.action_hidden_dim,
            ffn_dim=int(round(self.action_hidden_dim * float(cfg.action_mlp_ratio))),
            num_heads=int(cfg.num_heads),
            head_dim=int(cfg.head_dim),
            num_qwen_layers=qwen_num_layers,
            qwen_hidden_dim=qwen_hidden_dim,
            cross_num_intervals=int(cfg.qwen_cross_num_intervals),
            cross_init_off_anchor_logit=float(cfg.qwen_cross_init_off_anchor_logit),
            eps=float(cfg.eps),
            dropout=float(cfg.dropout),
            use_gradient_checkpointing=bool(cfg.use_gradient_checkpointing),
        )

        # 7. Flow Matching scheduler & RoPE caches
        self.flow = ContinuousFlowMatcher(
            eps=float(cfg.flow_eps),
            shift=float(cfg.flow_shift),
            num_train_timesteps=int(cfg.flow_num_train_timesteps),
        )

        rope_cache_len = max(
            256,
            self.future_blocks * self.action_per_frame + 64,
            self.virtual_grid_h + self.virtual_grid_w + 64,
        )
        self._video_rope_f_freqs, self._video_rope_h_freqs, self._video_rope_w_freqs = precompute_video_rope_freqs(
            int(cfg.head_dim), end=rope_cache_len
        )
        self._action_rope_freqs = precompute_freqs_cis(int(cfg.head_dim), end=rope_cache_len)
        self._self_attn_freqs_cache: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._build_self_attn_freqs(
            z_len=int(cfg.compact_num_tokens),
            v_len=int(cfg.grid_sampler_num_tokens) * self.num_views,
            action_len=self.future_blocks * self.action_per_frame,
            device=torch.device("cpu"),
        )

        # 8. V-JEPA teacher normalization buffers (always kept in FP32)
        if cfg.dino_spatial_mean is not None and bool(cfg.teacher_latent_norm_enabled):
            mean_t = torch.tensor(cfg.dino_spatial_mean, dtype=torch.float32)
        else:
            mean_t = torch.empty(0, dtype=torch.float32)
        self.register_buffer("_dino_spatial_mean", mean_t, persistent=True)
        self.register_buffer(
            "_dino_spatial_scale", torch.tensor(float(cfg.dino_spatial_global_scale or 1.0), dtype=torch.float32), persistent=True
        )

    def _apply(self, fn, recurse: bool = True):
        return preserve_fp32_across_apply(self, super()._apply, fn, recurse=recurse)

    def apply_precision_policy(self) -> None:
        enforce_fp32_precision(self)

    def set_vjepa_norm(self, mean: Sequence[float] | torch.Tensor, global_scale: float) -> None:
        self._dino_spatial_mean = torch.as_tensor(mean, dtype=torch.float32, device=self._dino_spatial_mean.device)
        self._dino_spatial_scale = torch.tensor(
            float(global_scale), dtype=torch.float32, device=self._dino_spatial_scale.device
        )

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.config.use_gradient_checkpointing = enabled
        self.qwen.set_gradient_checkpointing(enabled)
        self.action_expert.use_gradient_checkpointing = enabled
        if hasattr(self.current_spatial_dino_encoder, "set_gradient_checkpointing"):
            self.current_spatial_dino_encoder.set_gradient_checkpointing(enabled)

    @torch.no_grad()
    def init_from_wan22_pretrained(self, wan_dir: Optional[Path | str] = None) -> Dict[str, int]:
        """Initialize the 30-layer Action Expert from ``Wan2.2-TI2V-5B-Diffusers`` transformer.

        Transfers 332 source tensors via dimension-adaptive interpolation with fan-in
        variance preservation:
        - ``condition_embedder.time_proj`` -> ``action_time_mlp.2``
        - All 30 blocks: ``scale_shift_table`` -> ``modulation``,
          ``attn1.{to_q,to_k,to_v,to_out.0,norm_q,norm_k}`` -> ``self_attn.{q,k,v,o,norm_q,norm_k}``.
        ``cross_attn.o`` remains zero-initialized so cross-attention preserves the pretrained
        residual stream at step 0.
        """
        from safetensors import safe_open

        wdir = Path(wan_dir) if wan_dir is not None else wan_source_dir()
        index_file = wdir / "diffusion_pytorch_model.safetensors.index.json"
        single_file = wdir / "diffusion_pytorch_model.safetensors"
        if index_file.is_file():
            weight_map: Dict[str, str] = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        elif single_file.is_file():
            with safe_open(str(single_file), framework="pt", device="cpu") as sf:
                weight_map = {k: single_file.name for k in sf.keys()}
        else:
            raise FileNotFoundError(
                f"Wan2.2 transformer weights not found at {wdir}. "
                "Run `python scripts/download_weights.py wan --yes` first."
            )

        mapping: list[tuple[str, str]] = [
            ("condition_embedder.time_proj.weight", "action_time_mlp.2.weight"),
            ("condition_embedder.time_proj.bias", "action_time_mlp.2.bias"),
        ]
        block_pairs = (
            ("scale_shift_table", "modulation"),
            ("attn1.norm_q.weight", "self_attn.norm_q.weight"),
            ("attn1.norm_k.weight", "self_attn.norm_k.weight"),
            ("attn1.to_q.weight", "self_attn.q.weight"),
            ("attn1.to_q.bias", "self_attn.q.bias"),
            ("attn1.to_k.weight", "self_attn.k.weight"),
            ("attn1.to_k.bias", "self_attn.k.bias"),
            ("attn1.to_v.weight", "self_attn.v.weight"),
            ("attn1.to_v.bias", "self_attn.v.bias"),
            ("attn1.to_out.0.weight", "self_attn.o.weight"),
            ("attn1.to_out.0.bias", "self_attn.o.bias"),
        )
        for layer_idx in range(len(self.action_expert.blocks)):
            if f"blocks.{layer_idx}.scale_shift_table" not in weight_map:
                break
            for wan_sub, act_sub in block_pairs:
                mapping.append((f"blocks.{layer_idx}.{wan_sub}", f"action_expert.blocks.{layer_idx}.{act_sub}"))

        param_dict = dict(self.named_parameters())
        by_shard: Dict[str, list[tuple[str, str]]] = {}
        for wan_key, tgt_key in mapping:
            shard_name = weight_map.get(wan_key)
            if shard_name is None:
                raise KeyError(f"Missing expected Wan2.2 key `{wan_key}` in {wdir}")
            by_shard.setdefault(shard_name, []).append((wan_key, tgt_key))

        loaded = 0
        for shard_name, items in by_shard.items():
            with safe_open(str(wdir / shard_name), framework="pt", device="cpu") as sf:
                for wan_key, tgt_key in items:
                    tgt_param = param_dict.get(tgt_key)
                    if tgt_param is None:
                        continue
                    resized = resize_wan22_tensor(sf.get_tensor(wan_key), tuple(tgt_param.shape))
                    tgt_param.data.copy_(resized.to(device=tgt_param.device, dtype=tgt_param.dtype))
                    loaded += 1
        return {"wan_source_tensors": loaded, "initialized_target_tensors": loaded}

    @staticmethod
    def _runtime_compute_dtype(device: torch.device, fallback: torch.dtype) -> torch.dtype:
        if device.type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_dtype("cuda")
        if device.type == "cpu" and torch.is_autocast_enabled():
            return torch.get_autocast_dtype("cpu")
        return fallback

    def _normalize_vjepa_spatial(self, spatial: torch.Tensor) -> torch.Tensor:
        if spatial.ndim == 2:
            spatial = spatial.unsqueeze(0)
        if not bool(self.config.teacher_latent_norm_enabled) or self._dino_spatial_mean.numel() == 0:
            return spatial.float()
        mean = self._dino_spatial_mean.to(device=spatial.device, dtype=torch.float32).view(1, 1, -1)
        scale = self._dino_spatial_scale.to(device=spatial.device, dtype=torch.float32).clamp_min(1e-6)
        return (spatial.float() - mean) / scale

    def _view_origin_coord(self, view_idx: int) -> tuple[int, int]:
        return 0, sum(gw for _, gw in self.per_view_grid_sizes[: int(view_idx)])

    def _video_rope_from_coords(
        self, frame_ids: torch.Tensor, row_ids: torch.Tensor, col_ids: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat(
            (
                self._video_rope_f_freqs.to(device=frame_ids.device)[frame_ids],
                self._video_rope_h_freqs.to(device=row_ids.device)[row_ids],
                self._video_rope_w_freqs.to(device=col_ids.device)[col_ids],
            ),
            dim=-1,
        ).unsqueeze(1)

    def _build_self_attn_freqs(
        self,
        *,
        z_len: int,
        v_len: int,
        action_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device)
        dev_key = (int(z_len), int(v_len), int(action_len), str(dev))
        cached = self._self_attn_freqs_cache.get(dev_key)
        if cached is not None:
            return cached

        cpu_key = (int(z_len), int(v_len), int(action_len), "cpu")
        cpu_cached = self._self_attn_freqs_cache.get(cpu_key)
        if cpu_cached is not None:
            moved = (cpu_cached[0].to(device=dev), cpu_cached[1].to(device=dev))
            self._self_attn_freqs_cache[dev_key] = moved
            return moved

        cpu = torch.device("cpu")
        type_ids = self.compactor.layout_query_type_ids[:z_len].detach().cpu().tolist()
        slot_ids = self.compactor.layout_query_slot_ids[:z_len].detach().cpu().tolist()
        view_ids = self.compactor.layout_query_view_ids[:z_len].detach().cpu().tolist()
        band_r = int(self.config.compact_spatial_band_rows)
        band_c = int(self.config.compact_spatial_band_cols)

        row_vals = [0] * z_len
        col_vals = [0] * z_len
        for idx in range(z_len):
            v_id, s_id, t_id = int(view_ids[idx]), int(slot_ids[idx]), int(type_ids[idx])
            r0, c0 = self._view_origin_coord(v_id)
            gh, gw = self.per_view_grid_sizes[v_id]
            if t_id == 0:
                row_vals[idx] = r0 + min(s_id * band_r, gh - 1)
                col_vals[idx] = c0
            else:
                row_vals[idx] = r0
                col_vals[idx] = c0 + min(s_id * band_c, gw - 1)

        z_freqs = self._video_rope_from_coords(
            torch.zeros(z_len, device=cpu, dtype=torch.long),
            torch.tensor(row_vals, device=cpu, dtype=torch.long),
            torch.tensor(col_vals, device=cpu, dtype=torch.long),
        )
        v_freqs = self._video_rope_from_coords(
            torch.zeros(v_len, device=cpu, dtype=torch.long),
            torch.arange(v_len, device=cpu, dtype=torch.long),
            torch.zeros(v_len, device=cpu, dtype=torch.long),
        )
        prefix_freqs_cpu = torch.cat((z_freqs, v_freqs), dim=0)
        action_freqs_cpu = self._action_rope_freqs[1 : action_len + 1].view(action_len, 1, -1).to(device=cpu).clone()

        self._self_attn_freqs_cache[cpu_key] = (prefix_freqs_cpu, action_freqs_cpu)
        if dev == cpu:
            return prefix_freqs_cpu, action_freqs_cpu
        moved = (prefix_freqs_cpu.to(device=dev), action_freqs_cpu.to(device=dev))
        self._self_attn_freqs_cache[dev_key] = moved
        return moved

    def _time_mod_scalar(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        mlp_dtype = self.action_time_mlp[0].weight.dtype
        t_emb = sinusoidal_embedding_1d(self.action_hidden_dim, timestep, out_dtype=mlp_dtype)
        return self.action_time_mlp(t_emb).to(dtype=dtype)

    def _build_prefix_time_mod(
        self, batch_size: int, prefix_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        zero_t = torch.zeros(batch_size, device=device, dtype=dtype)
        return self._time_mod_scalar(zero_t, dtype=dtype).unsqueeze(1).expand(batch_size, prefix_len, -1)

    def _build_action_time_mod(
        self, t_act: torch.Tensor, action_len: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if t_act.ndim == 2:
            bsz, seq = t_act.shape
            return self._time_mod_scalar(t_act.reshape(-1), dtype=dtype).view(bsz, seq, -1)
        return self._time_mod_scalar(t_act, dtype=dtype).unsqueeze(1).expand(t_act.shape[0], action_len, -1)

    def _build_visual_prefix(
        self,
        input_pixels: Sequence[torch.Tensor],
        anchor_vjepa_spatial: torch.Tensor,
        *,
        intent_context: torch.Tensor,
        intent_context_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        device = input_pixels[0].device
        vjepa_norm = self._normalize_vjepa_spatial(anchor_vjepa_spatial.to(device=device))
        dino_spatial = self.current_spatial_dino_encoder(input_pixels)

        # Physical stream Z_t (28 tokens)
        comp_dtype = next(self.compactor.parameters()).dtype
        z_now = self.compactor(
            vjepa_norm.to(dtype=comp_dtype),
            conditioning_context=intent_context.to(dtype=comp_dtype),
            conditioning_mask=intent_context_mask,
        )
        z_tokens = self.compact_anchor_proj(z_now.to(dtype=self.compact_anchor_proj.weight.dtype))
        z_tokens = z_tokens + self.compact_hidden_query_embed[:, : z_tokens.shape[1], :].to(
            device=z_tokens.device, dtype=z_tokens.dtype
        )
        z_tokens = z_tokens.to(dtype=dtype)

        # Geometric stream V_t (32 intent-steered tokens)
        v_tokens, _coords = self.abstract_grid_sampler(
            dino_spatial.to(dtype=self.abstract_grid_sampler.sampled_visual_proj.weight.dtype),
            conditioning_context=(intent_context if self.config.grid_sampler_task_conditioned else None),
            conditioning_mask=(intent_context_mask if self.config.grid_sampler_task_conditioned else None),
        )
        v_tokens = v_tokens.to(dtype=dtype)

        prefix_tokens = torch.cat((z_tokens, v_tokens), dim=1)
        meta = {
            "z_len": int(z_tokens.shape[1]),
            "v_len": int(v_tokens.shape[1]),
            "prefix_len": int(z_tokens.shape[1] + v_tokens.shape[1]),
        }
        return prefix_tokens, z_now, meta

    def _build_proprio_context_token(
        self, proprio: Optional[torch.Tensor], *, device: torch.device, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if self.proprio_dim <= 0 or self.context_proprio_in is None:
            return None
        if proprio is None:
            raise ValueError(f"proprio is required (proprio_dim={self.proprio_dim}) but got None")
        p = proprio.to(device=device, dtype=self.context_proprio_in.weight.dtype)
        if p.ndim == 1:
            p = p.unsqueeze(0)
        return self.context_proprio_in(p).unsqueeze(1).to(dtype=dtype)

    @staticmethod
    def _build_cross_context_masks(
        semantic_mask: torch.Tensor,
        *,
        prefix_len: int,
        action_len: int,
        has_proprio_context: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Visual prefix ``[Z_t, V_t]`` attends to ``[Text, Intent]``; Actions attend to ``[Text, Intent, Proprio]``."""
        qmask = semantic_mask.to(dtype=torch.bool)
        if not has_proprio_context:
            return qmask, qmask, qmask
        bsz = qmask.shape[0]
        device = qmask.device
        prefix_mask = torch.cat((qmask, torch.zeros((bsz, 1), dtype=torch.bool, device=device)), dim=1)
        action_mask = torch.cat((qmask, torch.ones((bsz, 1), dtype=torch.bool, device=device)), dim=1)
        full_mask = torch.cat(
            (
                prefix_mask[:, None, None, :].expand(bsz, 1, prefix_len, -1),
                action_mask[:, None, None, :].expand(bsz, 1, action_len, -1),
            ),
            dim=2,
        )
        return full_mask, prefix_mask, action_mask

    def _build_action_tokens(self, noisy_actions: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        tok = self.action_in(noisy_actions.to(dtype=self.action_in.weight.dtype))
        return (tok + self.action_type_embed.to(device=tok.device, dtype=tok.dtype)).to(dtype=dtype)

    def _expand_action_channel_mask(self, batch_size: int, horizon: int, device: torch.device) -> torch.Tensor:
        return self.action_channel_mask.to(device=device).view(1, 1, self.action_dim).expand(batch_size, horizon, -1)

    def forward_train(
        self,
        input_pixels: Sequence[torch.Tensor],
        anchor_vjepa_spatial: torch.Tensor,
        actions: torch.Tensor,
        *,
        task_texts: Sequence[str],
        proprio: Optional[torch.Tensor] = None,
        action_is_pad: Optional[torch.Tensor] = None,
        use_flow_training_weight: bool = True,
        timestep_action_override: Optional[torch.Tensor] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        device = input_pixels[0].device
        dtype = self._runtime_compute_dtype(device, self.action_in.weight.dtype)
        batch_size = int(input_pixels[0].shape[0])
        horizon = self.future_blocks * self.action_per_frame

        # 1. Decoupled semantic pass (Qwen3.5-2B + K=8 Intent Queries -> strictly post-vision states)
        qwen_out = self.qwen.forward_semantic(input_pixels=input_pixels, task_texts=task_texts)

        # 2. Intent-steered dual visual prefix [Z_t (28), V_t (32)] + proprio context token
        prefix_tokens, z_now, meta = self._build_visual_prefix(
            input_pixels=input_pixels,
            anchor_vjepa_spatial=anchor_vjepa_spatial,
            intent_context=qwen_out.intent_context,
            intent_context_mask=qwen_out.intent_context_mask,
            dtype=dtype,
        )
        proprio_ctx_token = self._build_proprio_context_token(proprio, device=device, dtype=dtype)
        full_cross_mask, _, _ = self._build_cross_context_masks(
            qwen_out.semantic_context_mask,
            prefix_len=meta["prefix_len"],
            action_len=horizon,
            has_proprio_context=(proprio_ctx_token is not None),
        )

        # 3. Continuous-time Flow-Matching corruption on action chunk
        action_channel_mask_f = self._expand_action_channel_mask(batch_size, horizon, device).to(dtype=dtype)
        actions_clean = actions.to(device=device, dtype=dtype) * action_channel_mask_f
        t_act = (
            timestep_action_override.to(device=device, dtype=dtype)
            if timestep_action_override is not None
            else self.flow.sample_training_t(batch_size, device=device, dtype=dtype, generator=noise_generator)
        )
        noise_act = (
            torch.randn(actions_clean.shape, device=device, dtype=dtype, generator=noise_generator)
            * action_channel_mask_f
        )
        noisy_act = self.flow.add_noise(actions_clean, noise_act, t_act) * action_channel_mask_f
        target_vel = self.flow.training_target(actions_clean, noise_act) * action_channel_mask_f

        action_tokens = self._build_action_tokens(noisy_act, dtype=dtype)
        full_tokens = torch.cat((prefix_tokens, action_tokens), dim=1)

        prefix_tmod = self._build_prefix_time_mod(batch_size, meta["prefix_len"], device, dtype)
        action_tmod = self._build_action_time_mod(t_act, horizon, dtype)
        full_tmod = torch.cat((prefix_tmod, action_tmod), dim=1)

        internal_mask = build_action_expert_internal_mask(
            batch_size=batch_size,
            physics_len=meta["z_len"],
            spatial_len=meta["v_len"],
            action_len=horizon,
            device=device,
        )
        prefix_freqs, action_freqs = self._build_self_attn_freqs(
            z_len=meta["z_len"], v_len=meta["v_len"], action_len=horizon, device=device
        )
        full_freqs = torch.cat((prefix_freqs, action_freqs), dim=0)

        # 4. 30-layer Cross-Attention Action Expert
        out_tokens = self.action_expert(
            full_tokens,
            full_tmod,
            internal_mask=internal_mask,
            self_freqs=full_freqs,
            qwen_hidden_states=qwen_out.semantic_hidden_states,
            cross_extra_context=proprio_ctx_token,
            cross_context_mask=full_cross_mask,
        )
        action_out = out_tokens[:, meta["prefix_len"] :, :]
        pred_vel = (
            self.action_head(action_out.to(dtype=self.action_head.weight.dtype)).to(dtype=dtype)
            * action_channel_mask_f
        )

        # 5. Masked Flow-Matching MSE loss
        active_channels = float(max(len(self.config.used_action_channel_ids), 1))
        sq_err = (pred_vel.float() - target_vel.float()).pow(2) * action_channel_mask_f.float()
        step_loss = sq_err.sum(dim=-1) / active_channels
        if action_is_pad is not None:
            valid_act = (~action_is_pad.to(device=device, dtype=torch.bool)).float()
            loss_per_sample = (step_loss * valid_act).sum(dim=1) / valid_act.sum(dim=1).clamp_min(1.0)
        else:
            loss_per_sample = step_loss.mean(dim=1)

        loss_unweighted = loss_per_sample.mean()
        if use_flow_training_weight:
            w_act = self.flow.training_weight(t_act).to(device=device, dtype=torch.float32)
            loss_action = (loss_per_sample * w_act).mean()
        else:
            loss_action = loss_unweighted

        out_dict: Dict[str, torch.Tensor] = {
            "loss": loss_action,
            "loss_action": loss_action.detach(),
            "loss_action_unweighted": loss_unweighted.detach(),
            "z_now_std": z_now.detach().float().std(),
        }
        if self.abstract_grid_sampler.last_cond_delta_rms is not None:
            out_dict["grid_cond_rms"] = self.abstract_grid_sampler.last_cond_delta_rms
        return out_dict

    def forward(self, *args, **kwargs):
        return self.forward_train(*args, **kwargs)

    @torch.no_grad()
    def infer_action(
        self,
        input_pixels: Sequence[torch.Tensor],
        anchor_vjepa_spatial: torch.Tensor,
        *,
        task_texts: Sequence[str],
        proprio: Optional[torch.Tensor] = None,
        num_inference_steps: int = 10,
        generator: Optional[torch.Generator] = None,
        initial_noise: Optional[torch.Tensor] = None,
        use_prefix_cache: bool = True,
    ) -> torch.Tensor:
        """Predict a normalized action chunk ``[B, horizon, action_dim]`` via Flow Matching."""
        device = input_pixels[0].device
        dtype = self._runtime_compute_dtype(device, self.action_in.weight.dtype)
        batch_size = int(input_pixels[0].shape[0])
        horizon = self.future_blocks * self.action_per_frame

        # 1. Single pass through Qwen3.5 + visual encoders
        qwen_out = self.qwen.forward_semantic(input_pixels=input_pixels, task_texts=task_texts)
        prefix_tokens, _, meta = self._build_visual_prefix(
            input_pixels=input_pixels,
            anchor_vjepa_spatial=anchor_vjepa_spatial,
            intent_context=qwen_out.intent_context,
            intent_context_mask=qwen_out.intent_context_mask,
            dtype=dtype,
        )
        prefix_len = meta["prefix_len"]
        proprio_ctx_token = self._build_proprio_context_token(proprio, device=device, dtype=dtype)
        full_cross_mask, prefix_cross_mask, action_cross_mask = self._build_cross_context_masks(
            qwen_out.semantic_context_mask,
            prefix_len=prefix_len,
            action_len=horizon,
            has_proprio_context=(proprio_ctx_token is not None),
        )

        prefix_freqs, action_freqs = self._build_self_attn_freqs(
            z_len=meta["z_len"], v_len=meta["v_len"], action_len=horizon, device=device
        )
        prefix_tmod = self._build_prefix_time_mod(batch_size, prefix_len, device, dtype)

        action_channel_mask_f = self._expand_action_channel_mask(batch_size, horizon, device).to(dtype=dtype)
        if initial_noise is not None:
            action_state = initial_noise.to(device=device, dtype=dtype) * action_channel_mask_f
        else:
            action_state = (
                torch.randn((batch_size, horizon, self.action_dim), device=device, dtype=dtype, generator=generator)
                * action_channel_mask_f
            )

        timesteps, deltas = self.flow.build_inference_schedule(num_inference_steps, device=device, dtype=dtype)

        if use_prefix_cache:
            prefix_internal_mask = build_action_expert_internal_mask(
                batch_size=batch_size,
                physics_len=meta["z_len"],
                spatial_len=meta["v_len"],
                action_len=0,
                device=device,
            )
            cache = self.action_expert.prefill_cache(
                prefix_tokens=prefix_tokens,
                prefix_time_mod=prefix_tmod,
                prefix_internal_mask=prefix_internal_mask,
                prefix_self_freqs=prefix_freqs,
                qwen_hidden_states=qwen_out.semantic_hidden_states,
                cross_extra_context=proprio_ctx_token,
                prefix_cross_context_mask=prefix_cross_mask,
                action_cross_context_mask=action_cross_mask,
            )
            internal_mask = None
            full_freqs = None
        else:
            cache = None
            internal_mask = build_action_expert_internal_mask(
                batch_size=batch_size,
                physics_len=meta["z_len"],
                spatial_len=meta["v_len"],
                action_len=horizon,
                device=device,
            )
            full_freqs = torch.cat((prefix_freqs, action_freqs), dim=0)

        for step_idx in range(int(num_inference_steps)):
            t_cur = timesteps[step_idx].expand(batch_size)
            delta = deltas[step_idx].expand(batch_size)
            act_tok = self._build_action_tokens(action_state, dtype=dtype)
            act_tmod = self._build_action_time_mod(t_cur, horizon, dtype)

            if cache is not None:
                act_out = self.action_expert.denoise_action_tokens(
                    action_tokens=act_tok,
                    action_time_mod=act_tmod,
                    cache=cache,
                    action_self_freqs=action_freqs,
                )
            else:
                out_tokens = self.action_expert(
                    torch.cat((prefix_tokens, act_tok), dim=1),
                    torch.cat((prefix_tmod, act_tmod), dim=1),
                    internal_mask=internal_mask,
                    self_freqs=full_freqs,
                    qwen_hidden_states=qwen_out.semantic_hidden_states,
                    cross_extra_context=proprio_ctx_token,
                    cross_context_mask=full_cross_mask,
                )
                act_out = out_tokens[:, prefix_len:, :]

            pred_vel = (
                self.action_head(act_out.to(dtype=self.action_head.weight.dtype)).to(dtype=dtype)
                * action_channel_mask_f
            )
            action_state = self.flow.step(action_state, pred_vel, delta) * action_channel_mask_f

        return action_state * action_channel_mask_f


def build_sg_vla_model(
    cfg_like: Any,
    *,
    device=None,
    dtype=None,
    load_pretrained_backbones: bool = True,
    qwen_custom_config=None,
    qwen_tokenizer=None,
    dino_override: Optional[nn.Module] = None,
) -> tuple[SGVLAPolicy, SGVLAConfig]:
    config = build_sg_vla_config(cfg_like)
    model = SGVLAPolicy(
        config,
        load_pretrained_backbones=load_pretrained_backbones,
        qwen_custom_config=qwen_custom_config,
        qwen_tokenizer=qwen_tokenizer,
        dino_override=dino_override,
    )
    if dtype is not None:
        model = model.to(dtype=dtype)
    if device is not None:
        model = model.to(device=device)
    model.apply_precision_policy()
    return model, config


def load_sg_vla_checkpoint(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    qwen_dir_override: Optional[str | Path] = None,
    dino_dir_override: Optional[str | Path] = None,
) -> tuple[SGVLAPolicy, SGVLAConfig, dict[str, Any]]:
    """Load an exported SG-VLA (or compatible Qwen3.5-Copper) ``policy.pt`` checkpoint.

    Automatically filters out unused legacy ``compactor.resampler.*`` tensors if loading
    an earlier training checkpoint while enforcing strict loading on all active parameters.
    """
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    merged_cfg: dict[str, Any] = {}
    if isinstance(payload.get("model_config"), dict):
        merged_cfg.update(payload["model_config"])
    if isinstance(payload.get("config_overrides"), dict):
        merged_cfg.update(payload["config_overrides"])
    if qwen_dir_override is not None:
        merged_cfg["qwen_model_name_or_path"] = str(qwen_dir_override)
    else:
        saved_qwen = merged_cfg.get("qwen_model_name_or_path")
        if saved_qwen and not Path(str(saved_qwen)).expanduser().is_dir() and qwen35_cache_dir().is_dir():
            merged_cfg["qwen_model_name_or_path"] = str(qwen35_cache_dir())
    if dino_dir_override is not None:
        merged_cfg["current_spatial_dino_model_name_or_path"] = str(dino_dir_override)

    model, model_cfg = build_sg_vla_model(
        merged_cfg,
        device=device,
        dtype=dtype,
        load_pretrained_backbones=False,
    )

    raw_sd = payload.get("state_dict", payload)
    # Strip strictly bypassed legacy Perceiver resampler tensors if present in older checkpoints
    filtered_sd = {k: v for k, v in raw_sd.items() if not k.startswith("compactor.resampler.")}
    missing, unexpected = model.load_state_dict(filtered_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SG-VLA checkpoint key mismatch for {ckpt_path}: "
            f"missing={len(missing)} ({missing[:5]}), unexpected={len(unexpected)} ({unexpected[:5]})"
        )
    model = model.to(device=device)
    model.apply_precision_policy()
    model.eval()
    return model, model_cfg, merged_cfg


__all__ = [
    "SGVLAPolicy",
    "build_sg_vla_model",
    "load_sg_vla_checkpoint",
]
