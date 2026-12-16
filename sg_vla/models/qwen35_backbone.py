"""Qwen3.5-2B multimodal semantic backbone with K learnable Semantic Intent Queries.

Design highlights:
- Loads ``Qwen3_5Model`` directly (no ``lm_head`` / ``mtp`` head), ensuring every
  active parameter receives gradients under DDP (``find_unused_parameters=False``)
  and saving ~6-8 GiB of optimizer state memory.
- Appends ``K`` (default 8) learnable post-instruction **Semantic Intent Queries**
  that causally attend to both multi-view RGB patch tokens and the natural-language
  instruction inside Qwen3.5's 24 hybrid GatedDeltaNet + Full-Attention layers.
- Exposes strictly post-vision semantic states (``[:, text_start:, :]``) to downstream
  modules:
  1. ``semantic_hidden_states``: all 24 layer outputs sliced to post-vision semantic
     tokens ``[Text, Intent]`` for Action Expert Cross-Attention (zero VLM visual-patch
     leakage into the action stream).
  2. ``intent_context`` / ``intent_context_mask``: top-layer (post-RMSNorm) ``[Text, Intent]``
     representations that jointly steer the DINOv2 GridSampler and V-JEPA Compactor.
- Includes an exact-equivalence ``Conv3d -> F.linear`` patch-embed fast path fixing the
  cuDNN 9 fallback on NVIDIA Blackwell GPUs (RTX 5090 sm_120: 37.6s -> 0.38ms).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .precision import preserve_fp32_across_apply


@dataclass
class Qwen35SemanticOutput:
    attention_mask: torch.Tensor                       # [B, L_qwen] bool
    text_start: int                                    # start index of post-vision semantic span
    semantic_hidden_states: tuple[torch.Tensor, ...]   # 24 x [B, L_sem, 2048]
    semantic_context_mask: torch.Tensor                # [B, L_sem] bool
    intent_context: torch.Tensor                       # [B, L_sem, 2048] (top layer, post-norm)
    intent_context_mask: torch.Tensor                  # [B, L_sem] bool (text | intent tokens)


def _align_to_multiple(size: int, factor: int) -> int:
    return max(int(factor), int(round(size / float(factor))) * int(factor))


def _resolve_language_model(qwen_model: nn.Module) -> nn.Module:
    if hasattr(qwen_model, "language_model"):
        return qwen_model.language_model
    if hasattr(qwen_model, "model") and hasattr(qwen_model.model, "language_model"):
        return qwen_model.model.language_model
    raise AttributeError(f"Cannot locate `language_model` on {type(qwen_model).__name__}")


def _resolve_visual_model(qwen_model: nn.Module) -> nn.Module:
    if hasattr(qwen_model, "visual"):
        return qwen_model.visual
    if hasattr(qwen_model, "model") and hasattr(qwen_model.model, "visual"):
        return qwen_model.model.visual
    raise AttributeError(f"Cannot locate `visual` on {type(qwen_model).__name__}")


def _patch_vision_patch_embed_linear(vis_module: nn.Module) -> None:
    """Replace exact-stride Conv3d patch projection with mathematically identical F.linear.

    On NVIDIA Blackwell (sm_120) + PyTorch 2.9/cuDNN 9, Qwen3_5VisionPatchEmbed's
    non-overlapping Conv3d(k=(2,16,16), s=(2,16,16)) triggers a slow cuDNN fallback
    (~37.6s/fwd), whereas reshaping the exact same weight into F.linear runs in <0.4ms
    with identical state_dict keys and exact forward/backward equivalence.
    """
    patch_embed = getattr(vis_module, "patch_embed", None)
    proj = getattr(patch_embed, "proj", None)
    if patch_embed is None or not isinstance(proj, nn.Conv3d):
        return
    if getattr(patch_embed, "_sgvla_linear_patch_embed", False):
        return
    if (
        tuple(int(v) for v in proj.padding) != (0, 0, 0)
        or tuple(int(v) for v in proj.dilation) != (1, 1, 1)
        or int(proj.groups) != 1
        or tuple(int(v) for v in proj.stride) != tuple(int(v) for v in proj.kernel_size)
    ):
        return

    def _fast_patch_embed_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        weight = proj.weight
        in_features = int(weight.shape[1] * weight.shape[2] * weight.shape[3] * weight.shape[4])
        flat_x = hidden_states.reshape(-1, in_features).to(dtype=weight.dtype)
        flat_w = weight.reshape(int(weight.shape[0]), in_features)
        bias = proj.bias
        if bias is not None and bias.dtype != weight.dtype:
            bias = bias.to(dtype=weight.dtype)
        return F.linear(flat_x, flat_w, bias)

    patch_embed.forward = _fast_patch_embed_forward
    patch_embed._sgvla_linear_patch_embed = True


def _install_cpu_fla_guard() -> None:
    """Ensure transformers>=5.2 + fla-core falls back cleanly to PyTorch on CPU tensors."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen35_mod

    if getattr(_qwen35_mod, "_sgvla_cpu_fla_guard_installed", False):
        return
    for fn_name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        orig = getattr(_qwen35_mod, fn_name, None)
        ref = getattr(orig, "__wrapped__", None)
        if orig is not None and ref is not None:
            def _make_guarded(fast_fn, cpu_fn):
                def _guarded(*args, **kwargs):
                    first = args[0] if args else kwargs.get("query")
                    if torch.is_tensor(first) and not first.is_cuda:
                        return cpu_fn(*args, **kwargs)
                    return fast_fn(*args, **kwargs)

                _guarded.__wrapped__ = cpu_fn
                return _guarded

            setattr(_qwen35_mod, fn_name, _make_guarded(orig, ref))
    _qwen35_mod._sgvla_cpu_fla_guard_installed = True


class Qwen35SemanticBackbone(nn.Module):
    """Qwen3.5-2B multimodal semantic encoder with K learnable Semantic Intent Queries."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        load_pretrained: bool = True,
        freeze_backbone: bool = False,
        freeze_vision: bool = False,
        freeze_embed_tokens: bool = True,
        image_size: Optional[int] = 256,
        num_intent_queries: int = 8,
        custom_config=None,
        tokenizer=None,
    ):
        super().__init__()
        raw_path = Path(model_name_or_path).expanduser()
        if not raw_path.is_dir() and not raw_path.is_absolute():
            repo_rel = Path(__file__).resolve().parents[2] / raw_path
            if repo_rel.is_dir():
                raw_path = repo_rel
        self.model_name_or_path = str(raw_path)
        self.image_size = int(image_size) if (image_size is not None and int(image_size) > 0) else None
        self.num_intent_queries = int(num_intent_queries)
        if self.num_intent_queries < 0:
            raise ValueError(f"num_intent_queries must be >= 0, got {num_intent_queries}")

        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        _install_cpu_fla_guard()

        if custom_config is not None:
            qwen_config = custom_config
            self.model = Qwen3_5Model(qwen_config)
        elif load_pretrained:
            try:
                self.model = Qwen3_5Model.from_pretrained(
                    self.model_name_or_path, dtype=torch.float32, local_files_only=True
                )
            except TypeError:
                self.model = Qwen3_5Model.from_pretrained(
                    self.model_name_or_path, torch_dtype=torch.float32, local_files_only=True
                )
            qwen_config = self.model.config
        else:
            qwen_config = AutoConfig.from_pretrained(self.model_name_or_path, local_files_only=True)
            self.model = Qwen3_5Model(qwen_config)

        _patch_vision_patch_embed_linear(_resolve_visual_model(self.model))

        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        if hasattr(self.model.config, "text_config") and hasattr(self.model.config.text_config, "use_cache"):
            self.model.config.text_config.use_cache = False

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, local_files_only=True)

        text_cfg = getattr(qwen_config, "text_config", qwen_config)
        vision_cfg = getattr(qwen_config, "vision_config", None)

        self.hidden_size = int(text_cfg.hidden_size)
        self.num_layers = int(text_cfg.num_hidden_layers)
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types is not None:
            self.full_attn_layer_indices = tuple(
                idx for idx, lt in enumerate(layer_types) if str(lt) == "full_attention"
            )
        else:
            interval = int(getattr(text_cfg, "full_attention_interval", 4))
            self.full_attn_layer_indices = tuple(
                idx for idx in range(self.num_layers) if (idx + 1) % interval == 0
            )

        self.patch_size = int(getattr(vision_cfg, "patch_size", 16))
        self.spatial_merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2))
        self.temporal_patch_size = int(getattr(vision_cfg, "temporal_patch_size", 2))
        self.vision_stride = self.patch_size * self.spatial_merge_size

        self.image_token_id = int(getattr(qwen_config, "image_token_id", 248056))
        self.vision_start_token_id = int(getattr(qwen_config, "vision_start_token_id", 248053))
        self.vision_end_token_id = int(getattr(qwen_config, "vision_end_token_id", 248054))
        self.pad_token_id = int(
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else getattr(text_cfg, "eos_token_id", 248044)
        )
        self.im_start_token_id = int(self.tokenizer.convert_tokens_to_ids("<|im_start|>"))
        self.im_end_token_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))

        self._user_prefix_ids: list[int] = [self.im_start_token_id] + self.tokenizer.encode(
            "user\n", add_special_tokens=False
        )
        self._user_suffix_ids: list[int] = [self.im_end_token_id] + self.tokenizer.encode(
            "\n", add_special_tokens=False
        )

        if self.num_intent_queries > 0:
            self.intent_query_embed: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(1, self.num_intent_queries, self.hidden_size) * 0.02
            )
        else:
            self.intent_query_embed = None

        self.apply_freeze_policy(
            freeze_backbone=freeze_backbone,
            freeze_vision=freeze_vision,
            freeze_embed_tokens=freeze_embed_tokens,
        )

    def apply_freeze_policy(
        self,
        *,
        freeze_backbone: bool = False,
        freeze_vision: bool = False,
        freeze_embed_tokens: bool = True,
    ) -> None:
        lm = _resolve_language_model(self.model)
        vis = _resolve_visual_model(self.model)
        for p in lm.parameters():
            p.requires_grad_(not bool(freeze_backbone))
        for p in vis.parameters():
            p.requires_grad_(not bool(freeze_vision))
        if freeze_embed_tokens and hasattr(lm, "embed_tokens"):
            for p in lm.embed_tokens.parameters():
                p.requires_grad_(False)

    def _apply(self, fn, recurse: bool = True):
        return preserve_fp32_across_apply(self, super()._apply, fn, recurse=recurse)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        if bool(enabled):
            if hasattr(self.model, "activation_checkpointing_enable"):
                self.model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        else:
            if hasattr(self.model, "activation_checkpointing_disable"):
                self.model.activation_checkpointing_disable()
            else:
                self.model.gradient_checkpointing_disable()

    def _patchify_views(
        self,
        input_pixels: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Vectorized GPU patchification matching ``Qwen2VLImageProcessorFast``."""
        batch_size = int(input_pixels[0].shape[0])
        device = input_pixels[0].device
        p = self.patch_size
        m = self.spatial_merge_size
        tp = self.temporal_patch_size
        stride = self.vision_stride

        per_view_patches: list[torch.Tensor] = []
        per_view_grids: list[tuple[int, int, int]] = []
        per_view_merged_tokens: list[int] = []

        for view in input_pixels:
            x = view
            _, c, h, w = x.shape
            if c != 3:
                raise ValueError(f"Expected 3-channel RGB view, got shape {tuple(x.shape)}")
            target_h = _align_to_multiple(self.image_size if self.image_size is not None else h, stride)
            target_w = _align_to_multiple(self.image_size if self.image_size is not None else w, stride)
            if (h, w) != (target_h, target_w):
                x = (
                    F.interpolate(
                        x.float(),
                        size=(target_h, target_w),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )
                    .clamp_(-1.0, 1.0)
                    .to(dtype=view.dtype)
                )
            grid_h = target_h // p
            grid_w = target_w // p
            merged_tokens = (grid_h // m) * (grid_w // m)

            x_t = x.unsqueeze(1).expand(batch_size, tp, c, target_h, target_w)
            patches = (
                x_t.reshape(batch_size, 1, tp, c, grid_h // m, m, p, grid_w // m, m, p)
                .permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
                .contiguous()
                .reshape(batch_size, grid_h * grid_w, c * tp * p * p)
            )
            per_view_patches.append(patches)
            per_view_grids.append((1, grid_h, grid_w))
            per_view_merged_tokens.append(merged_tokens)

        sample_chunks: list[torch.Tensor] = []
        grid_rows: list[tuple[int, int, int]] = []
        for b in range(batch_size):
            for v_idx in range(len(input_pixels)):
                sample_chunks.append(per_view_patches[v_idx][b])
                grid_rows.append(per_view_grids[v_idx])

        pixel_values = torch.cat(sample_chunks, dim=0)
        image_grid_thw = torch.tensor(grid_rows, dtype=torch.long, device=device)
        return pixel_values, image_grid_thw, per_view_merged_tokens

    def prepare_multimodal_inputs(
        self,
        input_pixels: Sequence[torch.Tensor],
        task_texts: Sequence[str],
    ) -> dict[str, torch.Tensor | int | None]:
        batch_size = int(input_pixels[0].shape[0])
        if len(task_texts) != batch_size:
            raise ValueError(f"task_texts length ({len(task_texts)}) must match batch_size ({batch_size})")
        device = input_pixels[0].device

        pixel_values, image_grid_thw, per_view_merged_tokens = self._patchify_views(input_pixels)

        vision_prefix_ids: list[int] = list(self._user_prefix_ids)
        for n_tok in per_view_merged_tokens:
            vision_prefix_ids.append(self.vision_start_token_id)
            vision_prefix_ids.extend([self.image_token_id] * int(n_tok))
            vision_prefix_ids.append(self.vision_end_token_id)
        text_start = len(vision_prefix_ids)

        seqs: list[list[int]] = []
        text_spans: list[tuple[int, int]] = []
        intent_spans: list[tuple[int, int]] = []
        for text in task_texts:
            instr_ids = self.tokenizer.encode(str(text or ""), add_special_tokens=False)
            seq = vision_prefix_ids + instr_ids + self._user_suffix_ids
            if self.num_intent_queries > 0:
                q0 = len(seq)
                seq = seq + [self.pad_token_id] * self.num_intent_queries
                intent_spans.append((q0, len(seq)))
            else:
                intent_spans.append((0, 0))
            seqs.append(seq)
            text_spans.append((text_start, text_start + max(len(instr_ids), 1)))

        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        text_span_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
        intent_span_mask = (
            torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
            if self.num_intent_queries > 0
            else None
        )

        for b, (seq, (t0, t1), (q0, q1)) in enumerate(zip(seqs, text_spans, intent_spans)):
            seq_len = len(seq)
            input_ids[b, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[b, :seq_len] = 1
            text_span_mask[b, t0:t1] = True
            if intent_span_mask is not None and q1 > q0:
                intent_span_mask[b, q0:q1] = True

        mm_token_type_ids = (input_ids == self.image_token_id).to(dtype=torch.int32)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "text_span_mask": text_span_mask,
            "intent_span_mask": intent_span_mask,
            "text_start": text_start,
        }

    def _compute_mrope_position_ids(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if hasattr(self.model, "get_rope_index"):
            position_ids, _ = self.model.get_rope_index(
                input_ids=input_ids,
                mm_token_type_ids=mm_token_type_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
            )
            return position_ids
        bsz, seq_len = input_ids.shape
        pos_1d = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        return pos_1d.unsqueeze(0).expand(3, -1, -1)

    def forward_semantic(
        self,
        input_pixels: Sequence[torch.Tensor],
        task_texts: Sequence[str],
    ) -> Qwen35SemanticOutput:
        """Run a single unidirectional Qwen3.5 pass and return strictly decoupled semantic outputs."""
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

        mm = self.prepare_multimodal_inputs(input_pixels, task_texts)
        input_ids = mm["input_ids"]
        attention_mask = mm["attention_mask"]
        mm_token_type_ids = mm["mm_token_type_ids"]
        pixel_values = mm["pixel_values"]
        image_grid_thw = mm["image_grid_thw"]
        text_span_mask = mm["text_span_mask"]
        intent_span_mask = mm["intent_span_mask"]
        text_start = int(mm["text_start"])

        vis = _resolve_visual_model(self.model)
        pixel_values = pixel_values.to(dtype=next(vis.parameters()).dtype)

        position_ids = self._compute_mrope_position_ids(
            input_ids=input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )

        lm = _resolve_language_model(self.model)
        batch_size = int(input_ids.shape[0])

        # 1. Embed text tokens and scatter multi-view visual patch embeddings
        inputs_embeds = self.model.get_input_embeddings()(input_ids)
        image_outputs = self.model.get_image_features(
            pixel_values, image_grid_thw, return_dict=True, output_hidden_states=False
        )
        image_embeds = torch.cat(image_outputs.pooler_output, dim=0).to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        )
        image_mask, _ = self.model.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        # 2. Scatter K learnable post-instruction Semantic Intent Query embeddings
        if self.num_intent_queries > 0 and self.intent_query_embed is not None and intent_span_mask is not None:
            int_emb = self.intent_query_embed.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            int_flat = int_emb.expand(batch_size, -1, -1).reshape(-1, self.hidden_size)
            inputs_embeds = inputs_embeds.masked_scatter(
                intent_span_mask.unsqueeze(-1).expand_as(inputs_embeds),
                int_flat,
            )

        # 3. Run Qwen3.5's 24 hybrid GatedDeltaNet + Full-Attention layers
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            mrope_pos = position_ids[1:]
        else:
            text_position_ids = None
            mrope_pos = position_ids

        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        position_embeddings = lm.rotary_emb(inputs_embeds, mrope_pos)

        full_set = frozenset(self.full_attn_layer_indices)
        layer_types = getattr(lm.config, "layer_types", None)

        h = inputs_embeds
        layer_outputs: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            ltype = (
                str(layer_types[layer_idx])
                if layer_types is not None
                else ("full_attention" if layer_idx in full_set else "linear_attention")
            )
            h = lm.layers[layer_idx](
                h,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[ltype],
                position_ids=text_position_ids,
                cache=None,
                use_cache=False,
            )
            layer_outputs.append(h)

        last_hidden_state = lm.norm(h)
        layer_outputs[-1] = last_hidden_state

        # 4. Semantic-Geometric Decoupling: discard all VLM visual-patch columns [0:text_start]
        attn_mask_bool = attention_mask.to(dtype=torch.bool)
        semantic_hidden_states = tuple(out[:, text_start:, :] for out in layer_outputs)
        semantic_context_mask = attn_mask_bool[:, text_start:]
        intent_context = last_hidden_state[:, text_start:, :]
        if intent_span_mask is not None:
            intent_context_mask = (text_span_mask | intent_span_mask)[:, text_start:]
        else:
            intent_context_mask = text_span_mask[:, text_start:]

        return Qwen35SemanticOutput(
            attention_mask=attn_mask_bool,
            text_start=text_start,
            semantic_hidden_states=semantic_hidden_states,
            semantic_context_mask=semantic_context_mask,
            intent_context=intent_context,
            intent_context_mask=intent_context_mask,
        )
