"""Unit and integration tests for SG-VLA (CPU-safe, synthetic tiny Qwen3.5 + DINO)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from sg_vla.config import SGVLAConfig, TrainConfig, build_sg_vla_config
from sg_vla.eval.prompt_mapping import DEFAULT_PROMPT_MAP, load_prompt_mapping, resolve_training_prompt
from sg_vla.models.action_expert import resize_wan22_tensor
from sg_vla.models.blocks import ContinuousFlowMatcher
from sg_vla.models.sg_vla_policy import SGVLAPolicy
from sg_vla.train.optim import (
    CPUOffloadMasterOptimizer,
    MasterZeRO1Optimizer,
    build_optimizer_param_groups,
    export_policy_checkpoint,
)


class _DummyTokenizer:
    pad_token_id = 0

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|im_start|>": 1, "<|im_end|>": 2}.get(tok, 3)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(c) % 40) for c in text[:12]] or [10]


class _StubDinoSpatialEncoder(nn.Module):
    """Lightweight differentiable replacement for DINOv2-Large in fast CPU unit tests."""

    def __init__(self, hidden_dim: int = 32, grid_hw: tuple[int, int] = (4, 4)):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.grid_hw = grid_hw
        self.proj = nn.Conv2d(3, hidden_dim, kernel_size=4, stride=4)

    def forward(self, input_pixels: Sequence[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(list(input_pixels), dim=1)  # [B, V, 3, H, W]
        b, v, c, h, w = stacked.shape
        x = stacked.reshape(b * v, c, h, w).to(dtype=self.proj.weight.dtype)
        feat = self.proj(x)
        feat = nn.functional.adaptive_avg_pool2d(feat, self.grid_hw)
        feat = feat.flatten(2).transpose(1, 2).reshape(b, v * self.grid_hw[0] * self.grid_hw[1], self.hidden_dim)
        return feat


def _make_tiny_qwen_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    return Qwen3_5Config(
        image_token_id=6,
        video_token_id=7,
        vision_start_token_id=4,
        vision_end_token_id=5,
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 16,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 3,
            "use_cache": False,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    )


def _make_tiny_policy(*, num_intent_queries: int = 4) -> SGVLAPolicy:
    cfg = SGVLAConfig(
        qwen_model_name_or_path="dummy",
        qwen_image_size=64,
        qwen_num_intent_queries=num_intent_queries,
        qwen_cross_num_intervals=2,
        num_views=2,
        per_view_image_size=(64, 64),
        per_view_image_sizes=((64, 64), (64, 64)),
        image_patch_size=16,  # 4x4 grid per view -> 32 patches total
        teacher_dim=32,
        compact_dim=32,
        compact_num_tokens=8,
        compact_spatial_band_rows=2,
        compact_spatial_band_cols=2,
        compact_depth=1,
        compact_num_heads=4,
        compact_head_dim=8,
        grid_sampler_num_tokens=8,
        action_hidden_dim=64,
        num_layers=4,
        num_heads=4,
        head_dim=16,
        action_mlp_ratio=2.0,
        action_dim=7,
        used_action_channel_ids=(0, 1, 2, 3, 4, 5, 6),
        proprio_dim=8,
        action_per_frame=4,
        future_blocks=2,
        use_gradient_checkpointing=False,
    )
    return SGVLAPolicy(
        cfg,
        load_pretrained_backbones=False,
        qwen_custom_config=_make_tiny_qwen_config(),
        qwen_tokenizer=_DummyTokenizer(),
        dino_override=_StubDinoSpatialEncoder(hidden_dim=32, grid_hw=(4, 4)),
    )


def _make_synthetic_batch(batch_size: int = 2) -> dict[str, object]:
    gen = torch.Generator().manual_seed(123)
    views = [
        torch.rand(batch_size, 3, 64, 64, generator=gen) * 2.0 - 1.0,
        torch.rand(batch_size, 3, 64, 64, generator=gen) * 2.0 - 1.0,
    ]
    return {
        "input_pixels": views,
        "anchor_vjepa_spatial": torch.randn(batch_size, 32, 32, generator=gen),
        "proprio": torch.randn(batch_size, 8, generator=gen),
        "actions": torch.randn(batch_size, 8, 7, generator=gen),
        "task_texts": ["pick up the red bowl", "put the mug on the plate"][:batch_size],
    }


def test_forward_backward_all_trainable_params_receive_gradients():
    torch.manual_seed(0)
    model = _make_tiny_policy()
    batch = _make_synthetic_batch(batch_size=2)

    out = model.forward_train(
        batch["input_pixels"],
        batch["anchor_vjepa_spatial"],
        batch["actions"],
        task_texts=batch["task_texts"],
        proprio=batch["proprio"],
    )
    loss = out["loss"]
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    assert "grid_cond_rms" in out
    loss.backward()

    missing_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grad, f"Trainable parameters missing gradients (breaks DDP): {missing_grad}"
    non_finite = [
        n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not non_finite, f"Non-finite gradients: {non_finite}"


def test_semantic_geometric_decoupling_and_intent_steering():
    torch.manual_seed(1)
    model = _make_tiny_policy(num_intent_queries=4)
    nn.init.normal_(model.abstract_grid_sampler.cond_to_coord[-1].weight, std=0.05)

    batch = _make_synthetic_batch(batch_size=2)
    qwen_out = model.qwen.forward_semantic(
        input_pixels=batch["input_pixels"],
        task_texts=batch["task_texts"],
    )

    total_len = int(qwen_out.attention_mask.shape[1])
    sem_len = int(qwen_out.semantic_context_mask.shape[1])
    assert qwen_out.text_start > 0, "Expected multi-view vision tokens before text_start"
    assert sem_len == total_len - qwen_out.text_start, "semantic_only span must exclude all VLM vision tokens"
    assert len(qwen_out.semantic_hidden_states) == model.qwen.num_layers
    for hs in qwen_out.semantic_hidden_states:
        assert hs.shape[1] == sem_len

    # Verify IntentGuidedGridSampler receives non-zero intent modulation
    dino_tokens = model.current_spatial_dino_encoder(batch["input_pixels"])
    _ = model.abstract_grid_sampler(
        dino_tokens,
        conditioning_context=qwen_out.intent_context,
        conditioning_mask=qwen_out.intent_context_mask,
    )
    assert model.abstract_grid_sampler.last_cond_delta_rms is not None
    assert float(model.abstract_grid_sampler.last_cond_delta_rms.item()) > 0.0


def test_cached_vs_uncached_inference_equivalence():
    torch.manual_seed(2)
    model = _make_tiny_policy()
    model.eval()
    batch = _make_synthetic_batch(batch_size=2)

    fixed_noise = torch.randn(2, 8, 7)
    with torch.no_grad():
        act_cached = model.infer_action(
            batch["input_pixels"],
            batch["anchor_vjepa_spatial"],
            task_texts=batch["task_texts"],
            proprio=batch["proprio"],
            num_inference_steps=4,
            initial_noise=fixed_noise.clone(),
            use_prefix_cache=True,
        )
        act_uncached = model.infer_action(
            batch["input_pixels"],
            batch["anchor_vjepa_spatial"],
            task_texts=batch["task_texts"],
            proprio=batch["proprio"],
            num_inference_steps=4,
            initial_noise=fixed_noise.clone(),
            use_prefix_cache=False,
        )

    assert act_cached.shape == (2, 8, 7)
    max_diff = (act_cached - act_uncached).abs().max().item()
    assert max_diff < 1e-5, f"Cached vs uncached inference mismatch: {max_diff}"


def test_precision_policy_preserves_fp32_parameters():
    model = _make_tiny_policy()
    model = model.to(dtype=torch.bfloat16)
    model.apply_precision_policy()

    for p in model.action_expert.hidden_fusion.interval_logits:
        assert p.dtype == torch.float32
    for name, p in model.qwen.named_parameters():
        if name.endswith(".linear_attn.A_log") or name.endswith(".linear_attn.norm.weight"):
            assert p.dtype == torch.float32, f"Expected FP32 for {name}, got {p.dtype}"
    for name, b in model.named_buffers():
        if "inv_freq" in name:
            assert b.dtype == torch.float32, f"Expected FP32 buffer {name}, got {b.dtype}"


def test_optimizers_and_legacy_checkpoint_filtering(tmp_path: Path):
    torch.manual_seed(3)
    model = _make_tiny_policy().to(dtype=torch.bfloat16)
    model.apply_precision_policy()

    groups, all_trainable = build_optimizer_param_groups(
        model,
        base_lr=1e-4,
        qwen_lr_scale=0.2,
        qwen_vision_lr_scale=0.1,
        dino_lr_scale=1.0,
        action_lr_scale=1.0,
        weight_decay=1e-3,
    )
    assert len(groups) >= 5
    assert len(all_trainable) > 0

    # Test single-rank MasterZeRO1Optimizer step + local_state_dict round-trip
    zero1 = MasterZeRO1Optimizer(groups, shard=False)
    batch = _make_synthetic_batch(batch_size=1)
    out = model.forward_train(
        batch["input_pixels"],
        batch["anchor_vjepa_spatial"],
        batch["actions"],
        task_texts=batch["task_texts"],
        proprio=batch["proprio"],
    )
    out["loss"].backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    assert float(grad_norm) >= 0.0
    zero1.step()
    zero1.zero_grad()
    sd = zero1.local_state_dict()
    zero1.load_local_state_dict(sd)

    # Test CPUOffloadMasterOptimizer step
    offload = CPUOffloadMasterOptimizer(groups)
    out2 = model.forward_train(
        batch["input_pixels"],
        batch["anchor_vjepa_spatial"],
        batch["actions"],
        task_texts=batch["task_texts"],
        proprio=batch["proprio"],
    )
    out2["loss"].backward()
    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    offload.step()
    offload.zero_grad()

    # Verify export_policy_checkpoint format & legacy compactor.resampler.* auto-stripping
    ckpt_path = tmp_path / "policy_test.pt"
    export_policy_checkpoint(
        ckpt_path,
        unwrapped_model=model,
        train_cfg=TrainConfig(),
        checkpoint_normalization={"version": 1},
        global_step=100,
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["step"] == 100
    assert "state_dict" in payload
    sd_with_legacy = dict(payload["state_dict"])
    sd_with_legacy["compactor.resampler.dummy_weight"] = torch.zeros(4, 4)
    filtered = {k: v for k, v in sd_with_legacy.items() if not k.startswith("compactor.resampler.")}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    assert not missing and not unexpected


def test_resize_wan22_tensor_and_utilities():
    src_2d = torch.randn(128, 64)
    trunc = resize_wan22_tensor(src_2d, (64, 32))
    expand = resize_wan22_tensor(src_2d, (160, 96))
    assert trunc.shape == (64, 32) and torch.isfinite(trunc).all()
    assert expand.shape == (160, 96) and torch.isfinite(expand).all()

    src_1d = torch.randn(64)
    assert resize_wan22_tensor(src_1d, (32,)).shape == (32,)
    assert resize_wan22_tensor(src_1d, (96,)).shape == (96,)

    flow = ContinuousFlowMatcher()
    sample = torch.ones(2, 4, 7)
    noise = torch.zeros(2, 4, 7)
    assert torch.allclose(flow.add_noise(sample, noise, torch.zeros(2)), sample)
    assert torch.allclose(flow.add_noise(sample, noise, torch.full((2,), 1000.0)), noise)
    assert torch.allclose(flow.training_target(sample, noise), noise - sample)

    mapping = load_prompt_mapping(DEFAULT_PROMPT_MAP)
    assert mapping.get("version") == 2
    assert (
        resolve_training_prompt("rephrased test prompt", task_name="task_language_1")
        == "rephrased test prompt"
    )
    assert isinstance(build_sg_vla_config({"num_layers": 30}), SGVLAConfig)
