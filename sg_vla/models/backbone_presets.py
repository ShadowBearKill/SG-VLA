"""Pretrained backbone identities and local cache path helpers for SG-VLA."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = ROOT / "pretrained_weights"

QWEN35_MODEL_ID = "Qwen/Qwen3.5-2B"
WAN_SOURCE_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


@dataclass(frozen=True)
class WorldEncoderPreset:
    hub_entry: str
    output_dim: int
    checkpoint_name: str
    checkpoint_url: str
    checkpoint_key: str = "ema_encoder"
    source_repo: str = "https://github.com/facebookresearch/vjepa2.git"


@dataclass(frozen=True)
class VisionEncoderPreset:
    model_id: str
    output_dim: int


WORLD_ENCODER_PRESETS = {
    "vjepa2_1_vit_large_384": WorldEncoderPreset(
        hub_entry="vjepa2_1_vit_large_384",
        output_dim=1024,
        checkpoint_name="vjepa2_1_vitl_dist_vitG_384.pt",
        checkpoint_url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
    ),
}

VISION_ENCODER_PRESETS = {
    "dinov2_with_registers_large": VisionEncoderPreset(
        model_id="facebook/dinov2-with-registers-large",
        output_dim=1024,
    ),
}


def qwen35_cache_dir() -> Path:
    return CACHE_ROOT / "qwen3_5_2b"


def world_cache_dir(name: str = "vjepa2_1_vit_large_384") -> Path:
    if name not in WORLD_ENCODER_PRESETS:
        raise ValueError(f"Unknown world encoder {name!r}; choices: {tuple(WORLD_ENCODER_PRESETS)}")
    return CACHE_ROOT / "world_encoder" / name


def vision_cache_dir(name: str = "dinov2_with_registers_large") -> Path:
    if name not in VISION_ENCODER_PRESETS:
        raise ValueError(f"Unknown vision encoder {name!r}; choices: {tuple(VISION_ENCODER_PRESETS)}")
    return CACHE_ROOT / "vision_encoder" / name


def wan_source_dir() -> Path:
    return CACHE_ROOT / "WAN22" / "transformer"


def qwen35_cache_ready() -> bool:
    root = qwen35_cache_dir()
    if not (root / "config.json").is_file():
        return False
    return any(
        (root / fn).is_file()
        for fn in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
    )


def world_cache_ready(name: str = "vjepa2_1_vit_large_384") -> bool:
    preset = WORLD_ENCODER_PRESETS[name]
    root = world_cache_dir(name)
    return (root / "source" / "hubconf.py").is_file() and (root / preset.checkpoint_name).is_file()


def vision_cache_ready(name: str = "dinov2_with_registers_large") -> bool:
    root = vision_cache_dir(name)
    return (root / "config.json").is_file() and any(
        (root / fn).is_file()
        for fn in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
    )


def wan_source_ready() -> bool:
    root = wan_source_dir()
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if not index.is_file():
        return (root / "diffusion_pytorch_model.safetensors").is_file()
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    return all((root / shard).is_file() for shard in shards)


__all__ = [
    "CACHE_ROOT",
    "QWEN35_MODEL_ID",
    "VISION_ENCODER_PRESETS",
    "WAN_SOURCE_MODEL_ID",
    "WORLD_ENCODER_PRESETS",
    "qwen35_cache_dir",
    "qwen35_cache_ready",
    "vision_cache_dir",
    "vision_cache_ready",
    "wan_source_dir",
    "wan_source_ready",
    "world_cache_dir",
    "world_cache_ready",
]
