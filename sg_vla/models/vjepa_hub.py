"""Frozen V-JEPA 2.1 world encoder loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

from .backbone_presets import WORLD_ENCODER_PRESETS, world_cache_dir, world_cache_ready

_DEFAULT_VJEPA_REPO = "facebookresearch/vjepa2"
_DEFAULT_VJEPA_CACHE_DIRNAME = "facebookresearch_vjepa2_main"


def resolve_local_vjepa_repo() -> Optional[Path]:
    candidates: list[Path] = []
    env_override = os.environ.get("VJEPA2_HUB_DIR")
    if env_override:
        candidates.append(Path(env_override).expanduser())
    try:
        candidates.append(Path(torch.hub.get_dir()).expanduser() / _DEFAULT_VJEPA_CACHE_DIRNAME)
    except Exception:
        pass
    candidates.append(Path.home() / ".cache" / "torch" / "hub" / _DEFAULT_VJEPA_CACHE_DIRNAME)

    for path in candidates:
        if path.is_dir() and (path / "hubconf.py").is_file():
            return path
    return None


def load_vjepa_model(model_name: str = "vjepa2_1_vit_large_384"):
    """Load V-JEPA 2.1 encoder and predictor from local cache or torch.hub."""
    if model_name in WORLD_ENCODER_PRESETS:
        if not world_cache_ready(model_name):
            raise FileNotFoundError(
                f"V-JEPA cache missing at {world_cache_dir(model_name)}. "
                "Run `python scripts/download_weights.py world --yes` first."
            )
        preset = WORLD_ENCODER_PRESETS[model_name]
        cache = world_cache_dir(model_name)
        encoder, predictor = torch.hub.load(
            str(cache / "source"), preset.hub_entry, source="local", pretrained=False
        )
        payload = torch.load(cache / preset.checkpoint_name, map_location="cpu", mmap=True, weights_only=False)
        if not isinstance(payload, dict) or preset.checkpoint_key not in payload or "predictor" not in payload:
            raise ValueError(f"Invalid V-JEPA checkpoint in {cache / preset.checkpoint_name}")

        def _clean_keys(state):
            return {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}

        encoder.load_state_dict(_clean_keys(payload[preset.checkpoint_key]), strict=True)
        predictor.load_state_dict(_clean_keys(payload["predictor"]), strict=True)
        return encoder, predictor

    local_repo = resolve_local_vjepa_repo()
    if local_repo is not None:
        return torch.hub.load(str(local_repo), model_name, source="local")
    return torch.hub.load(_DEFAULT_VJEPA_REPO, model_name)


__all__ = ["load_vjepa_model", "resolve_local_vjepa_repo"]
