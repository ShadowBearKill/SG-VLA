#!/usr/bin/env python3
"""Download or verify pretrained foundation models required by SG-VLA."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sg_vla.models.backbone_presets import (
    CACHE_ROOT,
    QWEN35_MODEL_ID,
    VISION_ENCODER_PRESETS,
    WAN_SOURCE_MODEL_ID,
    WORLD_ENCODER_PRESETS,
    qwen35_cache_dir,
    qwen35_cache_ready,
    vision_cache_dir,
    vision_cache_ready,
    wan_source_dir,
    wan_source_ready,
    world_cache_dir,
    world_cache_ready,
)

GIB = 1024**3


def _confirm_and_check_space(root: Path, estimated_bytes: int, label: str, *, yes: bool, check: bool) -> bool:
    root.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(root.parent).free
    print(f"[{label}] Estimated size: {estimated_bytes / GIB:.2f} GiB | Free space: {free_bytes / GIB:.2f} GiB")
    if check:
        return False
    if estimated_bytes > free_bytes:
        raise SystemExit(f"Insufficient free disk space for {label} under {root.parent}")
    if not yes:
        if not sys.stdin.isatty():
            raise SystemExit(f"{label} is missing. Run interactively or pass --yes to download.")
        ans = input(f"Download {label} into {root}? [y/N] ").strip().lower()
        if ans not in {"y", "yes"}:
            raise SystemExit(f"Skipped downloading {label}.")
    return True


def ensure_qwen(*, yes: bool, check: bool) -> None:
    root = qwen35_cache_dir()
    ready = qwen35_cache_ready()
    print(f"qwen ({QWEN35_MODEL_ID}): {'cached' if ready else 'missing'} ({root})")
    if ready or not _confirm_and_check_space(root, 4_500_000_000, QWEN35_MODEL_ID, yes=yes, check=check):
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=QWEN35_MODEL_ID, local_dir=str(root))
    if not qwen35_cache_ready():
        raise RuntimeError(f"Qwen3.5 cache incomplete: {root}")
    print(f"Qwen3.5 ready: {root}")


def ensure_world(name: str = "vjepa2_1_vit_large_384", *, yes: bool, check: bool) -> None:
    preset = WORLD_ENCODER_PRESETS[name]
    root = world_cache_dir(name)
    ready = world_cache_ready(name)
    print(f"world ({name}): {'cached' if ready else 'missing'} ({root})")
    if ready or not _confirm_and_check_space(root, 5_500_000_000, name, yes=yes, check=check):
        return
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    if not (source / "hubconf.py").is_file():
        if source.exists():
            raise RuntimeError(f"Incomplete V-JEPA source directory at {source}; remove it and retry.")
        subprocess.run(["git", "clone", "--depth", "1", preset.source_repo, str(source)], check=True)
    ckpt = root / preset.checkpoint_name
    if not ckpt.is_file():
        partial = ckpt.with_suffix(ckpt.suffix + ".partial")
        print(f"Downloading {preset.checkpoint_url} -> {ckpt}")
        urllib.request.urlretrieve(preset.checkpoint_url, partial)
        partial.replace(ckpt)
    if not world_cache_ready(name):
        raise RuntimeError(f"World encoder cache incomplete: {root}")
    print(f"World encoder ready: {root}")


def ensure_vision(name: str = "dinov2_with_registers_large", *, yes: bool, check: bool) -> None:
    preset = VISION_ENCODER_PRESETS[name]
    root = vision_cache_dir(name)
    ready = vision_cache_ready(name)
    print(f"vision ({preset.model_id}): {'cached' if ready else 'missing'} ({root})")
    if ready or not _confirm_and_check_space(root, 1_500_000_000, preset.model_id, yes=yes, check=check):
        return
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=preset.model_id,
        local_dir=str(root),
        allow_patterns=["config.json", "model.safetensors", "model.safetensors.index.json", "model-*.safetensors"],
    )
    if not vision_cache_ready(name):
        raise RuntimeError(f"Vision encoder cache incomplete: {root}")
    print(f"Vision encoder ready: {root}")


def ensure_wan(*, yes: bool, check: bool) -> None:
    root = wan_source_dir()
    ready = wan_source_ready()
    print(f"wan ({WAN_SOURCE_MODEL_ID}): {'cached' if ready else 'missing'} ({root})")
    if ready or not _confirm_and_check_space(root, 20_500_000_000, WAN_SOURCE_MODEL_ID, yes=yes, check=check):
        return
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=WAN_SOURCE_MODEL_ID,
        local_dir=str(CACHE_ROOT / "WAN22"),
        allow_patterns=["transformer/config.json", "transformer/diffusion_pytorch_model*.safetensors*"],
    )
    if not wan_source_ready():
        raise RuntimeError(f"Wan2.2 transformer cache incomplete: {root}")
    print(f"Wan2.2 transformer ready: {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        choices=("qwen", "world", "vision", "wan", "eval", "all"),
        default="all",
        nargs="?",
        help="'eval' downloads Qwen + V-JEPA + DINOv2; 'all' also downloads Wan2.2-TI2V-5B for training init.",
    )
    parser.add_argument("--yes", action="store_true", help="Download without interactive confirmation")
    parser.add_argument("--check", action="store_true", help="Only report cache status")
    args = parser.parse_args()

    if args.target in ("qwen", "eval", "all"):
        ensure_qwen(yes=args.yes, check=args.check)
    if args.target in ("world", "eval", "all"):
        ensure_world(yes=args.yes, check=args.check)
    if args.target in ("vision", "eval", "all"):
        ensure_vision(yes=args.yes, check=args.check)
    if args.target in ("wan", "all"):
        ensure_wan(yes=args.yes, check=args.check)


if __name__ == "__main__":
    main()
