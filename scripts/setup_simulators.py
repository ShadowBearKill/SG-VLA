#!/usr/bin/env python3
"""Clone and patch official LIBERO and LIBERO-Plus simulator checkouts under third_party/."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"

SOURCES = {
    "libero": (
        "LIBERO",
        "https://github.com/Lifelong-Robot-Learning/LIBERO.git",
        "libero/libero/benchmark/__init__.py",
    ),
    "libero-plus": (
        "LIBERO-plus",
        "https://github.com/sylvestf/LIBERO-plus.git",
        "libero/libero/benchmark/__init__.py",
    ),
}


def source_dir(name: str) -> Path:
    return THIRD_PARTY / SOURCES[name][0]


def source_ready(name: str) -> bool:
    return (source_dir(name) / SOURCES[name][2]).is_file()


def patch_init_state_loader(name: str) -> None:
    """Allow loading official LIBERO NumPy initial-state pickles under PyTorch >= 2.6."""
    path = source_dir(name) / "libero" / "libero" / "benchmark" / "__init__.py"
    if not path.is_file():
        return
    original = path.read_text(encoding="utf-8")
    old = "torch.load(init_states_path)"
    new = "torch.load(init_states_path, weights_only=False)"
    if old in original:
        path.write_text(original.replace(old, new), encoding="utf-8")
        print(f"[{name}] Patched initial-state torch.load(..., weights_only=False) in {path}")
    elif new in original:
        print(f"[{name}] Initial-state loader already patched ({path})")
    else:
        raise RuntimeError(f"Unexpected initial-state loader signature in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("libero", "libero-plus", "all"), default="all", nargs="?")
    parser.add_argument("--check", action="store_true", help="Only inspect whether simulator checkouts exist")
    args = parser.parse_args()

    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    names = tuple(SOURCES) if args.backend == "all" else (args.backend,)

    for name in names:
        path = source_dir(name)
        if source_ready(name):
            print(f"[{name}] Ready: {path}")
            if not args.check:
                patch_init_state_loader(name)
            continue

        if args.check:
            print(f"[{name}] Missing: {path}")
            continue

        if path.exists():
            raise SystemExit(f"Incomplete checkout exists at {path}; remove or repair it before retrying.")

        _, repo_url, _ = SOURCES[name]
        print(f"[{name}] Cloning {repo_url} -> {path}")
        subprocess.run(["git", "clone", "--filter=blob:none", repo_url, str(path)], check=True)
        if not source_ready(name):
            raise RuntimeError(f"Cloned repository does not contain expected entry point: {path}")
        patch_init_state_loader(name)
        print(f"[{name}] Ready: {path}")

    if not args.check and "libero-plus" in names:
        assets_dir = source_dir("libero-plus") / "libero" / "libero" / "assets"
        print(
            "\nNote: LIBERO-Plus also requires its perturbed MuJoCo assets archive from Hugging Face "
            "(https://huggingface.co/datasets/sylvest/libero_plus_assets) extracted into:\n"
            f"  {assets_dir}"
        )


if __name__ == "__main__":
    main()
