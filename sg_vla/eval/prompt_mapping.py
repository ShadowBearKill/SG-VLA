"""Exact plaintext prompt lookup for LIBERO and LIBERO-Plus evaluation."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

DEFAULT_PROMPT_MAP = Path(__file__).with_name("libero_prompt_mapping.json")


@lru_cache(maxsize=8)
def load_prompt_mapping(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    payload = json.loads(p.read_text(encoding="utf-8"))
    if payload.get("version") != 2:
        raise ValueError(f"Unsupported prompt mapping version: {p}")
    return payload


def resolve_training_prompt(
    benchmark_prompt: str,
    *,
    task_name: str = "",
    backend: str | None = None,
    mapping_path: str | Path | None = None,
) -> str:
    """Resolve LIBERO benchmark prompt to training phrasing while preserving language perturbations."""
    if "_language_" in task_name:
        return benchmark_prompt
    backend = backend or os.environ.get("SGVLA_LIBERO_BACKEND")
    mapping = load_prompt_mapping(str(mapping_path or DEFAULT_PROMPT_MAP))
    for candidate in (backend,) if backend else ("libero", "libero-plus"):
        text = mapping.get("prompt_to_training", {}).get(candidate, {}).get(benchmark_prompt)
        if isinstance(text, str) and text.strip():
            return text
    return benchmark_prompt
