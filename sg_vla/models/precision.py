"""FP32 precision preservation policy for BF16 SG-VLA training and inference.

Keeps numerically sensitive buffers and parameters in FP32 across ``model.to(bfloat16)``
and checkpoint export:
- RoPE frequency buffers (``inv_freq``, ``original_inv_freq``)
- V-JEPA teacher normalization statistics (``_dino_spatial_mean``, ``_dino_spatial_scale``)
- Qwen3.5 GatedDeltaNet native-FP32 parameters (``linear_attn.A_log``, ``linear_attn.norm.weight``)
- Interval hidden-fusion softmax logits (``interval_logits``)
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

FP32_BUFFER_NAMES: frozenset[str] = frozenset(
    {
        "inv_freq",
        "original_inv_freq",
        "_dino_spatial_mean",
        "_dino_spatial_scale",
    }
)

FP32_PARAM_SUBSTRINGS: tuple[str, ...] = ("interval_logits",)

FP32_PARAM_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.A_log",
    ".linear_attn.norm.weight",
)


def is_fp32_buffer_name(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in FP32_BUFFER_NAMES


def is_fp32_param_name(name: str) -> bool:
    if any(tok in name for tok in FP32_PARAM_SUBSTRINGS):
        return True
    if any(name.endswith(suf) for suf in FP32_PARAM_SUFFIXES):
        return True
    return False


def is_fp32_state_key(key: str) -> bool:
    return is_fp32_param_name(key) or is_fp32_buffer_name(key)


def preserve_fp32_across_apply(
    module: nn.Module,
    super_apply: Callable,
    fn: Callable,
    *,
    recurse: bool = True,
):
    """Wrap ``nn.Module._apply`` so FP32-sensitive buffers and params survive ``.to(bf16)``."""
    saved_buffers: list[tuple[nn.Module, str, torch.Tensor]] = []
    saved_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    mods = module.modules() if recurse else (module,)
    for mod in mods:
        for bname, buf in mod._buffers.items():
            if buf is not None and bname in FP32_BUFFER_NAMES and not buf.is_meta:
                saved_buffers.append((mod, bname, buf.detach().clone()))
    for pname, param in module.named_parameters(recurse=recurse):
        if is_fp32_param_name(pname) and not param.is_meta:
            saved_params.append((param, param.detach().clone()))

    result = super_apply(fn, recurse=recurse)

    for mod, bname, orig in saved_buffers:
        cur = mod._buffers.get(bname)
        if cur is not None and not cur.is_meta:
            mod._buffers[bname] = orig.to(device=cur.device, dtype=torch.float32)
    for param, orig in saved_params:
        if not param.is_meta:
            param.data = orig.to(device=param.device, dtype=torch.float32)
    return result


def enforce_fp32_precision(module: nn.Module) -> None:
    """In-place cast all FP32-sensitive parameters and buffers on ``module`` to FP32."""
    for mod in module.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and bname in FP32_BUFFER_NAMES and buf.dtype != torch.float32:
                mod._buffers[bname] = buf.float()
    for pname, param in module.named_parameters():
        if is_fp32_param_name(pname) and param.dtype != torch.float32:
            param.data = param.data.float()
