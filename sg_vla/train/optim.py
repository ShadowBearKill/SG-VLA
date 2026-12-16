"""Sharded FP32 ZeRO-1 optimizer, LR scheduling, and checkpoint I/O for SG-VLA.

Key engineering features:
- ``MasterZeRO1Optimizer``: keeps BF16 runtime weights on every GPU while sharding
  FP32 master weights and FP32 AdamW moments across DDP ranks (1/world_size) and
  broadcasting updated weights in coalesced 128 MiB buffers. Fits 3.40B SG-VLA
  (2.88B trainable) comfortably in 17.9 GiB/GPU on 8x RTX 5090 (32 GB).
- Elastic cross-world-size ZeRO-1 resharding: seamlessly resumes FP32 master weights
  and AdamW moments across different GPU counts (e.g., 8 GPUs <-> 4 GPUs).
- ``CPUOffloadMasterOptimizer``: host-RAM FP32 master + BF16 AdamW moments fallback
  for single-GPU 32 GB debugging and fine-tuning.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import math
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.optim.lr_scheduler import LambdaLR

from sg_vla.models.precision import is_fp32_state_key


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    return obj


class MasterZeRO1Optimizer:
    """Sharded FP32 master-weight + AdamW optimizer (ZeRO-1) for BF16 DDP training."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
        shard: bool = True,
        max_broadcast_chunk_mb: int = 128,
    ) -> None:
        self.world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        self.rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        self.shard = bool(shard and self.world_size > 1)
        self.num_shards = self.world_size if self.shard else 1
        self.my_shard = self.rank if self.shard else 0

        self._all_model_params: list[torch.nn.Parameter] = []
        self._param_owners: list[tuple[int, torch.nn.Parameter]] = []
        self._local_pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []

        shard_loads = [0] * self.num_shards
        local_groups: list[dict[str, Any]] = []
        fallback_lr = float(param_groups[0]["lr"]) if param_groups else 0.0

        for group in param_groups:
            local_masters: list[torch.nn.Parameter] = []
            for p in group["params"]:
                self._all_model_params.append(p)
                owner = min(range(self.num_shards), key=lambda r: shard_loads[r])
                shard_loads[owner] += p.numel()
                self._param_owners.append((owner, p))
                if owner == self.my_shard:
                    p_master = torch.nn.Parameter(p.detach().float().clone())
                    local_masters.append(p_master)
                    self._local_pairs.append((p, p_master))
            if local_masters:
                local_g = {k: v for k, v in group.items() if k != "params"}
                local_g["params"] = local_masters
                local_groups.append(local_g)

        if not local_groups:
            local_groups.append(
                {"params": [torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))], "lr": fallback_lr, "weight_decay": 0.0}
            )

        self.optim = torch.optim.AdamW(local_groups, betas=betas, eps=eps)

        self._broadcast_chunks: list[tuple[int, list[torch.nn.Parameter]]] = []
        if self.shard:
            max_bytes = max(int(max_broadcast_chunk_mb), 1) * 1024 * 1024
            buckets: dict[tuple[int, torch.dtype], list[torch.nn.Parameter]] = {}
            for owner, p in self._param_owners:
                buckets.setdefault((owner, p.dtype), []).append(p)
            for (owner, _dtype), plist in buckets.items():
                cur: list[torch.nn.Parameter] = []
                cur_bytes = 0
                for p in plist:
                    nbytes = p.numel() * p.element_size()
                    if cur and cur_bytes + nbytes > max_bytes:
                        self._broadcast_chunks.append((owner, cur))
                        cur, cur_bytes = [], 0
                    cur.append(p)
                    cur_bytes += nbytes
                if cur:
                    self._broadcast_chunks.append((owner, cur))

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optim.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._all_model_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        self.optim.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def broadcast_params(self) -> None:
        if not self.shard:
            return
        for owner, plist in self._broadcast_chunks:
            tensors = [p.data for p in plist]
            flat = torch._utils._flatten_dense_tensors(tensors)
            dist.broadcast(flat, src=owner)
            if self.rank != owner:
                for p, synced in zip(plist, torch._utils._unflatten_dense_tensors(flat, tensors)):
                    p.data.copy_(synced)
            del flat

    @torch.no_grad()
    def step(self) -> None:
        for p_model, p_master in self._local_pairs:
            p_master.grad = p_model.grad.detach().float() if p_model.grad is not None else None
        self.optim.step()
        self.optim.zero_grad(set_to_none=True)
        for p_model, p_master in self._local_pairs:
            p_model.data.copy_(p_master.data.to(dtype=p_model.dtype))
        self.broadcast_params()

    def local_state_dict(self) -> dict[str, Any]:
        return {
            "optim": self.optim.state_dict(),
            "master_params": [p_master.detach().cpu() for _, p_master in self._local_pairs],
        }

    @torch.no_grad()
    def load_local_state_dict(self, state: dict[str, Any]) -> None:
        saved_masters = state.get("master_params")
        if saved_masters is not None:
            if len(saved_masters) != len(self._local_pairs):
                raise ValueError(
                    f"Master param count mismatch on rank {self.rank}: "
                    f"saved={len(saved_masters)} vs current={len(self._local_pairs)}"
                )
            for (p_model, p_master), saved_t in zip(self._local_pairs, saved_masters):
                p_master.data.copy_(saved_t.to(device=p_master.device, dtype=torch.float32))
                p_model.data.copy_(p_master.data.to(dtype=p_model.dtype))
        self.optim.load_state_dict(state["optim"])
        self.broadcast_params()


class CPUOffloadMasterOptimizer(torch.optim.Optimizer):
    """Host-RAM FP32 master + BF16 AdamW moments optimizer for single-GPU 32 GB training."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1.0e-8,
    ) -> None:
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.step_count = 0
        self._group_entries: list[list[tuple[torch.nn.Parameter, torch.nn.Parameter, torch.Tensor, torch.Tensor]]] = []
        self._local_pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []

        master_groups: list[dict[str, Any]] = []
        for group in param_groups:
            entries = []
            masters = []
            for p in group["params"]:
                pm = torch.nn.Parameter(p.detach().to(device="cpu", dtype=torch.float32), requires_grad=False)
                m = torch.zeros_like(pm.data, dtype=torch.bfloat16)
                v = torch.zeros_like(pm.data, dtype=torch.bfloat16)
                entries.append((p, pm, m, v))
                masters.append(pm)
                self._local_pairs.append((p, pm))
            self._group_entries.append(entries)
            master_groups.append(
                {
                    "params": masters,
                    "lr": float(group["lr"]),
                    "weight_decay": float(group.get("weight_decay", 0.0)),
                    "group_name": group.get("group_name", ""),
                }
            )
        super().__init__(master_groups, {"lr": 1.0e-4, "weight_decay": 0.0})
        self.optim = self

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p_model, _ in self._local_pairs:
            if set_to_none:
                p_model.grad = None
            elif p_model.grad is not None:
                p_model.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - self.beta1**self.step_count
        bc2 = 1.0 - self.beta2**self.step_count
        for group, entries in zip(self.param_groups, self._group_entries):
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            for p_model, p_master, m_bf16, v_bf16 in entries:
                if p_model.grad is None:
                    continue
                g = p_model.grad.detach().to(device="cpu", dtype=torch.float32)
                p_model.grad = None
                if wd != 0.0:
                    p_master.data.mul_(1.0 - lr * wd)
                m = m_bf16.float().mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                v = v_bf16.float().mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                denom = (v.sqrt() / (bc2**0.5)).add_(self.eps)
                p_master.data.addcdiv_(m, denom, value=-(lr / bc1))
                m_bf16.copy_(m.to(dtype=torch.bfloat16))
                v_bf16.copy_(v.to(dtype=torch.bfloat16))
                p_model.data.copy_(p_master.data.to(device=p_model.device, dtype=p_model.dtype))

    def broadcast_params(self) -> None:
        pass

    def local_state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "state": [
                [(pm.data.clone(), m.clone(), v.clone()) for _, pm, m, v in entries]
                for entries in self._group_entries
            ],
        }

    def load_local_state_dict(self, state: dict[str, Any]) -> None:
        self.step_count = int(state["step_count"])
        for entries, saved_entries in zip(self._group_entries, state["state"]):
            for (p_model, p_master, m, v), (pm_s, m_s, v_s) in zip(entries, saved_entries):
                p_master.data.copy_(pm_s)
                m.copy_(m_s)
                v.copy_(v_s)
                p_model.data.copy_(p_master.data.to(device=p_model.device, dtype=p_model.dtype))


def build_optimizer_param_groups(
    model: torch.nn.Module,
    *,
    base_lr: float,
    qwen_lr_scale: float = 0.2,
    qwen_vision_lr_scale: float = 0.1,
    dino_lr_scale: float = 1.0,
    action_lr_scale: float = 1.0,
    weight_decay: float = 1.0e-3,
) -> tuple[list[dict[str, Any]], list[torch.nn.Parameter]]:
    no_decay_keywords = (
        "bias",
        "norm",
        "modulation",
        "embed",
        "query_content",
        "cls_token",
        "register_tokens",
        "layerscale",
        "interval_logits",
        "a_log",
        "dt_bias",
    )
    buckets: dict[str, tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], float]] = {
        "main": ([], [], float(base_lr)),
        "action": ([], [], float(base_lr) * float(action_lr_scale)),
        "qwen_llm": ([], [], float(base_lr) * float(qwen_lr_scale)),
        "qwen_vis": ([], [], float(base_lr) * float(qwen_vision_lr_scale)),
        "dino": ([], [], float(base_lr) * float(dino_lr_scale)),
    }
    all_trainable: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        all_trainable.append(param)
        lname = name.lower()
        is_no_decay = param.ndim < 2 or any(kw in lname for kw in no_decay_keywords)
        if name == "qwen.intent_query_embed":
            bkey = "main"
        elif name.startswith("qwen.model.visual.") or name.startswith("qwen.visual."):
            bkey = "qwen_vis"
        elif name.startswith("qwen."):
            bkey = "qwen_llm"
        elif name.startswith("current_spatial_dino_encoder."):
            bkey = "dino"
        elif (
            name.startswith("action_expert.")
            or name.startswith("action_")
            or name.startswith("context_proprio_")
        ):
            bkey = "action"
        else:
            bkey = "main"
        decay_list, nodecay_list, _ = buckets[bkey]
        (nodecay_list if is_no_decay else decay_list).append(param)

    groups: list[dict[str, Any]] = []
    for bkey in ("main", "action", "qwen_llm", "qwen_vis", "dino"):
        decay_list, nodecay_list, lr = buckets[bkey]
        if decay_list:
            groups.append({"params": decay_list, "lr": lr, "weight_decay": float(weight_decay), "group_name": f"{bkey}_decay"})
        if nodecay_list:
            groups.append({"params": nodecay_list, "lr": lr, "weight_decay": 0.0, "group_name": f"{bkey}_nodecay"})
    return groups, all_trainable


def build_lr_scheduler(
    optimizer: MasterZeRO1Optimizer | CPUOffloadMasterOptimizer,
    *,
    scheduler_type: str = "cosine",
    max_steps: int = 30_000,
    warmup_steps: int = 1_500,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    scheduler_type = str(scheduler_type).strip().lower()
    if scheduler_type not in {"cosine", "constant"}:
        raise ValueError(f"Unsupported lr_scheduler_type={scheduler_type!r}")
    max_steps = max(int(max_steps), 1)
    warmup_steps = min(max(int(warmup_steps), 0), max(max_steps - 1, 0))
    remaining = max(max_steps - warmup_steps, 1)
    min_ratio = float(min_lr_ratio)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(float(step + 1) / float(warmup_steps), 1.0e-6)
        if scheduler_type == "constant":
            return 1.0
        progress = min(max(float(step - warmup_steps) / float(remaining), 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer.optim, lr_lambda=_lr_lambda)


def export_policy_checkpoint(
    path: Path,
    *,
    unwrapped_model: torch.nn.Module,
    train_cfg: Any,
    checkpoint_normalization: dict[str, Any],
    global_step: int,
) -> None:
    """Export an evaluation-ready BF16 ``policy.pt`` checkpoint preserving FP32-sensitive tensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    exact_fp32_imagenet = {
        "current_spatial_dino_encoder.imagenet_mean": torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1),
        "current_spatial_dino_encoder.imagenet_std": torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1),
    }
    state_dict_out: dict[str, torch.Tensor] = {}
    for k, v in unwrapped_model.state_dict().items():
        if k in exact_fp32_imagenet:
            state_dict_out[k] = exact_fp32_imagenet[k].clone()
            continue
        t_cpu = v.detach().cpu()
        if torch.is_floating_point(t_cpu) and not is_fp32_state_key(k):
            t_cpu = t_cpu.to(dtype=torch.bfloat16)
        state_dict_out[k] = t_cpu

    model_cfg_dict = to_jsonable(asdict(unwrapped_model.config))
    config_overrides = {k: copy.deepcopy(v) for k, v in model_cfg_dict.items() if k != "dino_spatial_mean"}
    config_overrides.update(
        {
            "action_norm_mode": str(train_cfg.action_norm_mode),
            "instruction_template": str(train_cfg.instruction_template),
            "proprio_norm_mode": str(train_cfg.proprio_norm_mode),
            "proprio_norm_clip": float(train_cfg.proprio_norm_clip),
            "teacher_type": str(train_cfg.teacher_type),
            "eval_vjepa_anchor_temporal_mode": str(train_cfg.eval_vjepa_anchor_temporal_mode),
            "eval_vjepa_anchor_prev_offset": int(train_cfg.eval_vjepa_anchor_prev_offset),
            "checkpoint_normalization": copy.deepcopy(checkpoint_normalization),
        }
    )

    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format_version": 1,
            "step": int(global_step),
            "state_dict": state_dict_out,
            "model_config": model_cfg_dict,
            "config_overrides": config_overrides,
            "extra": {"model_family": "sg_vla"},
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def save_resume_bundle(
    state_dir: Path,
    *,
    unwrapped_model: torch.nn.Module,
    optimizer: MasterZeRO1Optimizer | CPUOffloadMasterOptimizer,
    scheduler: LambdaLR,
    train_cfg: Any,
    checkpoint_normalization: dict[str, Any],
    global_step: int,
    epoch: int,
    rank: int,
    world_size: int,
) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        export_policy_checkpoint(
            state_dir / "policy_latest.pt",
            unwrapped_model=unwrapped_model,
            train_cfg=train_cfg,
            checkpoint_normalization=checkpoint_normalization,
            global_step=global_step,
        )
        fp32_tmp = state_dir / "model_fp32.pt.tmp"
        torch.save(
            {
                "step": int(global_step),
                "epoch": int(epoch),
                "world_size": int(world_size),
                "model_state_dict": {k: v.detach().cpu() for k, v in unwrapped_model.state_dict().items()},
                "scheduler_state_dict": scheduler.state_dict(),
            },
            fp32_tmp,
        )
        os.replace(fp32_tmp, state_dir / "model_fp32.pt")

    opt_tmp = state_dir / f"opt_rank{rank:02d}.pt.tmp"
    torch.save(
        {
            "step": int(global_step),
            "opt_state": optimizer.local_state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "rng_np": np.random.get_state(),
            "rng_py": random.getstate(),
        },
        opt_tmp,
    )
    os.replace(opt_tmp, state_dir / f"opt_rank{rank:02d}.pt")
    if world_size > 1:
        dist.barrier()


def _try_reshard_zero1_opt_payload(
    state_dir: Path,
    *,
    optimizer: MasterZeRO1Optimizer,
    saved_ws: int,
    global_step: int,
    rank: int,
) -> dict[str, Any] | None:
    """Reassemble FP32 master weights & AdamW moments when resuming across different GPU counts."""
    old_num_shards = max(int(saved_ws), 1)
    my_gidxs = [gidx for gidx, (owner, _) in enumerate(optimizer._param_owners) if owner == optimizer.my_shard]
    if len(my_gidxs) != len(optimizer._local_pairs):
        return None

    old_loads = [0] * old_num_shards
    old_counts = [0] * old_num_shards
    old_loc: list[tuple[int, int]] = []
    for p in optimizer._all_model_params:
        old_owner = min(range(old_num_shards), key=lambda r: old_loads[r])
        old_loads[old_owner] += p.numel()
        old_loc.append((old_owner, old_counts[old_owner]))
        old_counts[old_owner] += 1

    needed: dict[int, list[tuple[int, int]]] = {}
    for new_lidx, gidx in enumerate(my_gidxs):
        old_owner, old_lidx = old_loc[gidx]
        needed.setdefault(old_owner, []).append((new_lidx, old_lidx))

    if any(not (state_dir / f"opt_rank{o:02d}.pt").is_file() for o in needed):
        return None

    new_masters: list[torch.Tensor | None] = [None] * len(my_gidxs)
    new_opt_state: dict[int, dict[str, Any]] = {}
    rng_payload: dict[str, Any] = {}
    preferred_rng = int(rank) % old_num_shards

    for old_owner in sorted(needed):
        loaded = torch.load(state_dir / f"opt_rank{old_owner:02d}.pt", map_location="cpu", weights_only=False, mmap=True)
        if int(loaded.get("step", -1)) != int(global_step):
            return None
        opt_state = loaded.get("opt_state", {})
        saved_masters = opt_state.get("master_params")
        saved_state = opt_state.get("optim", {}).get("state", {})
        if saved_masters is None or len(saved_masters) != old_counts[old_owner]:
            return None
        for new_lidx, old_lidx in needed[old_owner]:
            _, p_master = optimizer._local_pairs[new_lidx]
            src_m = saved_masters[old_lidx]
            if tuple(src_m.shape) != tuple(p_master.shape):
                return None
            new_masters[new_lidx] = src_m.detach().to(device="cpu", dtype=torch.float32).clone()
            src_entry = saved_state.get(old_lidx, saved_state.get(str(old_lidx)))
            if isinstance(src_entry, dict):
                new_opt_state[new_lidx] = {
                    k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                    for k, v in src_entry.items()
                }
        if old_owner == preferred_rng and not rng_payload:
            for rk in ("rng_torch", "rng_cuda", "rng_np", "rng_py"):
                if loaded.get(rk) is not None:
                    rv = loaded[rk]
                    rng_payload[rk] = rv.detach().cpu().clone() if torch.is_tensor(rv) else copy.deepcopy(rv)

    if any(t is None for t in new_masters):
        return None
    return {
        "step": int(global_step),
        "opt_state": {
            "master_params": new_masters,
            "optim": {
                "state": new_opt_state,
                "param_groups": copy.deepcopy(optimizer.optim.state_dict()["param_groups"]),
            },
        },
        **rng_payload,
    }


def load_resume_bundle(
    state_dir: Path,
    *,
    unwrapped_model: torch.nn.Module,
    optimizer: MasterZeRO1Optimizer | CPUOffloadMasterOptimizer,
    scheduler: LambdaLR,
    rank: int,
    world_size: int,
) -> tuple[int, int]:
    model_pt = state_dir / "model_fp32.pt"
    if not model_pt.is_file():
        raise FileNotFoundError(f"Resume bundle missing {model_pt}")
    payload = torch.load(model_pt, map_location="cpu", weights_only=False, mmap=True)
    saved_ws = int(payload.get("world_size", world_size))
    unwrapped_model.load_state_dict(payload["model_state_dict"], strict=True)
    global_step = int(payload["step"])
    epoch = int(payload.get("epoch", 0))
    sched_sd = payload.get("scheduler_state_dict")
    del payload

    opt_payload: dict[str, Any] | None = None
    opt_pt = state_dir / f"opt_rank{rank:02d}.pt"
    if saved_ws == world_size and opt_pt.is_file():
        loaded_opt = torch.load(opt_pt, map_location="cpu", weights_only=False, mmap=True)
        if int(loaded_opt.get("step", -1)) == global_step:
            opt_payload = loaded_opt
    elif saved_ws != world_size and isinstance(optimizer, MasterZeRO1Optimizer):
        opt_payload = _try_reshard_zero1_opt_payload(
            state_dir, optimizer=optimizer, saved_ws=saved_ws, global_step=global_step, rank=rank
        )

    all_ok = opt_payload is not None
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        flag = torch.tensor(1 if all_ok else 0, device=next(unwrapped_model.parameters()).device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        all_ok = int(flag.item()) == 1

    if all_ok and opt_payload is not None:
        optimizer.load_local_state_dict(opt_payload["opt_state"])
        if opt_payload.get("rng_torch") is not None:
            torch.set_rng_state(opt_payload["rng_torch"])
        if torch.cuda.is_available() and opt_payload.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(opt_payload["rng_cuda"])
        if opt_payload.get("rng_np") is not None:
            np.random.set_state(opt_payload["rng_np"])
        if opt_payload.get("rng_py") is not None:
            random.setstate(opt_payload["rng_py"])
    else:
        for p_model, p_master in optimizer._local_pairs:
            p_master.data.copy_(p_model.detach().float())
        optimizer.broadcast_params()

    saved_last_epoch = int(sched_sd.get("last_epoch", global_step)) if isinstance(sched_sd, dict) else global_step
    scheduler.last_epoch = saved_last_epoch
    new_lrs = [float(b) * float(lmbda(saved_last_epoch)) for lmbda, b in zip(scheduler.lr_lambdas, scheduler.base_lrs)]
    for group, lr in zip(scheduler.optimizer.param_groups, new_lrs):
        group["lr"] = lr
    scheduler._last_lr = list(new_lrs)

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()
    return global_step, epoch
