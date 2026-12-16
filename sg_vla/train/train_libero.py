#!/usr/bin/env python3
"""Distributed DDP + Sharded FP32 ZeRO-1 trainer for SG-VLA on LIBERO.

Reproduces the canonical 86.09% LIBERO-Plus / 97.35% LIBERO SG-VLA model:
- Qwen3.5-2B VLM with K=8 Semantic Intent Queries & semantic_only Cross-Attention
- Trainable DINOv2-Large + Intent-Guided GridSampler (32 geometric tokens)
- Frozen V-JEPA 2.1 + 7h7v Axis-Spatial Compactor (28 physical tokens)
- 30-layer Flow-Matching Cross-Attn Action Expert (Wan2.2-TI2V-5B initialized)
- Clean recipe: Global BS=128, 30K steps, cosine LR (1e-4 base, 0.2x Qwen LLM,
  0.1x Qwen ViT, 1.0x DINOv2 & Action Expert), BF16 + MasterZeRO1Optimizer.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from sg_vla.config import ALL_LIBERO_SUITES, DEFAULT_QWEN35_DIR, SGVLAConfig, TrainConfig
from sg_vla.data import LiberoCachedDataset, collate_libero_batch
from sg_vla.models import build_sg_vla_model
from sg_vla.train.optim import (
    CPUOffloadMasterOptimizer,
    MasterZeRO1Optimizer,
    build_lr_scheduler,
    build_optimizer_param_groups,
    export_policy_checkpoint,
    load_resume_bundle,
    save_resume_bundle,
    to_jsonable,
)


def _set_seed(seed: int, rank: int = 0) -> None:
    s = int(seed) + int(rank)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _worker_init_fn(worker_id: int) -> None:
    s = (torch.initial_seed() % (2**32)) + worker_id
    np.random.seed(s)
    random.seed(s)


def _infinite_batches(
    loader: DataLoader, sampler: DistributedSampler | None, start_epoch: int = 0
) -> Iterator[tuple[int, dict[str, Any]]]:
    epoch = int(start_epoch)
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            yield epoch, batch
        epoch += 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SG-VLA on LIBERO (DDP + BF16 + ZeRO-1)")
    p.add_argument("--dataset-root", type=Path, default=Path("data/libero_cached"))
    p.add_argument("--qwen-dir", type=Path, default=Path(DEFAULT_QWEN35_DIR))
    p.add_argument("--wan-dir", type=Path, default=None, help="Path to Wan2.2-TI2V-5B transformer directory")
    p.add_argument("--output-dir", type=Path, default=Path("train_out/sg_vla_libero"))
    p.add_argument("--suites", nargs="+", default=list(ALL_LIBERO_SUITES), choices=list(ALL_LIBERO_SUITES))
    p.add_argument("--resume", type=Path, default=None, help="Resume directory containing model_fp32.pt & opt_rank*.pt")
    p.add_argument("--skip-wan-init", action="store_true", help="Ablation: skip Wan2.2-TI2V-5B Action Expert init")

    p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size per GPU")
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=30_000)
    p.add_argument("--warmup-steps", type=int, default=1_500)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--qwen-lr-scale", type=float, default=0.2)
    p.add_argument("--qwen-vision-lr-scale", type=float, default=0.1)
    p.add_argument("--dino-lr-scale", type=float, default=1.0)
    p.add_argument("--action-lr-scale", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=1.0e-3)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--num-intent-queries", type=int, default=8)

    p.add_argument("--model-dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--no-zero1", action="store_true")
    p.add_argument("--offload-optimizer", action="store_true", help="CPU-offload FP32 optimizer states (1x32GB GPU)")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--save-resume-every", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if world_size > 1:
        init_kwargs: dict[str, Any] = {"backend": "nccl" if use_cuda else "gloo"}
        if use_cuda:
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)

    _set_seed(args.seed, rank=rank)

    output_dir = args.output_dir
    ckpt_dir = output_dir / "checkpoints"
    state_dir = output_dir / "resume_state"
    metrics_jsonl = output_dir / "train_metrics.jsonl"
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = TrainConfig(
        dataset_root=str(args.dataset_root),
        suites=tuple(args.suites),
        output_dir=str(output_dir),
        max_steps=int(args.max_steps),
        learning_rate=float(args.lr),
        qwen_lr_scale=float(args.qwen_lr_scale),
        qwen_vision_lr_scale=float(args.qwen_vision_lr_scale),
        dino_lr_scale=float(args.dino_lr_scale),
        action_lr_scale=float(args.action_lr_scale),
        weight_decay=float(args.weight_decay),
        max_grad_norm=float(args.max_grad_norm),
        min_lr_ratio=float(args.min_lr_ratio),
        seed=int(args.seed),
    )

    dataset = LiberoCachedDataset(
        dataset_root=args.dataset_root,
        suites=args.suites,
        action_norm_mode=train_cfg.action_norm_mode,
        action_clip_norm=train_cfg.action_clip_norm,
        proprio_norm_mode=train_cfg.proprio_norm_mode,
        proprio_norm_clip=train_cfg.proprio_norm_clip,
    )
    checkpoint_normalization = dataset.checkpoint_normalization
    vjepa_norm = checkpoint_normalization["dino_spatial"]

    model_cfg = SGVLAConfig(
        qwen_model_name_or_path=str(args.qwen_dir),
        qwen_num_intent_queries=int(args.num_intent_queries),
        dino_spatial_mean=tuple(vjepa_norm["mean"]),
        dino_spatial_global_scale=float(vjepa_norm["global_scale"]),
        use_gradient_checkpointing=not bool(args.no_grad_ckpt),
    )

    model, _ = build_sg_vla_model(
        model_cfg,
        device="cpu",
        dtype=torch.float32,
        load_pretrained_backbones=(args.resume is None),
    )
    model.set_vjepa_norm(vjepa_norm["mean"], float(vjepa_norm["global_scale"]))

    wan_init_stats: dict[str, int] | None = None
    if args.resume is None and not args.skip_wan_init:
        wan_init_stats = model.init_from_wan22_pretrained(wan_dir=args.wan_dir)
        if rank == 0:
            print(f"[init] Wan2.2-TI2V-5B Action Expert init: {wan_init_stats}", flush=True)

    use_bf16 = (args.model_dtype == "bf16") or (args.model_dtype == "auto" and use_cuda)
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model.set_gradient_checkpointing(not bool(args.no_grad_ckpt))
    model = model.to(device=device, dtype=model_dtype)
    model.apply_precision_policy()
    model.train()
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ddp_model: torch.nn.Module = (
        DDP(
            model,
            device_ids=[local_rank] if use_cuda else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            find_unused_parameters=False,
        )
        if world_size > 1
        else model
    )

    param_groups, trainable_params = build_optimizer_param_groups(
        model,
        base_lr=train_cfg.learning_rate,
        qwen_lr_scale=train_cfg.qwen_lr_scale,
        qwen_vision_lr_scale=train_cfg.qwen_vision_lr_scale,
        dino_lr_scale=train_cfg.dino_lr_scale,
        action_lr_scale=train_cfg.action_lr_scale,
        weight_decay=train_cfg.weight_decay,
    )
    use_zero1 = bool(world_size > 1 and (not args.no_zero1) and (not args.offload_optimizer))
    optimizer: MasterZeRO1Optimizer | CPUOffloadMasterOptimizer = (
        CPUOffloadMasterOptimizer(param_groups, betas=(train_cfg.adam_beta1, train_cfg.adam_beta2), eps=train_cfg.adam_eps)
        if args.offload_optimizer
        else MasterZeRO1Optimizer(
            param_groups, betas=(train_cfg.adam_beta1, train_cfg.adam_beta2), eps=train_cfg.adam_eps, shard=use_zero1
        )
    )
    scheduler = build_lr_scheduler(
        optimizer,
        scheduler_type=train_cfg.lr_scheduler_type,
        max_steps=train_cfg.max_steps,
        warmup_steps=int(args.warmup_steps),
        min_lr_ratio=train_cfg.min_lr_ratio,
    )

    global_step, start_epoch = 0, 0
    if args.resume is not None:
        global_step, start_epoch = load_resume_bundle(
            args.resume,
            unwrapped_model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            rank=rank,
            world_size=world_size,
        )
        if rank == 0:
            print(f"[resume] Resumed from {args.resume} at step={global_step}, epoch={start_epoch}", flush=True)

    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        if world_size > 1
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=int(args.num_workers),
        pin_memory=use_cuda,
        drop_last=True,
        persistent_workers=(int(args.num_workers) > 0),
        worker_init_fn=_worker_init_fn,
        collate_fn=collate_libero_batch,
    )

    if rank == 0:
        cfg_dump = {k: v for k, v in to_jsonable(asdict(model.config)).items() if k != "dino_spatial_mean"}
        cfg_dump.update(
            {
                "suites": list(args.suites),
                "dataset_samples": len(dataset),
                "world_size": world_size,
                "micro_batch_size": int(args.batch_size),
                "grad_accum_steps": int(args.grad_accum_steps),
                "effective_global_batch_size": int(args.batch_size) * world_size * int(args.grad_accum_steps),
                "max_steps": train_cfg.max_steps,
                "warmup_steps": int(args.warmup_steps),
                "lr": train_cfg.learning_rate,
                "qwen_lr_scale": train_cfg.qwen_lr_scale,
                "qwen_vision_lr_scale": train_cfg.qwen_vision_lr_scale,
                "dino_lr_scale": train_cfg.dino_lr_scale,
                "model_dtype": str(model_dtype).replace("torch.", ""),
                "use_zero1": use_zero1,
                "total_params": total_params,
                "trainable_params": trainable_count,
                "wan_backbone_init": wan_init_stats,
            }
        )
        (output_dir / "train_config.json").write_text(json.dumps(cfg_dump, indent=2), encoding="utf-8")
        print(f"[SG-VLA] Total params: {total_params / 1e9:.2f}B | Trainable: {trainable_count / 1e9:.2f}B", flush=True)

    batch_iter = _infinite_batches(loader, sampler, start_epoch=start_epoch)
    grad_accum = max(int(args.grad_accum_steps), 1)
    enable_autocast = bool(use_cuda or use_bf16)
    autocast_dtype = torch.bfloat16 if enable_autocast else torch.float32

    optimizer.zero_grad(set_to_none=True)
    t_run_start = time.perf_counter()
    step_start = global_step

    try:
        while global_step < train_cfg.max_steps:
            t0 = time.perf_counter()
            acc_loss = torch.zeros((), device=device, dtype=torch.float32)
            acc_unw = torch.zeros((), device=device, dtype=torch.float32)
            acc_gcond = torch.zeros((), device=device, dtype=torch.float32)
            last_z_std = torch.zeros((), device=device, dtype=torch.float32)
            cur_epoch = start_epoch

            for micro_idx in range(grad_accum):
                cur_epoch, batch = next(batch_iter)
                views = [v.to(device=device, dtype=torch.float32, non_blocking=True) for v in batch["views"]]
                anchor_vjepa = batch["anchor_vjepa_spatial"].to(device=device, dtype=torch.float32, non_blocking=True)
                actions = batch["actions"].to(device=device, dtype=torch.float32, non_blocking=True)
                proprio = batch["proprio"].to(device=device, dtype=torch.float32, non_blocking=True)
                action_is_pad = batch["action_is_pad"].to(device=device, dtype=torch.bool, non_blocking=True)

                sync_grad = (micro_idx == grad_accum - 1) or (world_size == 1)
                sync_ctx = ddp_model.no_sync() if (world_size > 1 and not sync_grad) else torch.enable_grad()
                with sync_ctx:
                    with torch.autocast(
                        device_type="cuda" if use_cuda else "cpu", dtype=autocast_dtype, enabled=enable_autocast
                    ):
                        out = ddp_model(
                            views,
                            anchor_vjepa,
                            actions,
                            task_texts=batch["task_texts"],
                            proprio=proprio,
                            action_is_pad=action_is_pad,
                            use_flow_training_weight=train_cfg.use_flow_training_weight,
                        )
                        scaled_loss = out["loss"] / float(grad_accum)
                    scaled_loss.backward()

                inv_ga = 1.0 / float(grad_accum)
                acc_loss += out["loss"].detach().float() * inv_ga
                acc_unw += out["loss_action_unweighted"].detach().float() * inv_ga
                if "grid_cond_rms" in out:
                    acc_gcond += out["grid_cond_rms"].detach().float() * inv_ga
                last_z_std = out["z_now_std"].detach().float()

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, train_cfg.max_grad_norm)
            step_lr = max(float(g["lr"]) for g in optimizer.param_groups)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
            dt = time.perf_counter() - t0

            if global_step == 1 or global_step % int(args.log_every) == 0 or global_step == train_cfg.max_steps:
                stats_vec = torch.stack([acc_loss, acc_unw, last_z_std, acc_gcond])
                if world_size > 1:
                    dist.all_reduce(stats_vec, op=dist.ReduceOp.AVG)
                if rank == 0:
                    elapsed = max(time.perf_counter() - t_run_start, 1e-6)
                    done = max(global_step - step_start, 1)
                    eta_s = int(max(train_cfg.max_steps - global_step, 0) / max(done / elapsed, 1e-9))
                    eta_h, rem = divmod(eta_s, 3600)
                    eta_m, eta_sec = divmod(rem, 60)
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if use_cuda else 0.0
                    rec = {
                        "step": global_step,
                        "epoch": cur_epoch,
                        "loss": round(float(stats_vec[0].item()), 6),
                        "loss_action_unw": round(float(stats_vec[1].item()), 6),
                        "grad_norm": round(float(grad_norm), 5),
                        "z_now_std": round(float(stats_vec[2].item()), 5),
                        "grid_cond_rms": round(float(stats_vec[3].item()), 5),
                        "lr": step_lr,
                        "step_sec": round(dt, 3),
                        "max_vram_gb": round(vram_gb, 2),
                    }
                    with open(metrics_jsonl, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                    print(
                        f"[sg_vla step {global_step:05d}/{train_cfg.max_steps:05d}] ep={cur_epoch} "
                        f"loss={rec['loss']:.4f}(unw={rec['loss_action_unw']:.4f}) gcond={rec['grid_cond_rms']:.4f} "
                        f"gnorm={rec['grad_norm']:.3f} z_std={rec['z_now_std']:.3f} lr={step_lr:.2e} "
                        f"{dt:.2f}s/it vram={vram_gb:.1f}G ETA={eta_h:02d}:{eta_m:02d}:{eta_sec:02d}",
                        flush=True,
                    )

            if int(args.save_every) > 0 and (global_step % int(args.save_every) == 0 or global_step == train_cfg.max_steps):
                if rank == 0:
                    step_ckpt = ckpt_dir / f"policy_step_{global_step:06d}.pt"
                    print(f"[ckpt] Exporting evaluation checkpoint -> {step_ckpt}", flush=True)
                    export_policy_checkpoint(
                        step_ckpt,
                        unwrapped_model=model,
                        train_cfg=train_cfg,
                        checkpoint_normalization=checkpoint_normalization,
                        global_step=global_step,
                    )
                    export_policy_checkpoint(
                        output_dir / "policy_latest.pt",
                        unwrapped_model=model,
                        train_cfg=train_cfg,
                        checkpoint_normalization=checkpoint_normalization,
                        global_step=global_step,
                    )
                if world_size > 1:
                    dist.barrier()

            if int(args.save_resume_every) > 0 and (
                global_step % int(args.save_resume_every) == 0 or global_step == train_cfg.max_steps
            ):
                save_resume_bundle(
                    state_dir,
                    unwrapped_model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    train_cfg=train_cfg,
                    checkpoint_normalization=checkpoint_normalization,
                    global_step=global_step,
                    epoch=cur_epoch,
                    rank=rank,
                    world_size=world_size,
                )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
