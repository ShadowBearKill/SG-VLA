#!/usr/bin/env python3
"""Prepare cached LIBERO training data (224x224 LMDB frames + frozen V-JEPA 2.1 features).

Stages:
  1. ``frames`` : Extract 224x224 bilinear-resized RGB frames into per-suite LMDBs,
                  remap OpenVLA gripper actions (-1=open/+1=close -> 1=open/0=close),
                  and save ``episodes_meta.pt``, ``meta/tasks.jsonl``, and ``global_stats.json``.
  2. ``vjepa``  : Multi-GPU (``torchrun``) frozen V-JEPA 2.1 (``vjepa2_1_vit_large_384``)
                  spatial feature extraction (``[N_frames, 392, 1024]`` FP16 binary per suite)
                  and exact global ``vjepa_spatial_norm.json`` (``mean`` & ``global_scale``).

Example:
  torchrun --nproc_per_node=4 -m sg_vla.data.prepare_libero \
      --raw-dir data/libero_raw --download --out-dir data/libero_cached
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

import lmdb
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from tqdm import tqdm

from sg_vla.config import ALL_LIBERO_SUITES, DEFAULT_VJEPA_MODEL
from sg_vla.data.libero_dataset import clean_instruction, suite_dir_name
from sg_vla.models.vjepa_hub import load_vjepa_model

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

LIBERO_TASK_TO_SUITE: dict[str, str] = {
    # libero_spatial (10)
    "pick up the black bowl between the plate and the ramekin and place it on the plate": "libero_spatial",
    "pick up the black bowl next to the ramekin and place it on the plate": "libero_spatial",
    "pick up the black bowl from table center and place it on the plate": "libero_spatial",
    "pick up the black bowl on the cookie box and place it on the plate": "libero_spatial",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": "libero_spatial",
    "pick up the black bowl on the ramekin and place it on the plate": "libero_spatial",
    "pick up the black bowl next to the cookie box and place it on the plate": "libero_spatial",
    "pick up the black bowl on the stove and place it on the plate": "libero_spatial",
    "pick up the black bowl next to the plate and place it on the plate": "libero_spatial",
    "pick up the black bowl on the wooden cabinet and place it on the plate": "libero_spatial",
    # libero_object (10)
    "pick up the alphabet soup and place it in the basket": "libero_object",
    "pick up the cream cheese and place it in the basket": "libero_object",
    "pick up the salad dressing and place it in the basket": "libero_object",
    "pick up the bbq sauce and place it in the basket": "libero_object",
    "pick up the ketchup and place it in the basket": "libero_object",
    "pick up the tomato sauce and place it in the basket": "libero_object",
    "pick up the butter and place it in the basket": "libero_object",
    "pick up the milk and place it in the basket": "libero_object",
    "pick up the chocolate pudding and place it in the basket": "libero_object",
    "pick up the orange juice and place it in the basket": "libero_object",
    # libero_goal (10)
    "open the middle drawer of the cabinet": "libero_goal",
    "put the bowl on the stove": "libero_goal",
    "put the wine bottle on top of the cabinet": "libero_goal",
    "open the top drawer and put the bowl inside": "libero_goal",
    "put the bowl on top of the cabinet": "libero_goal",
    "push the plate to the front of the stove": "libero_goal",
    "put the cream cheese in the bowl": "libero_goal",
    "turn on the stove": "libero_goal",
    "put the bowl on the plate": "libero_goal",
    "put the wine bottle on the rack": "libero_goal",
    # libero_10 (10)
    "put both the alphabet soup and the tomato sauce in the basket": "libero_10",
    "put both the cream cheese box and the butter in the basket": "libero_10",
    "turn on the stove and put the moka pot on it": "libero_10",
    "put the black bowl in the bottom drawer of the cabinet and close it": "libero_10",
    "put the white mug on the left plate and put the yellow and white mug on the right plate": "libero_10",
    "pick up the book and place it in the back compartment of the caddy": "libero_10",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": "libero_10",
    "put both the alphabet soup and the cream cheese box in the basket": "libero_10",
    "put both moka pots on the stove": "libero_10",
    "put the yellow and white mug in the microwave and close it": "libero_10",
}


def _center_crop_resize_pil(pil: Image.Image, h: int, w: int) -> Image.Image:
    pil = pil.convert("RGB")
    sw, sh = pil.size
    if sw == w and sh == h:
        return pil
    scale = max(w / sw, h / sh)
    resized = pil.resize((round(sw * scale), round(sh * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - w) // 2, 0)
    top = max((rh - h) // 2, 0)
    return resized.crop((left, top, left + w, top + h))


def _encode_jpeg_bytes(img_cell: Any, image_h: int, image_w: int, jpeg_quality: int) -> bytes:
    raw_bytes = img_cell["bytes"] if isinstance(img_cell, dict) else bytes(img_cell)
    resized = _center_crop_resize_pil(Image.open(io.BytesIO(raw_bytes)), image_h, image_w)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=jpeg_quality)
    return buf.getvalue()


def _process_one_parquet_worker(job: tuple[str, int, str, int, int, int]) -> dict[str, Any]:
    parquet_path, ep_idx_raw, task_text, image_h, image_w, jpeg_quality = job
    tbl = pq.read_table(parquet_path)
    col_names = set(tbl.column_names)
    act_col = "actions" if "actions" in col_names else "action"
    state_col = "state" if "state" in col_names else "observation.state"
    img0_col = "image" if "image" in col_names else "observation.images.image"
    img1_col = "wrist_image" if "wrist_image" in col_names else "observation.images.wrist_image"

    actions = np.stack(tbl[act_col].to_numpy(zero_copy_only=False)).astype(np.float32)
    states = np.stack(tbl[state_col].to_numpy(zero_copy_only=False)).astype(np.float32)

    # Convert OpenVLA LIBERO gripper (-1=open, +1=close) -> canonical (1=open, 0=close)
    if float(actions[:, -1].min()) < -0.1:
        actions = actions.copy()
        actions[:, -1] = (1.0 - actions[:, -1]) * 0.5

    v0_jpegs = [_encode_jpeg_bytes(c, image_h, image_w, jpeg_quality) for c in tbl[img0_col].to_pylist()]
    v1_jpegs = [_encode_jpeg_bytes(c, image_h, image_w, jpeg_quality) for c in tbl[img1_col].to_pylist()]
    return {
        "source_episode_index": int(ep_idx_raw),
        "task": task_text,
        "length": int(actions.shape[0]),
        "actions": actions,
        "states": states,
        "v0_jpegs": v0_jpegs,
        "v1_jpegs": v1_jpegs,
    }


def _find_episode_parquet(raw_dir: Path, ep_idx: int, chunks_size: int = 1000) -> Path:
    chunk_id = ep_idx // chunks_size
    p = raw_dir / "data" / f"chunk-{chunk_id:03d}" / f"episode_{ep_idx:06d}.parquet"
    if p.is_file():
        return p
    matches = list((raw_dir / "data").glob(f"*/episode_{ep_idx:06d}.parquet"))
    if not matches:
        raise FileNotFoundError(f"Missing parquet for episode {ep_idx} under {raw_dir / 'data'}")
    return matches[0]


def _aggregate_global_stats(out_dir: Path, suites: Sequence[str]) -> None:
    act_n = 0
    act_sum = np.zeros(7, dtype=np.float64)
    act_sq_sum = np.zeros(7, dtype=np.float64)
    act_min = np.full(7, np.inf, dtype=np.float64)
    act_max = np.full(7, -np.inf, dtype=np.float64)

    st_n = 0
    st_sum = np.zeros(8, dtype=np.float64)
    st_sq_sum = np.zeros(8, dtype=np.float64)
    st_min = np.full(8, np.inf, dtype=np.float64)
    st_max = np.full(8, -np.inf, dtype=np.float64)
    included: list[str] = []

    for suite in suites:
        meta_path = out_dir / suite_dir_name(suite) / "episodes_meta.pt"
        if not meta_path.is_file():
            continue
        s = torch.load(meta_path, map_location="cpu", weights_only=False)["suite_stats"]
        n = int(s["num_frames"])
        act_n += n
        act_sum += np.asarray(s["act_sum"], dtype=np.float64)
        act_sq_sum += np.asarray(s["act_sq_sum"], dtype=np.float64)
        act_min = np.minimum(act_min, np.asarray(s["act_min"], dtype=np.float64))
        act_max = np.maximum(act_max, np.asarray(s["act_max"], dtype=np.float64))

        st_n += n
        st_sum += np.asarray(s["state_sum"], dtype=np.float64)
        st_sq_sum += np.asarray(s["state_sq_sum"], dtype=np.float64)
        st_min = np.minimum(st_min, np.asarray(s["state_min"], dtype=np.float64))
        st_max = np.maximum(st_max, np.asarray(s["state_max"], dtype=np.float64))
        included.append(suite)

    if act_n == 0:
        return
    act_mean = act_sum / act_n
    act_std = np.sqrt(np.maximum(act_sq_sum / act_n - act_mean**2, 1e-12))
    st_mean = st_sum / st_n
    st_std = np.sqrt(np.maximum(st_sq_sum / st_n - st_mean**2, 1e-12))
    payload = {
        "suites": included,
        "num_frames": int(act_n),
        "action": {
            "mean": act_mean.tolist(),
            "std": act_std.tolist(),
            "min": act_min.tolist(),
            "max": act_max.tolist(),
        },
        "observation.state": {
            "mean": st_mean.tolist(),
            "std": st_std.tolist(),
            "min": st_min.tolist(),
            "max": st_max.tolist(),
        },
    }
    (out_dir / "global_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_stage_frames(
    raw_dir: Path,
    out_dir: Path,
    suites: list[str],
    *,
    image_size: tuple[int, int],
    jpeg_quality: int,
    num_cpu_workers: int,
    skip_existing: bool,
) -> None:
    info = json.loads((raw_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    chunks_size = int(info.get("chunks_size", 1000))
    episodes_raw = [
        json.loads(line)
        for line in (raw_dir / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_suite: dict[str, list[dict[str, Any]]] = {s: [] for s in ALL_LIBERO_SUITES}
    for ep in episodes_raw:
        task_text = clean_instruction(ep["tasks"][0])
        suite = LIBERO_TASK_TO_SUITE.get(task_text)
        if suite is None:
            raise KeyError(f"Unrecognized LIBERO task text: {task_text!r}")
        by_suite[suite].append({"episode_index": int(ep["episode_index"]), "task": task_text})

    for suite in suites:
        suite_out = out_dir / suite_dir_name(suite)
        meta_pt = suite_out / "episodes_meta.pt"
        lmdb_dir = suite_out / "frames.lmdb"
        if skip_existing and meta_pt.is_file() and (lmdb_dir / "data.mdb").is_file():
            print(f"[frames] {suite}: already cached, skipping.", flush=True)
            continue

        suite_eps = by_suite[suite]
        (suite_out / "meta").mkdir(parents=True, exist_ok=True)
        with open(suite_out / "meta" / "tasks.jsonl", "w", encoding="utf-8") as f:
            for tid, t_str in enumerate(sorted({ep["task"] for ep in suite_eps})):
                f.write(json.dumps({"task_index": tid, "task": t_str}) + "\n")

        jobs = [
            (
                str(_find_episode_parquet(raw_dir, ep["episode_index"], chunks_size)),
                ep["episode_index"],
                ep["task"],
                int(image_size[0]),
                int(image_size[1]),
                int(jpeg_quality),
            )
            for ep in suite_eps
        ]
        if lmdb_dir.exists():
            shutil.rmtree(lmdb_dir)
        env = lmdb.open(str(lmdb_dir), map_size=16 * 1024**3, subdir=True, lock=False, meminit=False)

        ep_records, all_actions, all_states = [], [], []
        frame_cursor = 0
        with ProcessPoolExecutor(max_workers=max(1, num_cpu_workers)) as pool:
            for local_ep_id, res in enumerate(
                tqdm(pool.map(_process_one_parquet_worker, jobs, chunksize=4), total=len(jobs), desc=f"frames:{suite}")
            ):
                ep_len = int(res["length"])
                with env.begin(write=True) as txn:
                    for k in range(ep_len):
                        fid = frame_cursor + k
                        txn.put(f"v0/{fid:08d}".encode("ascii"), res["v0_jpegs"][k])
                        txn.put(f"v1/{fid:08d}".encode("ascii"), res["v1_jpegs"][k])
                ep_records.append(
                    {
                        "local_episode_id": local_ep_id,
                        "source_episode_index": res["source_episode_index"],
                        "suite": suite,
                        "task": res["task"],
                        "start_frame": frame_cursor,
                        "length": ep_len,
                    }
                )
                all_actions.append(res["actions"])
                all_states.append(res["states"])
                frame_cursor += ep_len
        env.sync()
        env.close()

        cat_actions = np.concatenate(all_actions, axis=0).astype(np.float32)
        cat_states = np.concatenate(all_states, axis=0).astype(np.float32)
        act64, st64 = cat_actions.astype(np.float64), cat_states.astype(np.float64)
        torch.save(
            {
                "suite": suite,
                "image_size": list(image_size),
                "num_episodes": len(ep_records),
                "num_frames": int(frame_cursor),
                "episodes": ep_records,
                "actions": torch.from_numpy(cat_actions),
                "states": torch.from_numpy(cat_states),
                "suite_stats": {
                    "num_frames": int(frame_cursor),
                    "act_sum": act64.sum(axis=0).tolist(),
                    "act_sq_sum": (act64**2).sum(axis=0).tolist(),
                    "act_min": act64.min(axis=0).tolist(),
                    "act_max": act64.max(axis=0).tolist(),
                    "state_sum": st64.sum(axis=0).tolist(),
                    "state_sq_sum": (st64**2).sum(axis=0).tolist(),
                    "state_min": st64.min(axis=0).tolist(),
                    "state_max": st64.max(axis=0).tolist(),
                },
            },
            meta_pt,
        )
        print(f"[frames] {suite}: {len(ep_records)} episodes, {frame_cursor} frames.", flush=True)

    _aggregate_global_stats(out_dir, ALL_LIBERO_SUITES)


def _normalize_vjepa_out(output) -> torch.Tensor:
    seq = output if torch.is_tensor(output) else (
        output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
    )
    if seq.ndim > 3:
        seq = seq.reshape(seq.shape[0], -1, seq.shape[-1])
    return seq.float()


def _aggregate_vjepa_norm(out_dir: Path, suites: Sequence[str]) -> None:
    total_tokens = 0
    channel_sum = np.zeros(1024, dtype=np.float64)
    total_sq_sum = 0.0
    included: list[str] = []
    for suite in suites:
        meta_file = out_dir / suite_dir_name(suite) / "vjepa_spatial_meta.json"
        if not meta_file.is_file():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if not meta.get("completed", False):
            continue
        total_tokens += int(meta["token_count"])
        channel_sum += np.asarray(meta["channel_sum"], dtype=np.float64)
        total_sq_sum += float(meta["total_sq_sum"])
        included.append(suite)
    if total_tokens == 0:
        return
    mean = channel_sum / float(total_tokens)
    centered_sq_sum = max(total_sq_sum - float(total_tokens) * float(np.sum(mean**2)), 1e-12)
    global_scale = math.sqrt(centered_sq_sum / float(total_tokens * 1024))
    (out_dir / "vjepa_spatial_norm.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "suites": included,
                "token_count": int(total_tokens),
                "mean": mean.tolist(),
                "global_scale": float(global_scale),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


@torch.no_grad()
def _run_stage_vjepa(
    out_dir: Path,
    suites: list[str],
    *,
    vjepa_model_name: str,
    vjepa_batch_clips: int,
    temporal_mode: str,
    prev_offset: int,
    rank: int,
    world_size: int,
    local_rank: int,
    skip_existing: bool,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 'vjepa' requires CUDA GPUs.")
    device = torch.device(f"cuda:{local_rank}")

    todo = []
    for suite in suites:
        s_out = out_dir / suite_dir_name(suite)
        meta_file = s_out / "vjepa_spatial_meta.json"
        if skip_existing and meta_file.is_file() and (s_out / "vjepa_spatial.fp16.bin").is_file():
            if json.loads(meta_file.read_text(encoding="utf-8")).get("completed", False):
                if rank == 0:
                    print(f"[vjepa] {suite}: already completed, skipping.", flush=True)
                continue
        todo.append(suite)

    if not todo:
        if rank == 0:
            _aggregate_vjepa_norm(out_dir, ALL_LIBERO_SUITES)
        return

    vjepa_model, _ = load_vjepa_model(vjepa_model_name)
    vjepa_model = vjepa_model.to(device=device, dtype=torch.float32).eval()
    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    num_tokens_total, feat_dim = 392, 1024
    bytes_per_frame = num_tokens_total * feat_dim * 2

    for suite in todo:
        s_out = out_dir / suite_dir_name(suite)
        ep_payload = torch.load(s_out / "episodes_meta.pt", map_location="cpu", weights_only=False)
        episodes = ep_payload["episodes"]
        num_frames = int(ep_payload["num_frames"])
        bin_file = s_out / "vjepa_spatial.fp16.bin"
        meta_file = s_out / "vjepa_spatial_meta.json"

        if rank == 0:
            fd0 = os.open(str(bin_file), os.O_CREAT | os.O_RDWR, 0o644)
            os.ftruncate(fd0, num_frames * bytes_per_frame)
            os.close(fd0)
        if world_size > 1:
            dist.barrier()

        lmdb_env = lmdb.open(str(s_out / "frames.lmdb"), readonly=True, lock=False, readahead=False, meminit=False)
        fd = os.open(str(bin_file), os.O_RDWR)
        local_ch_sum = torch.zeros(feat_dim, device=device, dtype=torch.float64)
        local_sq_sum = torch.zeros(1, device=device, dtype=torch.float64)
        local_tok_cnt = torch.zeros(1, device=device, dtype=torch.int64)

        my_eps = episodes[rank::world_size]
        it = tqdm(my_eps, desc=f"vjepa:{suite}") if rank == 0 else my_eps
        t0 = time.perf_counter()

        for ep in it:
            start_f, ep_len = int(ep["start_frame"]), int(ep["length"])
            v0_np = np.empty((ep_len, 224, 224, 3), dtype=np.uint8)
            v1_np = np.empty((ep_len, 224, 224, 3), dtype=np.uint8)
            with lmdb_env.begin(write=False) as txn:
                for k in range(ep_len):
                    fid = start_f + k
                    v0_np[k] = np.asarray(Image.open(io.BytesIO(txn.get(f"v0/{fid:08d}".encode("ascii")))), dtype=np.uint8)
                    v1_np[k] = np.asarray(Image.open(io.BytesIO(txn.get(f"v1/{fid:08d}".encode("ascii")))), dtype=np.uint8)

            per_view_feats = []
            for view_np in (v0_np, v1_np):
                x = torch.from_numpy(view_np).to(device=device, dtype=torch.float32)
                x = (x.permute(0, 3, 1, 2).contiguous() * (1.0 / 255.0) - mean_t) / std_t
                if temporal_mode == "single_frame":
                    clips = x.unsqueeze(2)
                else:
                    prev_idx = torch.clamp(torch.arange(ep_len, device=device) - int(prev_offset), min=0)
                    clips = torch.stack([x[prev_idx], x], dim=2)
                chunks = []
                for s in range(0, ep_len, vjepa_batch_clips):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = vjepa_model(clips[s : s + vjepa_batch_clips])
                    chunks.append(_normalize_vjepa_out(out))
                per_view_feats.append(torch.cat(chunks, dim=0))

            ep_spatial = torch.cat(per_view_feats, dim=1)
            ep_f64 = ep_spatial.to(dtype=torch.float64)
            local_ch_sum += ep_f64.sum(dim=(0, 1))
            local_sq_sum += ep_f64.pow(2).sum()
            local_tok_cnt += int(ep_spatial.shape[0] * ep_spatial.shape[1])

            raw_bytes = ep_spatial.to(dtype=torch.float16).cpu().numpy().tobytes()
            os.pwrite(fd, raw_bytes, start_f * bytes_per_frame)

        os.fsync(fd)
        os.close(fd)
        lmdb_env.close()

        if world_size > 1:
            dist.barrier()
            dist.all_reduce(local_ch_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_sq_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_tok_cnt, op=dist.ReduceOp.SUM)

        if rank == 0:
            meta_file.write_text(
                json.dumps(
                    {
                        "suite": suite,
                        "completed": True,
                        "vjepa_model": vjepa_model_name,
                        "temporal_mode": temporal_mode,
                        "prev_offset": int(prev_offset),
                        "num_frames": num_frames,
                        "num_tokens": num_tokens_total,
                        "dim": feat_dim,
                        "dtype": "float16",
                        "token_count": int(local_tok_cnt.item()),
                        "channel_sum": local_ch_sum.cpu().tolist(),
                        "total_sq_sum": float(local_sq_sum.item()),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        if world_size > 1:
            dist.barrier()

    if rank == 0:
        _aggregate_vjepa_norm(out_dir, ALL_LIBERO_SUITES)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare cached LIBERO dataset for SG-VLA training")
    p.add_argument("--raw-dir", type=Path, default=Path("data/libero_raw"))
    p.add_argument("--download", action="store_true", help="Download raw LeRobot LIBERO dataset from Hugging Face")
    p.add_argument("--hf-repo-id", default="physical-intelligence/libero")
    p.add_argument("--out-dir", type=Path, default=Path("data/libero_cached"))
    p.add_argument("--suites", nargs="+", default=list(ALL_LIBERO_SUITES), choices=list(ALL_LIBERO_SUITES))
    p.add_argument("--stages", nargs="+", default=["frames", "vjepa"], choices=["frames", "vjepa"])
    p.add_argument("--vjepa-model", default=DEFAULT_VJEPA_MODEL)
    p.add_argument("--vjepa-batch-clips", type=int, default=64)
    p.add_argument("--vjepa-temporal-mode", choices=["prev_or_self", "single_frame"], default="prev_or_self")
    p.add_argument("--vjepa-prev-offset", type=int, default=1)
    p.add_argument("--image-size", type=int, nargs=2, default=[224, 224])
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--num-cpu-workers", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))

    try:
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            if args.download and not (args.raw_dir / "meta" / "episodes.jsonl").is_file():
                from huggingface_hub import snapshot_download

                args.raw_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(repo_id=args.hf_repo_id, repo_type="dataset", local_dir=str(args.raw_dir))
            if "frames" in args.stages:
                _run_stage_frames(
                    raw_dir=args.raw_dir,
                    out_dir=args.out_dir,
                    suites=list(args.suites),
                    image_size=(int(args.image_size[0]), int(args.image_size[1])),
                    jpeg_quality=int(args.jpeg_quality),
                    num_cpu_workers=int(args.num_cpu_workers),
                    skip_existing=not args.overwrite,
                )
        if world_size > 1:
            dist.barrier()
        if "vjepa" in args.stages:
            _run_stage_vjepa(
                out_dir=args.out_dir,
                suites=list(args.suites),
                vjepa_model_name=args.vjepa_model,
                vjepa_batch_clips=int(args.vjepa_batch_clips),
                temporal_mode=args.vjepa_temporal_mode,
                prev_offset=int(args.vjepa_prev_offset),
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
                skip_existing=not args.overwrite,
            )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
