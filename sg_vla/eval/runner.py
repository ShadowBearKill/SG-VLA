"""Core SG-VLA policy runner and episode rollout engine for LIBERO & LIBERO-Plus."""

from __future__ import annotations

import argparse
from collections import deque
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import imageio
import numpy as np
from PIL import Image
import torch

if not hasattr(np, "float_"):
    np.float_ = np.float64

from sg_vla.config import DEFAULT_VJEPA_MODEL
from sg_vla.data.libero_dataset import clean_instruction
from sg_vla.eval.prompt_mapping import DEFAULT_PROMPT_MAP, resolve_training_prompt
from sg_vla.models import load_sg_vla_checkpoint
from sg_vla.models.vjepa_hub import load_vjepa_model

LIBERO_RENDER_RES = 256
DATE_TIME = time.strftime("%Y%m%d_%H%M%S")
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
    "libero_90": 700,
}


# ---------------------------------------------------------------------------
# Frozen V-JEPA 2.1 anchor extraction
# ---------------------------------------------------------------------------


def load_vjepa_encoder(model_name: str, device: str) -> torch.nn.Module:
    model, _ = load_vjepa_model(model_name)
    return model.to(device=device, dtype=torch.float32).eval()


def _normalize_vjepa_output(output) -> torch.Tensor:
    seq = output if torch.is_tensor(output) else (
        output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
    )
    if seq.ndim > 3:
        seq = seq.reshape(seq.shape[0], -1, seq.shape[-1])
    return seq.float()


@torch.no_grad()
def extract_anchor_vjepa(
    views: list[torch.Tensor],
    vjepa_model: torch.nn.Module,
    num_spatial_per_view: int,
    device: str,
    dtype: torch.dtype,
    *,
    prev_views: list[torch.Tensor] | None = None,
    temporal_mode: str = "prev_or_self",
) -> torch.Tensor:
    """Extract batched multi-view V-JEPA 2.1 spatial features ``[B, V*N_s, 1024]``."""
    mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    batch_size = int(views[0].shape[0])
    num_views = len(views)

    cur_chunks, prev_chunks = [], []
    for i, view in enumerate(views):
        x_cur = (view.to(device=device, dtype=torch.float32) * 0.5 + 0.5 - mean) / std
        cur_chunks.append(x_cur)
        if temporal_mode != "single_frame":
            x_prev = (
                (prev_views[i].to(device=device, dtype=torch.float32) * 0.5 + 0.5 - mean) / std
                if prev_views is not None
                else x_cur
            )
            prev_chunks.append(x_prev)

    x_cur_all = torch.cat(cur_chunks, dim=0)  # [V*B, 3, H, W]
    if temporal_mode == "single_frame":
        video_input = x_cur_all.unsqueeze(2)
    else:
        video_input = torch.stack([torch.cat(prev_chunks, dim=0), x_cur_all], dim=2)  # [V*B, 3, 2, H, W]

    with torch.inference_mode():
        use_amp = (x_cur_all.device.type == "cuda" and dtype != torch.float32) or (
            x_cur_all.device.type == "cpu" and dtype == torch.bfloat16
        )
        with torch.autocast(device_type=x_cur_all.device.type, dtype=dtype, enabled=use_amp):
            out = vjepa_model(video_input)

    seq_all = _normalize_vjepa_output(out).detach()
    if seq_all.shape[1] != num_spatial_per_view:
        raise ValueError(f"V-JEPA spatial token mismatch: expected {num_spatial_per_view}, got {seq_all.shape[1]}")
    return (
        seq_all.view(num_views, batch_size, num_spatial_per_view, seq_all.shape[-1])
        .transpose(0, 1)
        .reshape(batch_size, num_views * num_spatial_per_view, seq_all.shape[-1])
        .contiguous()
    )


# ---------------------------------------------------------------------------
# Observation, proprio, and action transforms
# ---------------------------------------------------------------------------


def _center_crop_resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    pil = Image.fromarray(img)
    sw, sh = pil.size
    scale = max(w / sw, h / sh)
    resized = pil.resize((round(sw * scale), round(sh * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left, top = max((rw - w) // 2, 0), max((rh - h) // 2, 0)
    return np.asarray(resized.crop((left, top, left + w, top + h)), dtype=np.uint8)


def extract_obs(obs: dict) -> dict[str, np.ndarray]:
    """Extract LIBERO camera views with standard 180-degree rotation."""
    return {
        "image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    }


def resize_obs_views(obs_dict: dict[str, np.ndarray], per_view_size: tuple[int, int]) -> dict[str, np.ndarray]:
    h, w = int(per_view_size[0]), int(per_view_size[1])
    out: dict[str, np.ndarray] = {}
    for key in ("image", "wrist_image"):
        img = obs_dict[key]
        out[key] = _center_crop_resize(img, h, w) if (img.shape[0] != h or img.shape[1] != w) else img
    return out


def obs_batch_to_model_input(
    obs_dicts: list[dict[str, np.ndarray]],
    per_view_size: tuple[int, int],
    device: str,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    h, w = int(per_view_size[0]), int(per_view_size[1])
    views: list[torch.Tensor] = []
    for key in ("image", "wrist_image"):
        imgs = [
            _center_crop_resize(d[key], h, w) if (d[key].shape[0] != h or d[key].shape[1] != w) else d[key]
            for d in obs_dicts
        ]
        x = torch.from_numpy(np.stack(imgs, axis=0)).to(device=device, dtype=dtype).permute(0, 3, 1, 2).contiguous()
        views.append(x * (2.0 / 255.0) - 1.0)
    return views


def _quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32).reshape(-1)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(max(1.0 - w * w, 0.0)))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * np.float32(2.0 * math.acos(w) / den)).astype(np.float32)


def extract_proprio_np(obs: dict, proprio_dim: int) -> np.ndarray | None:
    if proprio_dim <= 0:
        return None
    if "observation.state" in obs:
        return np.asarray(obs["observation.state"], dtype=np.float32).reshape(-1)
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)
    eef_aa = _quat_to_axisangle(obs["robot0_eef_quat"])
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
    if gripper.shape[0] == 1 and proprio_dim == 8:
        gripper = np.repeat(gripper, 2)
    return np.concatenate([eef_pos, eef_aa, gripper], axis=0).astype(np.float32, copy=False)


def build_proprio_normalizer(meta_cfg: dict[str, Any]) -> dict[str, Any] | None:
    embedded = (meta_cfg.get("checkpoint_normalization") or {}).get("proprio")
    if embedded is None or not bool(meta_cfg.get("use_proprio", True)):
        return None
    return {
        "mode": str(embedded["mode"]).lower(),
        "center": torch.as_tensor(embedded["center"], dtype=torch.float32),
        "scale": torch.as_tensor(embedded["scale"], dtype=torch.float32),
        "clip": float(embedded.get("clip", 5.0)),
    }


def normalize_proprio(proprio: torch.Tensor, normalizer: dict[str, Any] | None) -> torch.Tensor:
    if normalizer is None:
        return proprio
    center = normalizer["center"].to(device=proprio.device, dtype=torch.float32)
    scale = normalizer["scale"].to(device=proprio.device, dtype=torch.float32)
    x = proprio.float()
    if normalizer["mode"] == "z-score":
        out = (x - center) / (scale + 1e-8)
    else:
        rng = scale - center
        valid = rng >= 1e-4
        safe_rng = torch.where(valid, rng, torch.full_like(rng, 2.0))
        out = torch.where(valid, (x - center) * (2.0 / safe_rng) - 1.0, x - center)
    return torch.clamp(out, -normalizer["clip"], normalizer["clip"]).to(dtype=proprio.dtype)


def build_action_denormalizer(meta_cfg: dict[str, Any], clip_norm: float | None = 5.0):
    embedded = (meta_cfg.get("checkpoint_normalization") or {}).get("action")
    if embedded is None:
        raise KeyError("Checkpoint is missing `checkpoint_normalization.action` statistics.")
    mode = str(embedded["mode"]).lower()
    center = np.asarray(embedded["center"], dtype=np.float32)
    scale = np.asarray(embedded["scale"], dtype=np.float32)
    if mode == "z-score":
        affine_scale = 1.0 / (scale + 1e-8)
        affine_offset = -center / (scale + 1e-8)
    else:
        rng = scale - center
        ignore = rng < 1e-4
        safe_rng = np.where(ignore, 2.0, rng)
        affine_scale = 2.0 / safe_rng
        affine_offset = np.where(ignore, -center, -1.0 - affine_scale * center)

    def _denormalize(action_norm: np.ndarray) -> np.ndarray:
        if clip_norm is not None:
            action_norm = np.clip(action_norm, -float(clip_norm), float(clip_norm))
        return (action_norm - affine_offset) / affine_scale

    return _denormalize


def apply_gripper_transform(actions: np.ndarray, *, binarize: bool = True, threshold: float = 0.5) -> np.ndarray:
    """Map canonical gripper (1=open, 0=close) to LIBERO env convention (-1=open, +1=close)."""
    out = actions.copy()
    g_open = out[:, -1].copy()
    out[:, -1] = np.where(g_open > threshold, -1.0, 1.0) if binarize else (1.0 - 2.0 * g_open)
    return out


# ---------------------------------------------------------------------------
# Batched SG-VLA inference & persistent runtime
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_action_chunk_batch(
    model,
    views: list[torch.Tensor],
    anchor_vjepa_spatial: torch.Tensor,
    proprio: torch.Tensor | None,
    task_texts: list[str],
    *,
    num_inference_steps: int,
    seed: int | None,
    dtype: torch.dtype,
) -> np.ndarray:
    """Predict normalized action chunks ``[B, horizon, 7]`` with batch-1 deterministic seeding."""
    batch_size = int(views[0].shape[0])
    dev = views[0].device
    autocast_enabled = dev.type != "cpu" and dtype in (torch.float16, torch.bfloat16)

    generator = None
    initial_noise = None
    if seed is not None:
        generator = torch.Generator(device=dev).manual_seed(int(seed))
        if batch_size > 1:
            noise_dtype = dtype if autocast_enabled else model.action_in.weight.dtype
            horizon = int(model.future_blocks) * int(model.action_per_frame)
            noise_one = torch.randn((1, horizon, int(model.action_dim)), device=dev, dtype=noise_dtype, generator=generator)
            initial_noise = noise_one.expand(batch_size, -1, -1).contiguous()

    with torch.autocast(device_type="cuda" if dev.type != "cpu" else "cpu", dtype=dtype, enabled=autocast_enabled):
        action = model.infer_action(
            input_pixels=views,
            anchor_vjepa_spatial=anchor_vjepa_spatial,
            task_texts=task_texts,
            proprio=proprio,
            num_inference_steps=num_inference_steps,
            generator=generator,
            initial_noise=initial_noise,
        )
    return action.cpu().float().numpy()


def _maybe_compile_vjepa(vjepa_model: torch.nn.Module, args: argparse.Namespace, device: str) -> torch.nn.Module:
    if args.no_compile or not str(device).startswith("cuda"):
        return vjepa_model
    use_dynamic = int(getattr(args, "max_batch_size", 1) or 1) > 1
    if importlib.util.find_spec("setuptools") is None and hasattr(
        torch._dynamo.config, "enable_cpp_symbolic_shape_guards"
    ):
        torch._dynamo.config.enable_cpp_symbolic_shape_guards = False
    if use_dynamic and hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 16)
    return torch.compile(
        vjepa_model,
        fullgraph=False,
        dynamic=(None if use_dynamic else False),
        options={"triton.cudagraphs": False},
    )


def create_persistent_runtime(args: argparse.Namespace) -> dict[str, Any]:
    """Load GPU-resident SG-VLA policy and frozen V-JEPA 2.1 encoder once per GPU worker."""
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    model, model_cfg, meta_cfg = load_sg_vla_checkpoint(
        args.ckpt,
        device=device,
        dtype=dtype,
        qwen_dir_override=args.qwen_dir,
        dino_dir_override=args.dino_dir,
    )
    vjepa_model = _maybe_compile_vjepa(load_vjepa_encoder(args.vjepa_model, device), args, device)
    per_view_size = tuple(model_cfg.per_view_image_size)
    patch_size = int(model_cfg.image_patch_size)
    num_spatial_per_view = (per_view_size[0] // patch_size) * (per_view_size[1] // patch_size)

    return {
        "device": device,
        "dtype": dtype,
        "model": model,
        "model_cfg": model_cfg,
        "meta_cfg": meta_cfg,
        "vjepa_model": vjepa_model,
        "denormalize": build_action_denormalizer(meta_cfg, clip_norm=5.0),
        "proprio_normalizer": build_proprio_normalizer(meta_cfg),
        "per_view_size": per_view_size,
        "num_spatial_per_view": num_spatial_per_view,
        "replan_steps": int(args.replan_steps),
        "vjepa_temporal_mode": str(meta_cfg.get("eval_vjepa_anchor_temporal_mode", "prev_or_self")).lower(),
        "vjepa_prev_offset": int(meta_cfg.get("eval_vjepa_anchor_prev_offset", 1)),
        "suite_cache": {},
    }


@torch.no_grad()
def predict_persistent_action_batch(runtime: dict[str, Any], args: argparse.Namespace, requests: list[dict]) -> list[np.ndarray]:
    if not requests:
        return []
    device, dtype = runtime["device"], runtime["dtype"]
    proprio_dim = int(runtime["model"].proprio_dim)
    use_prev = runtime["vjepa_temporal_mode"] == "prev_or_self"

    texts = [clean_instruction(req["task_description"]) for req in requests]
    cur_obs = [req["obs_views"] for req in requests]
    prev_obs = [(req.get("prev_views") or req["obs_views"]) for req in requests] if use_prev else None

    views = obs_batch_to_model_input(cur_obs, runtime["per_view_size"], device, dtype)
    prev_views = obs_batch_to_model_input(prev_obs, runtime["per_view_size"], device, dtype) if prev_obs is not None else None

    proprio = None
    if proprio_dim > 0:
        p_raw = torch.from_numpy(np.stack([req["proprio_raw"] for req in requests], axis=0)).to(device=device, dtype=dtype)
        proprio = normalize_proprio(p_raw, runtime["proprio_normalizer"])

    anchor_vjepa = extract_anchor_vjepa(
        views,
        runtime["vjepa_model"],
        runtime["num_spatial_per_view"],
        device,
        dtype,
        prev_views=prev_views,
        temporal_mode=runtime["vjepa_temporal_mode"],
    )
    chunks_norm = predict_action_chunk_batch(
        runtime["model"],
        views,
        anchor_vjepa,
        proprio,
        texts,
        num_inference_steps=int(args.num_inference_steps),
        seed=args.seed,
        dtype=dtype,
    )
    denormalize = runtime["denormalize"]
    return [apply_gripper_transform(denormalize(chunks_norm[i])) for i in range(len(requests))]


# ---------------------------------------------------------------------------
# LIBERO environment rollout & resumable task runner
# ---------------------------------------------------------------------------


def make_env(task, retries: int = 5):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    for attempt in range(retries):
        try:
            return OffScreenRenderEnv(
                bddl_file_name=str(bddl),
                camera_heights=LIBERO_RENDER_RES,
                camera_widths=LIBERO_RENDER_RES,
            )
        except Exception as exc:
            print(f"Env creation attempt {attempt + 1}/{retries} failed: {exc}", flush=True)
            time.sleep(3)
    raise RuntimeError(f"Failed to create LIBERO env after {retries} attempts")


def save_video(frames: list[dict[str, np.ndarray]], path: Path, fps: int = 15) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=fps)
    for f in frames:
        row = np.concatenate([f["image"], f["wrist_image"]], axis=1)
        writer.append_data(row.astype(np.uint8))
    writer.close()


def _load_existing_outcomes(suite_dir: Path, task_id: int) -> dict[int, bool]:
    parts_dir = suite_dir / "_parts"
    files = sorted(parts_dir.glob("*_results.json")) if parts_dir.exists() else []
    outcomes: dict[int, bool] = {}
    for fp in files:
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(payload.get("task_id", -1)) != int(task_id):
            continue
        for ep in payload.get("failure_episodes", []):
            outcomes[int(ep)] = False
        for ep in payload.get("success_episodes", []):
            outcomes[int(ep)] = True
    return outcomes


def run_persistent_task(
    runtime: dict[str, Any],
    args: argparse.Namespace,
    suite_name: str,
    task_id: int,
    result_tag: str,
    *,
    action_client,
    video_executor=None,
) -> dict[str, Any]:
    from libero.libero import benchmark

    cache = runtime["suite_cache"]
    if suite_name not in cache:
        cache[suite_name] = benchmark.get_benchmark_dict()[suite_name]()
    task_suite = cache[suite_name]

    suite_dir = Path(args.out_dir) / f"{suite_name}_task{task_id}" / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    video_dir = suite_dir / "videos"
    save_video_mode = str(args.save_video_mode).lower()
    if save_video_mode != "none":
        video_dir.mkdir(parents=True, exist_ok=True)

    existing = _load_existing_outcomes(suite_dir, task_id) if args.resume else {}
    requested = [ep for ep in range(int(args.num_trials)) if ep not in existing]
    if not requested:
        return {"skipped": True, "successes": 0, "total_episodes": 0}

    task = task_suite.get_task(task_id)
    task_description = resolve_training_prompt(task.language, task_name=task.name, mapping_path=args.prompt_map)
    init_states = task_suite.get_task_init_states(task_id)
    while len(init_states) < int(args.num_trials):
        init_states = np.concatenate([init_states, init_states], axis=0)

    per_view_size = runtime["per_view_size"]
    replan_steps = runtime["replan_steps"]
    temporal_mode = runtime["vjepa_temporal_mode"]
    prev_offset = runtime["vjepa_prev_offset"]
    proprio_dim = int(runtime["proprio_dim"])
    max_steps = SUITE_MAX_STEPS[suite_name]
    record_frames = save_video_mode != "none"

    env = make_env(task)
    result: dict[str, Any] = {
        "task_suite": suite_name,
        "task_id": int(task_id),
        "task_description": task_description,
        "successes": 0,
        "total_episodes": len(requested),
        "episode_indices": requested,
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0.0,
    }
    t0 = time.time()

    try:
        for trial_idx in requested:
            env.reset()
            obs = env.set_init_state(init_states[trial_idx])
            replay_frames: list[dict[str, np.ndarray]] = []
            obs_history: deque = deque(maxlen=max(prev_offset, 1) + 1)
            pending: list[list[float]] = []
            done = False
            t = 0

            while t < max_steps + int(args.num_steps_wait):
                if t < int(args.num_steps_wait):
                    obs, _, done, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    t += 1
                    continue

                need_obs = record_frames or (not pending) or (temporal_mode == "prev_or_self")
                obs_dict = extract_obs(obs) if need_obs else None
                if record_frames and obs_dict is not None:
                    replay_frames.append(obs_dict)

                if not pending:
                    assert obs_dict is not None
                    cur_views = resize_obs_views(obs_dict, per_view_size)
                    obs_history.append(cur_views)
                    prev_views = (
                        resize_obs_views(obs_history[-1 - prev_offset], per_view_size)
                        if (temporal_mode == "prev_or_self" and len(obs_history) > prev_offset)
                        else None
                    )
                    physical = action_client.predict(
                        task_description=task_description,
                        obs_views=cur_views,
                        prev_views=prev_views,
                        proprio_raw=extract_proprio_np(obs, proprio_dim),
                    )
                    pending = physical[:replan_steps].tolist()
                elif temporal_mode == "prev_or_self" and obs_dict is not None:
                    obs_history.append(obs_dict)

                obs, _, done, _ = env.step(pending.pop(0))
                t += 1
                if done:
                    break

            if done:
                result["successes"] += 1
                result["success_episodes"].append(trial_idx)
            else:
                result["failure_episodes"].append(trial_idx)

            if (save_video_mode == "all" or (save_video_mode == "fail" and not done)) and replay_frames:
                tag = re.sub(r"[^a-z0-9]+", "_", task_description.lower())[:40]
                vpath = video_dir / f"{DATE_TIME}--task{task_id}--trial{trial_idx}--{tag}--{'succ' if done else 'fail'}.mp4"
                if video_executor is not None:
                    video_executor.submit(save_video, replay_frames, vpath)
                else:
                    save_video(replay_frames, vpath)
    finally:
        env.close()

    if video_executor is not None:
        video_executor.flush()

    result["duration"] = time.time() - t0
    result["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

    parts_dir = suite_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    final_path = parts_dir / f"{result_tag}_results.json"
    tmp_path = parts_dir / f".{result_tag}_results.json.tmp"
    tmp_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp_path, final_path)
    return result


def build_runner_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SG-VLA LIBERO evaluation runner")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--qwen-dir", type=Path, default=None)
    p.add_argument("--dino-dir", type=Path, default=None)
    p.add_argument("--vjepa-model", default=DEFAULT_VJEPA_MODEL)
    p.add_argument("--prompt-map", type=Path, default=DEFAULT_PROMPT_MAP)
    p.add_argument("--num-trials", type=int, default=50)
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--replan-steps", type=int, default=10)
    p.add_argument("--num-steps-wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--save-video-mode", choices=("none", "fail", "all"), default="none")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p
