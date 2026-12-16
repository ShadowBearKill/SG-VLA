"""Fast LMDB + FP16 V-JEPA cached LIBERO dataset for SG-VLA training."""

from __future__ import annotations

import html
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Optional, Sequence

import lmdb
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def suite_dir_name(suite: str) -> str:
    return f"{suite}_no_noops_lerobot"


def clean_instruction(text: str) -> str:
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(str(text or "")))
    return re.sub(r"\s+", " ", text).strip()


def decode_jpeg_to_neg1_pos1(buf: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(buf))
    arr = np.asarray(img, dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).to(dtype=torch.float32)
    return x * (2.0 / 255.0) - 1.0


class LiberoCachedDataset(Dataset):
    """High-throughput LIBERO dataset reading 224x224 LMDB frames and FP16 V-JEPA caches.

    Returns multi-view RGB tensors in ``[-1, 1]``, current-frame V-JEPA 2.1 spatial
    features ``[392, 1024]``, normalized 8-D proprio, normalized 32-step 7-DOF action
    chunk (with end-of-episode padding mask), and raw cleaned task instruction text.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        suites: Sequence[str],
        *,
        future_blocks: int = 16,
        action_per_frame: int = 2,
        action_norm_mode: str = "z-score",
        action_clip_norm: float = 5.0,
        proprio_norm_mode: str = "min/max",
        proprio_norm_clip: float = 5.0,
        sample_stride: int = 1,
        checkpoint_normalization_override: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.suites = tuple(str(s) for s in suites)
        if not self.suites:
            raise ValueError("`suites` must be non-empty.")

        self.future_blocks = int(future_blocks)
        self.action_per_frame = int(action_per_frame)
        self.action_horizon = self.future_blocks * self.action_per_frame
        self.action_norm_mode = str(action_norm_mode).lower()
        self.action_clip_norm = float(action_clip_norm)
        self.proprio_norm_mode = str(proprio_norm_mode).lower()
        self.proprio_norm_clip = float(proprio_norm_clip)
        self.sample_stride = max(int(sample_stride), 1)

        self.suite_payloads: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int, int]] = []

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

        vj_tok_n = 0
        vj_ch_sum = np.zeros(1024, dtype=np.float64)
        vj_sq_sum = 0.0

        for s_slot, suite in enumerate(self.suites):
            s_dir = self.dataset_root / suite_dir_name(suite)
            meta_pt = s_dir / "episodes_meta.pt"
            vj_meta_json = s_dir / "vjepa_spatial_meta.json"
            vj_bin = s_dir / "vjepa_spatial.fp16.bin"
            lmdb_dir = s_dir / "frames.lmdb"
            if not meta_pt.is_file():
                raise FileNotFoundError(
                    f"Missing {meta_pt}. Run `python -m sg_vla.data.prepare_libero` first."
                )
            if not vj_bin.is_file() or not vj_meta_json.is_file():
                raise FileNotFoundError(
                    f"Missing V-JEPA cache in {s_dir}. Run stage `vjepa` in `sg_vla.data.prepare_libero`."
                )

            ep_payload = torch.load(meta_pt, map_location="cpu", weights_only=False)
            vj_meta = json.loads(vj_meta_json.read_text(encoding="utf-8"))
            if not vj_meta.get("completed", False):
                raise RuntimeError(f"Incomplete V-JEPA cache for {suite}: {vj_meta_json}")

            s_stats = ep_payload["suite_stats"]
            n_f = int(s_stats["num_frames"])
            act_n += n_f
            act_sum += np.asarray(s_stats["act_sum"], dtype=np.float64)
            act_sq_sum += np.asarray(s_stats["act_sq_sum"], dtype=np.float64)
            act_min = np.minimum(act_min, np.asarray(s_stats["act_min"], dtype=np.float64))
            act_max = np.maximum(act_max, np.asarray(s_stats["act_max"], dtype=np.float64))

            st_n += n_f
            st_sum += np.asarray(s_stats["state_sum"], dtype=np.float64)
            st_sq_sum += np.asarray(s_stats["state_sq_sum"], dtype=np.float64)
            st_min = np.minimum(st_min, np.asarray(s_stats["state_min"], dtype=np.float64))
            st_max = np.maximum(st_max, np.asarray(s_stats["state_max"], dtype=np.float64))

            vj_tok_n += int(vj_meta["token_count"])
            vj_ch_sum += np.asarray(vj_meta["channel_sum"], dtype=np.float64)
            vj_sq_sum += float(vj_meta["total_sq_sum"])

            episodes = ep_payload["episodes"]
            for local_ep_idx, ep in enumerate(episodes):
                for t in range(0, int(ep["length"]), self.sample_stride):
                    self.samples.append((s_slot, local_ep_idx, t))

            self.suite_payloads.append(
                {
                    "suite": suite,
                    "lmdb_path": str(lmdb_dir),
                    "vjepa_bin_path": str(vj_bin),
                    "num_tokens": int(vj_meta["num_tokens"]),
                    "feat_dim": int(vj_meta["dim"]),
                    "episodes": episodes,
                    "actions": ep_payload["actions"].numpy(),
                    "states": ep_payload["states"].numpy(),
                }
            )

        if checkpoint_normalization_override is not None:
            self.checkpoint_normalization = checkpoint_normalization_override
        else:
            act_mean = act_sum / float(act_n)
            act_std = np.sqrt(np.maximum(act_sq_sum / float(act_n) - act_mean**2, 1e-12))
            st_mean = st_sum / float(st_n)
            st_std = np.sqrt(np.maximum(st_sq_sum / float(st_n) - st_mean**2, 1e-12))

            vj_mean = vj_ch_sum / float(vj_tok_n)
            vj_centered_sq = max(vj_sq_sum - float(vj_tok_n) * float(np.sum(vj_mean**2)), 1e-12)
            vj_global_scale = math.sqrt(vj_centered_sq / float(vj_tok_n * 1024))

            act_center, act_scale = (
                (act_mean.tolist(), act_std.tolist())
                if self.action_norm_mode == "z-score"
                else (act_min.tolist(), act_max.tolist())
            )
            prop_center, prop_scale = (
                (st_mean.tolist(), st_std.tolist())
                if self.proprio_norm_mode == "z-score"
                else (st_min.tolist(), st_max.tolist())
            )

            self.checkpoint_normalization = {
                "version": 1,
                "action": {
                    "mode": self.action_norm_mode,
                    "center": act_center,
                    "scale": act_scale,
                    "zscore_exclude_dims": [],
                },
                "proprio": {
                    "mode": self.proprio_norm_mode,
                    "center": prop_center,
                    "scale": prop_scale,
                    "clip": self.proprio_norm_clip,
                    "zscore_exclude_dims": [],
                },
                "dino_spatial": {
                    "enabled": True,
                    "mean": vj_mean.tolist(),
                    "global_scale": float(vj_global_scale),
                },
                "pixel": {"normalize_to_neg1_pos1": True},
            }

        act_info = self.checkpoint_normalization["action"]
        self._act_mode = str(act_info["mode"]).lower()
        self._act_center = np.asarray(act_info["center"], dtype=np.float32)
        self._act_scale = np.asarray(act_info["scale"], dtype=np.float32)

        prop_info = self.checkpoint_normalization["proprio"]
        self._prop_mode = str(prop_info["mode"]).lower()
        self._prop_center = np.asarray(prop_info["center"], dtype=np.float32)
        self._prop_scale = np.asarray(prop_info["scale"], dtype=np.float32)
        self._prop_clip = float(prop_info.get("clip", self.proprio_norm_clip))

        self._worker_pid: Optional[int] = None
        self._lmdb_envs: list[Optional[lmdb.Environment]] = []
        self._vjepa_fds: list[Optional[int]] = []

    def _ensure_worker_handles(self) -> None:
        pid = os.getpid()
        if self._worker_pid == pid and self._lmdb_envs and self._vjepa_fds:
            return
        self._close_handles()
        self._worker_pid = pid
        self._lmdb_envs = [
            lmdb.open(
                sp["lmdb_path"],
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=512,
            )
            for sp in self.suite_payloads
        ]
        self._vjepa_fds = [os.open(sp["vjepa_bin_path"], os.O_RDONLY) for sp in self.suite_payloads]

    def _close_handles(self) -> None:
        for env in getattr(self, "_lmdb_envs", []):
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
        for fd in getattr(self, "_vjepa_fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass
        self._lmdb_envs = []
        self._vjepa_fds = []

    def __del__(self):
        self._close_handles()

    def __len__(self) -> int:
        return len(self.samples)

    def _normalize_actions(self, raw_actions: np.ndarray) -> np.ndarray:
        if self._act_mode == "z-score":
            norm = (raw_actions - self._act_center) / (self._act_scale + 1e-8)
        else:
            input_min, input_max = self._act_center, self._act_scale
            input_range = input_max - input_min
            ignore_dim = input_range < 1e-4
            safe_range = np.where(ignore_dim, 2.0, input_range)
            affine_scale = 2.0 / safe_range
            affine_offset = np.where(ignore_dim, -input_min, -1.0 - affine_scale * input_min)
            norm = raw_actions * affine_scale + affine_offset
        return np.clip(norm, -self.action_clip_norm, self.action_clip_norm).astype(np.float32)

    def _normalize_proprio(self, raw_proprio: np.ndarray) -> np.ndarray:
        if self._prop_mode == "z-score":
            out = (raw_proprio - self._prop_center) / (self._prop_scale + 1e-8)
        else:
            input_min, input_max = self._prop_center, self._prop_scale
            input_range = input_max - input_min
            valid_range = input_range >= 1e-4
            safe_range = np.where(valid_range, input_range, 2.0)
            out = np.where(
                valid_range,
                (raw_proprio - input_min) * (2.0 / safe_range) - 1.0,
                raw_proprio - input_min,
            )
        return np.clip(out, -self._prop_clip, self._prop_clip).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._ensure_worker_handles()
        s_slot, local_ep_idx, t = self.samples[index]
        sp = self.suite_payloads[s_slot]
        ep = sp["episodes"][local_ep_idx]
        start_f = int(ep["start_frame"])
        ep_len = int(ep["length"])
        cur_global_f = start_f + t

        with self._lmdb_envs[s_slot].begin(write=False) as txn:
            b0 = txn.get(f"v0/{cur_global_f:08d}".encode("ascii"))
            b1 = txn.get(f"v1/{cur_global_f:08d}".encode("ascii"))
        view0 = decode_jpeg_to_neg1_pos1(b0)
        view1 = decode_jpeg_to_neg1_pos1(b1)

        proprio = torch.from_numpy(self._normalize_proprio(sp["states"][cur_global_f]))

        rel_act_idx = t + np.arange(self.action_horizon, dtype=np.int64)
        action_is_pad = rel_act_idx >= ep_len
        clamped_act_idx = np.minimum(rel_act_idx, ep_len - 1)
        raw_act_chunk = sp["actions"][start_f + clamped_act_idx].copy()
        if np.any(action_is_pad):
            raw_act_chunk[action_is_pad, :6] = 0.0
        actions = torch.from_numpy(self._normalize_actions(raw_act_chunk))

        num_tokens = sp["num_tokens"]
        feat_dim = sp["feat_dim"]
        bytes_per_frame = num_tokens * feat_dim * 2
        raw_bytes = os.pread(self._vjepa_fds[s_slot], bytes_per_frame, cur_global_f * bytes_per_frame)
        anchor_vjepa = torch.from_numpy(
            np.frombuffer(raw_bytes, dtype=np.float16).reshape(num_tokens, feat_dim).astype(np.float32, copy=True)
        )

        return {
            "view0": view0,
            "view1": view1,
            "anchor_vjepa_spatial": anchor_vjepa,
            "actions": actions,
            "proprio": proprio,
            "action_is_pad": torch.from_numpy(action_is_pad),
            "task_text": clean_instruction(ep["task"]),
        }


def collate_libero_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "views": [
            torch.stack([b["view0"] for b in batch], dim=0),
            torch.stack([b["view1"] for b in batch], dim=0),
        ],
        "anchor_vjepa_spatial": torch.stack([b["anchor_vjepa_spatial"] for b in batch], dim=0),
        "actions": torch.stack([b["actions"] for b in batch], dim=0),
        "proprio": torch.stack([b["proprio"] for b in batch], dim=0),
        "action_is_pad": torch.stack([b["action_is_pad"] for b in batch], dim=0),
        "task_texts": [b["task_text"] for b in batch],
    }


__all__ = [
    "LiberoCachedDataset",
    "clean_instruction",
    "collate_libero_batch",
    "decode_jpeg_to_neg1_pos1",
    "suite_dir_name",
]
