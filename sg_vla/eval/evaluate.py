#!/usr/bin/env python3
"""Evaluate SG-VLA on LIBERO (2,000 eps) and LIBERO-Plus (full or 4D-stratified 20% = 2,006 eps)."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import uuid

from sg_vla.config import ALL_LIBERO_SUITES, DEFAULT_VJEPA_MODEL

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"


def _source_dir(backend: str) -> Path:
    return THIRD_PARTY / ("LIBERO" if backend == "libero" else "LIBERO-plus")


def _prepare_libero_env(backend: str) -> dict[str, str]:
    import yaml

    source = _source_dir(backend).resolve()
    pkg = source / "libero" / "libero"
    if not (pkg / "benchmark" / "__init__.py").is_file():
        raise SystemExit(
            f"Missing {backend} simulator checkout at {source}. Run `python scripts/setup_simulators.py all` first."
        )
    cfg_dir = THIRD_PARTY / ".libero_config" / backend
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "benchmark_root": str(pkg),
        "bddl_files": str(pkg / "bddl_files"),
        "init_states": str(pkg / "init_files"),
        "datasets": str(source / "libero" / "datasets"),
        "assets": str(pkg / "assets"),
    }
    tmp = cfg_dir / f".config.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.yaml"
    tmp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    tmp.replace(cfg_dir / "config.yaml")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), str(ROOT), env.get("PYTHONPATH", ""))))
    env["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    env["SGVLA_LIBERO_BACKEND"] = backend
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("MUJOCO_GL", "egl")
    return env


def _largest_remainder_alloc(counts: dict, target_sum: int, tie_bias: dict | None = None) -> dict:
    total = sum(counts.values())
    if target_sum <= 0 or total == 0:
        return {k: 0 for k in counts}
    if target_sum >= total:
        return dict(counts)
    exact = {k: counts[k] * target_sum / total for k in counts}
    floors = {k: int(exact[k]) for k in counts}
    rem = target_sum - sum(floors.values())
    order = sorted(
        counts.keys(),
        key=lambda k: (-(exact[k] - floors[k] + (0.0 if tie_bias is None else tie_bias.get(k, 0.0))), str(k)),
    )
    for k in order[:rem]:
        floors[k] += 1
    return floors


def _stratified_libero_plus_sample(
    classification: dict, orig_task_map: dict | None, sample_size: int, sample_seed: int
) -> tuple[list[tuple[str, int]], dict]:
    """4D controlled hierarchical stratified sampling over (suite, category, difficulty, base_task)."""
    records = []
    for suite in ALL_LIBERO_SUITES:
        sorted_bases = (
            sorted(enumerate(orig_task_map[suite]), key=lambda x: -len(x[1]))
            if orig_task_map and suite in orig_task_map
            else []
        )
        for item in classification[suite]:
            nm = item["name"]
            b_idx = next((idx for idx, b_nm in sorted_bases if nm == b_nm or nm.startswith(b_nm + "_")), 0)
            diff = -1 if item.get("difficulty_level") is None else int(item["difficulty_level"])
            records.append(
                {"suite": suite, "task_id": int(item["id"]) - 1, "category": item["category"], "difficulty": diff, "base_task": b_idx}
            )

    total_n = len(records)
    size = min(sample_size, total_n)
    suite_quotas = _largest_remainder_alloc({s: sum(1 for r in records if r["suite"] == s) for s in ALL_LIBERO_SUITES}, size)

    cat_bal: Counter = Counter()
    sc_quotas = {}
    for s in ALL_LIBERO_SUITES:
        s_recs = [r for r in records if r["suite"] == s]
        c_counts = Counter(r["category"] for r in s_recs)
        c_alloc = _largest_remainder_alloc(c_counts, suite_quotas[s], tie_bias={c: 1e-3 * cat_bal[c] for c in c_counts})
        for c, cnt in c_counts.items():
            cat_bal[c] += (cnt * suite_quotas[s] / len(s_recs)) - c_alloc[c]
            sc_quotas[(s, c)] = c_alloc[c]

    diff_bal: Counter = Counter()
    scd_quotas = {}
    for (s, c), q_sc in sorted(sc_quotas.items()):
        sc_recs = [r for r in records if r["suite"] == s and r["category"] == c]
        d_counts = Counter(r["difficulty"] for r in sc_recs)
        d_alloc = _largest_remainder_alloc(d_counts, q_sc, tie_bias={d: 1e-3 * diff_bal[d] for d in d_counts})
        for d, cnt in d_counts.items():
            diff_bal[d] += (cnt * q_sc / len(sc_recs)) - d_alloc[d]
            scd_quotas[(s, c, d)] = d_alloc[d]

    scb_bal: Counter = Counter()
    sb_bal: Counter = Counter()
    chosen = []
    for (s, c, d), q_scd in sorted(scd_quotas.items()):
        if q_scd <= 0:
            continue
        scd_recs = [r for r in records if r["suite"] == s and r["category"] == c and r["difficulty"] == d]
        b_counts = Counter(r["base_task"] for r in scd_recs)
        rng_tie = random.Random(int.from_bytes(hashlib.sha256(f"tie:{sample_seed}:{s}:{c}:{d}".encode()).digest()[:8], "big"))
        bias = {b: 0.35 * scb_bal[(s, c, b)] + 0.15 * sb_bal[(s, b)] + rng_tie.uniform(-1e-6, 1e-6) for b in b_counts}
        b_alloc = _largest_remainder_alloc(b_counts, q_scd, tie_bias=bias)
        for b, cnt in b_counts.items():
            exact_b = cnt * q_scd / len(scd_recs)
            scb_bal[(s, c, b)] += exact_b - b_alloc[b]
            sb_bal[(s, b)] += exact_b - b_alloc[b]
            if b_alloc[b] > 0:
                leaf = [r for r in scd_recs if r["base_task"] == b]
                rng_leaf = random.Random(int.from_bytes(hashlib.sha256(f"leaf:{sample_seed}:{s}:{c}:{d}:{b}".encode()).digest()[:8], "big"))
                chosen.extend(rng_leaf.sample(leaf, b_alloc[b]))

    chosen.sort(key=lambda r: (ALL_LIBERO_SUITES.index(r["suite"]), r["task_id"]))
    return [(r["suite"], r["task_id"]) for r in chosen], {
        "method": "4d_controlled_hierarchical_largest_remainder",
        "population_total": total_n,
        "sample_total": len(chosen),
        "sample_seed": sample_seed,
    }


def _read_libero_task_map(path: Path) -> dict:
    node = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "libero_task_map" for t in n.targets)
    )
    return ast.literal_eval(node.value)


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate SG-VLA on LIBERO / LIBERO-Plus")
    p.add_argument("--backend", choices=("libero", "libero-plus"), default="libero")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--gpu-ids", default="0,1,2,3")
    p.add_argument("--qwen-dir", type=Path, default=None)
    p.add_argument("--dino-dir", type=Path, default=None)
    p.add_argument("--vjepa-model", default=DEFAULT_VJEPA_MODEL)
    p.add_argument("--num-trials", type=int, default=None, help="Episodes per task (default: 50 for libero, 1 for libero-plus)")
    p.add_argument("--num-inference-steps", type=int, default=10)
    p.add_argument("--replan-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--all-tasks", action="store_true", help="Run all 40 LIBERO tasks or all 10,030 LIBERO-Plus tasks")
    p.add_argument("--sample-size", type=int, default=2006, help="LIBERO-Plus 4D stratified sample size (default: 2006 = 20%%)")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="Quick 1-trial smoke check")
    p.add_argument("--max-tasks-per-gpu", type=int, default=12)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--batch-wait-ms", type=float, default=5.0)
    p.add_argument("--save-video-mode", choices=("none", "fail", "all"), default="none")
    p.add_argument("--schedule-order", choices=("lpt", "canonical"), default="lpt")
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()

    if args.num_trials is None:
        args.num_trials = 1 if (args.smoke or args.backend == "libero-plus") else 50
    elif args.smoke:
        args.num_trials = 1
    gpu_ids = [g.strip() for g in args.gpu_ids.split(",") if g.strip()]
    output = args.out_dir.resolve()
    checkpoint = args.ckpt.resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Missing checkpoint: {checkpoint}")

    sample_audit = None
    if args.backend == "libero":
        tasks = [(s, tid) for s in ALL_LIBERO_SUITES for tid in (range(1) if args.smoke else range(10))]
    else:
        plus_root = _source_dir("libero-plus")
        task_map = _read_libero_task_map(plus_root / "libero/libero/benchmark/libero_suite_task_map.py")
        all_plus = [(s, i) for s in ALL_LIBERO_SUITES for i in range(len(task_map[s]))]
        if args.smoke:
            tasks = [(s, 0) for s in ALL_LIBERO_SUITES]
        elif args.all_tasks or args.sample_size <= 0 or args.sample_size >= len(all_plus):
            tasks = all_plus
        else:
            cls = json.loads((plus_root / "libero/libero/benchmark/task_classification.json").read_text(encoding="utf-8"))
            orig_path = _source_dir("libero") / "libero/libero/benchmark/libero_suite_task_map.py"
            orig_map = _read_libero_task_map(orig_path) if orig_path.is_file() else None
            tasks, sample_audit = _stratified_libero_plus_sample(cls, orig_map, args.sample_size, args.sample_seed)

    def _task_outcomes(suite: str, tid: int) -> dict[int, bool]:
        out: dict[int, bool] = {}
        for fp in sorted((output / f"{suite}_task{tid}" / suite / "_parts").glob("*_results.json")):
            res = json.loads(fp.read_text(encoding="utf-8"))
            if int(res["task_id"]) != tid:
                continue
            for ep in res.get("success_episodes", []):
                out[int(ep)] = True
            for ep in res.get("failure_episodes", []):
                out[int(ep)] = False
        return {ep: ok for ep, ok in out.items() if 0 <= ep < args.num_trials}

    pending = [t for t in tasks if len(_task_outcomes(*t)) < args.num_trials]
    if args.schedule_order == "lpt":
        prio = {"libero_10": 0, "libero_object": 1, "libero_goal": 2, "libero_spatial": 3}
        pending = sorted(pending, key=lambda t: prio.get(t[0], 99))

    output.mkdir(parents=True, exist_ok=True)
    (output / "pending_tasks.csv").write_text("".join(f"{s},{tid}\n" for s, tid in pending), encoding="utf-8")

    exit_code = 0
    if pending:
        cmd = [
            sys.executable,
            "-m",
            "sg_vla.eval.persistent_worker",
            "--task-file",
            str(output / "pending_tasks.csv"),
            "--gpu-ids",
            ",".join(gpu_ids[: min(len(gpu_ids), len(pending))]),
            "--log-dir",
            str(output / "logs"),
            "--max-tasks-per-gpu",
            str(args.max_tasks_per_gpu),
            "--max-batch-size",
            str(args.max_batch_size),
            "--batch-wait-ms",
            str(args.batch_wait_ms),
            "--ckpt",
            str(checkpoint),
            "--out-dir",
            str(output),
            "--vjepa-model",
            args.vjepa_model,
            "--num-trials",
            str(args.num_trials),
            "--num-inference-steps",
            str(args.num_inference_steps),
            "--replan-steps",
            str(args.replan_steps),
            "--seed",
            str(args.seed),
            "--save-video-mode",
            args.save_video_mode,
            "--resume",
        ]
        if args.qwen_dir is not None:
            cmd += ["--qwen-dir", str(args.qwen_dir)]
        if args.dino_dir is not None:
            cmd += ["--dino-dir", str(args.dino_dir)]
        if args.no_compile:
            cmd.append("--no-compile")

        env = _prepare_libero_env(args.backend)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True)

        def _stop(*_):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)
        exit_code = proc.wait()

    records = []
    for suite, tid in tasks:
        outcomes = _task_outcomes(suite, tid)
        eps = len(outcomes)
        succ = sum(outcomes.values())
        records.append(
            {
                "suite": suite,
                "task_id": tid,
                "exit_code": 0 if eps == args.num_trials else (exit_code or 1),
                "successes": succ,
                "episodes": eps,
                "success_rate": succ / eps if eps else None,
            }
        )

    complete = exit_code == 0 and all(r["exit_code"] == 0 and r["episodes"] == args.num_trials for r in records)
    total_eps = sum(r["episodes"] for r in records)
    total_succ = sum(r["successes"] for r in records)

    by_suite = {}
    for s in ALL_LIBERO_SUITES:
        s_recs = [r for r in records if r["suite"] == s]
        se = sum(r["episodes"] for r in s_recs)
        ss = sum(r["successes"] for r in s_recs)
        if se > 0:
            by_suite[s] = {"tasks": len(s_recs), "episodes": se, "successes": ss, "success_rate": ss / se}

    summary = {
        "backend": args.backend,
        "sample_size": len(tasks),
        "episodes_per_task": args.num_trials,
        "seed": args.seed,
        "replan_steps": args.replan_steps,
        "num_inference_steps": args.num_inference_steps,
        "all_tasks_completed": complete,
        "total_successes": total_succ,
        "total_episodes": total_eps,
        "overall_success_rate": total_succ / total_eps if total_eps else None,
        "suites": by_suite,
        "results": records,
    }
    if args.backend == "libero-plus":
        cls = json.loads((_source_dir("libero-plus") / "libero/libero/benchmark/task_classification.json").read_text(encoding="utf-8"))
        cat_map = {(s, int(it["id"]) - 1): it["category"] for s, items in cls.items() for it in items}
        diff_map = {
            (s, int(it["id"]) - 1): ("-1" if it.get("difficulty_level") is None else str(int(it["difficulty_level"])))
            for s, items in cls.items()
            for it in items
        }
        cats: dict[str, dict] = {}
        diffs: dict[str, dict] = {}
        for r in records:
            key = (r["suite"], r["task_id"])
            st = cats.setdefault(cat_map[key], {"tasks": 0, "episodes": 0, "successes": 0})
            st["tasks"] += 1
            st["episodes"] += r["episodes"]
            st["successes"] += r["successes"]
            ds = diffs.setdefault(diff_map[key], {"tasks": 0, "episodes": 0, "successes": 0})
            ds["tasks"] += 1
            ds["episodes"] += r["episodes"]
            ds["successes"] += r["successes"]
        for st in cats.values():
            st["success_rate"] = st["successes"] / st["episodes"] if st["episodes"] else None
        for ds in diffs.values():
            ds["success_rate"] = ds["successes"] / ds["episodes"] if ds["episodes"] else None
        summary["categories"] = cats
        summary["difficulty_levels"] = dict(sorted(diffs.items(), key=lambda kv: int(kv[0])))
        rates = [v["success_rate"] for v in cats.values() if v["success_rate"] is not None]
        summary["seven_perturbation_macro_average"] = sum(rates) / 7 if len(rates) == 7 else None
        if sample_audit is not None:
            summary["sample_distribution"] = sample_audit

    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rate_pct = 100.0 * (summary["overall_success_rate"] or 0.0)
    print(f"[SG-VLA] {args.backend}: {rate_pct:.2f}% ({total_succ}/{total_eps}) -> {output / 'summary.json'}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
