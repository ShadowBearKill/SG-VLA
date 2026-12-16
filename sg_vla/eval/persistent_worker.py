#!/usr/bin/env python3
"""Multi-GPU resident policy dispatcher with dynamic micro-batching and lean IPC."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

from tqdm import tqdm


def _read_tasks(path: Path) -> list[tuple[str, int]]:
    tasks: list[tuple[str, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            suite, tid = line.strip().split(",")
            tasks.append((suite, int(tid)))
    return tasks


class _ActionClient:
    def __init__(self, client_id: int, request_queue, connection, retry_interval_s: float):
        self.client_id = client_id
        self.request_queue = request_queue
        self.connection = connection
        self.retry_interval_s = retry_interval_s
        self.next_request_id = 0
        self.pending: dict[int, tuple[str, object]] = {}

    def predict(self, **request):
        req_id = self.next_request_id
        self.next_request_id += 1
        msg = ("request", self.client_id, req_id, request)
        self.request_queue.put(msg)
        retried = False
        while True:
            if req_id in self.pending:
                status, payload = self.pending.pop(req_id)
                if status != "ok":
                    raise RuntimeError(payload)
                return payload
            if not self.connection.poll(self.retry_interval_s):
                if not retried:
                    self.request_queue.put(msg)
                    retried = True
                continue
            try:
                status, resp_id, payload = self.connection.recv()
            except EOFError as exc:
                raise RuntimeError("Policy server disconnected before sending action chunk") from exc
            self.request_queue.put(("ack", self.client_id, resp_id))
            if resp_id >= req_id:
                self.pending[resp_id] = (status, payload)


class _TrackedVideoExecutor:
    def __init__(self, max_pending: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._sem = threading.BoundedSemaphore(max(int(max_pending), 1))
        self._futures = []

    def submit(self, fn, *args, **kwargs):
        self._futures = [f for f in self._futures if not f.done() or f.result() is not None]
        self._sem.acquire()

        def _run():
            try:
                return fn(*args, **kwargs)
            finally:
                self._sem.release()

        fut = self._executor.submit(_run)
        self._futures.append(fut)
        return fut

    def flush(self):
        first_exc = None
        for fut in self._futures:
            try:
                fut.result()
            except Exception as exc:
                first_exc = first_exc or exc
        self._futures.clear()
        if first_exc is not None:
            raise first_exc

    def close(self):
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True)


def _env_client(
    gpu: str,
    worker_id: int,
    client_id: int,
    first_task,
    task_queue,
    request_queue,
    connection,
    status_queue,
    eval_args,
    client_meta: dict,
    retry_interval: float,
) -> None:
    log_path = Path(eval_args.out_dir) / "logs" / f"gpu{gpu}_client{client_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        from sg_vla.eval import runner

        runtime = dict(client_meta)
        runtime["suite_cache"] = {}
        action_client = _ActionClient(client_id, request_queue, connection, retry_interval)
        video_exec = _TrackedVideoExecutor() if str(eval_args.save_video_mode).lower() != "none" else None
        item = first_task
        last_suite, last_tid = "", -1
        try:
            while True:
                if item is None:
                    item = task_queue.get()
                if item is None:
                    break
                suite, tid = item
                last_suite, last_tid = suite, tid
                res = runner.run_persistent_task(
                    runtime,
                    eval_args,
                    suite,
                    tid,
                    f"w{worker_id}_c{client_id}_t{tid}",
                    action_client=action_client,
                    video_executor=video_exec,
                )
                status_queue.put(
                    (
                        "done",
                        worker_id,
                        suite,
                        tid,
                        {
                            "skipped": bool(res.get("skipped")),
                            "successes": int(res.get("successes", 0)),
                            "total_episodes": int(res.get("total_episodes", 0)),
                        },
                    )
                )
                item = None
        except Exception:
            status_queue.put(("error", worker_id, last_suite, last_tid, traceback.format_exc()))
        finally:
            if video_exec is not None:
                video_exec.close()
            connection.close()


def _send_reply(conn, status: str, req_id: int, payload) -> None:
    try:
        conn.send((status, req_id, payload))
    except (BrokenPipeError, EOFError):
        pass


def _gpu_worker(
    gpu: str,
    worker_id: int,
    first_task,
    task_queue,
    status_queue,
    eval_args,
    log_path: Path,
    max_clients: int,
    max_batch_size: int,
    batch_wait_ms: float,
    retry_interval: float,
    start_event,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        clients, server_conns, client_conns = [], [], []
        request_queue = None
        crashed = []
        try:
            import torch
            from sg_vla.eval import runner

            eff_max_bs = min(max(int(max_batch_size), 1), max(int(max_clients), 1))
            eval_args.max_batch_size = eff_max_bs
            runtime = runner.create_persistent_runtime(eval_args)
            client_meta = {
                "per_view_size": runtime["per_view_size"],
                "replan_steps": runtime["replan_steps"],
                "vjepa_temporal_mode": runtime["vjepa_temporal_mode"],
                "vjepa_prev_offset": runtime["vjepa_prev_offset"],
                "proprio_dim": int(runtime["model"].proprio_dim),
            }
            print(
                f"worker={worker_id} gpu={gpu} ready | clients={max_clients} "
                f"max_batch={eff_max_bs} wait_ms={batch_wait_ms:.1f}",
                flush=True,
            )
            status_queue.put(("ready", worker_id, "", -1, False))
            start_event.wait()

            ctx = mp.get_context("spawn")
            request_queue = ctx.Queue()
            for _ in range(max_clients):
                s_conn, c_conn = ctx.Pipe(duplex=True)
                server_conns.append(s_conn)
                client_conns.append(c_conn)

            clients = [
                ctx.Process(
                    target=_env_client,
                    args=(
                        gpu,
                        worker_id,
                        cid,
                        first_task if cid == 0 else None,
                        task_queue,
                        request_queue,
                        client_conns[cid],
                        status_queue,
                        eval_args,
                        client_meta,
                        retry_interval,
                    ),
                    daemon=False,
                )
                for cid in range(max_clients)
            ]
            for c in clients:
                c.start()
            for c_conn in client_conns:
                c_conn.close()
            client_conns = []

            response_cache: dict[tuple[int, int], tuple[str, object]] = {}
            wait_sec = max(float(batch_wait_ms), 0.0) / 1000.0
            total_reqs, total_batches, max_bs_obs = 0, 0, 0

            def _ingest(msg, entries, keys):
                if msg[0] == "ack":
                    response_cache.pop((msg[1], msg[2]), None)
                    return
                _, cid, req_id, req = msg
                ck = (cid, req_id)
                if ck in response_cache:
                    st, pl = response_cache[ck]
                    _send_reply(server_conns[cid], st, req_id, pl)
                    return
                if ck not in keys:
                    keys.add(ck)
                    entries.append((cid, req_id, req))

            while any(c.is_alive() for c in clients):
                entries, keys = [], set()
                try:
                    _ingest(request_queue.get(timeout=1.0), entries, keys)
                except queue.Empty:
                    continue
                while not entries:
                    try:
                        _ingest(request_queue.get_nowait(), entries, keys)
                    except queue.Empty:
                        break
                if not entries:
                    continue

                if eff_max_bs > 1:
                    target_bs = min(eff_max_bs, max(sum(1 for c in clients if c.is_alive()), 1))
                    deadline = time.perf_counter() + wait_sec
                    while len(entries) < target_bs:
                        rem = deadline - time.perf_counter()
                        try:
                            msg = request_queue.get_nowait() if rem <= 0.0 else request_queue.get(timeout=rem)
                        except queue.Empty:
                            break
                        _ingest(msg, entries, keys)

                cur_bs = len(entries)
                total_reqs += cur_bs
                total_batches += 1
                max_bs_obs = max(max_bs_obs, cur_bs)

                try:
                    outputs = runner.predict_persistent_action_batch(runtime, eval_args, [r for _, _, r in entries])
                    for (cid, req_id, _), pl in zip(entries, outputs, strict=True):
                        response_cache[(cid, req_id)] = ("ok", pl)
                        _send_reply(server_conns[cid], "ok", req_id, pl)
                except Exception:
                    traceback.print_exc()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    for cid, req_id, req in entries:
                        try:
                            pl = runner.predict_persistent_action_batch(runtime, eval_args, [req])[0]
                            response_cache[(cid, req_id)] = ("ok", pl)
                            _send_reply(server_conns[cid], "ok", req_id, pl)
                        except Exception:
                            err = traceback.format_exc()
                            response_cache[(cid, req_id)] = ("error", err)
                            _send_reply(server_conns[cid], "error", req_id, err)

            print(
                f"worker={worker_id} finished | reqs={total_reqs} batches={total_batches} "
                f"avg_bs={total_reqs / max(total_batches, 1):.2f} max_bs={max_bs_obs}",
                flush=True,
            )
            for c in clients:
                c.join()
            crashed = [(i, c.exitcode) for i, c in enumerate(clients) if c.exitcode not in (0, None)]
            if crashed:
                status_queue.put(("error", worker_id, "", -1, f"Env client(s) crashed: {crashed}"))
        except Exception:
            traceback.print_exc()
            status_queue.put(("startup_error", worker_id, "", -1, traceback.format_exc()))
        finally:
            for c in clients:
                if c.is_alive():
                    c.terminate()
                c.join()
            for conn in server_conns + client_conns:
                conn.close()
            if request_queue is not None:
                request_queue.close()
                request_queue.cancel_join_thread()
        if crashed:
            sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description="Dynamic micro-batched multi-GPU LIBERO worker dispatcher")
    p.add_argument("--task-file", required=True, type=Path)
    p.add_argument("--gpu-ids", required=True)
    p.add_argument("--log-dir", required=True, type=Path)
    p.add_argument("--max-tasks-per-gpu", type=int, default=12)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--batch-wait-ms", type=float, default=5.0)
    p.add_argument("--rpc-retry-interval", type=float, default=20.0)
    master_args, runner_argv = p.parse_known_args()

    gpu_ids = [g.strip() for g in master_args.gpu_ids.split(",") if g.strip()]
    tasks = _read_tasks(master_args.task_file)
    if not tasks:
        return

    from sg_vla.eval import runner

    eval_args = runner.build_runner_arg_parser().parse_args(runner_argv)
    master_args.log_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    status_queue = ctx.Queue()
    start_event = ctx.Event()

    initial_tasks = [tasks[i] if i < len(tasks) else None for i in range(len(gpu_ids))]
    for t in tasks[len(gpu_ids) :]:
        task_queue.put(t)
    for _ in range(len(gpu_ids) * master_args.max_tasks_per_gpu):
        task_queue.put(None)

    workers = [
        ctx.Process(
            target=_gpu_worker,
            args=(
                gpu,
                idx,
                initial_tasks[idx],
                task_queue,
                status_queue,
                eval_args,
                master_args.log_dir / f"persistent_gpu{gpu}.log",
                master_args.max_tasks_per_gpu,
                master_args.max_batch_size,
                master_args.batch_wait_ms,
                master_args.rpc_retry_interval,
                start_event,
            ),
            daemon=False,
        )
        for idx, gpu in enumerate(gpu_ids)
    ]
    for w in workers:
        w.start()

    completed = 0
    progress = tqdm(total=len(tasks), desc="LIBERO eval", unit="task", dynamic_ncols=True)
    try:
        ready = 0
        while ready < len(workers):
            kind, wid, suite, tid, detail = status_queue.get(timeout=300)
            if kind in {"error", "startup_error"}:
                raise RuntimeError(f"Worker {wid} failed during startup: {detail}")
            if kind == "ready":
                ready += 1
        start_event.set()

        while completed < len(tasks):
            try:
                kind, wid, suite, tid, detail = status_queue.get(timeout=10)
            except queue.Empty:
                failed = [w for w in workers if not w.is_alive() and w.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"GPU worker exited abnormally: {[w.pid for w in failed]}")
                continue
            if kind in {"error", "startup_error"}:
                raise RuntimeError(f"Worker {wid} failed on {suite}:{tid}\n{detail}")
            if kind != "done":
                continue
            completed += 1
            succ = detail["successes"]
            fail = detail["total_episodes"] - succ
            tag = "skip" if detail["skipped"] else f"succ={succ} fail={fail}"
            progress.set_postfix_str(f"gpu={gpu_ids[wid]} {suite}:t{tid} {tag}", refresh=False)
            progress.update(1)
    finally:
        progress.close()
        for w in workers:
            if completed == len(tasks):
                w.join(timeout=30)
            if w.is_alive():
                w.terminate()
            w.join()


if __name__ == "__main__":
    main()
