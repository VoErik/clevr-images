"""Generate a dataset: plan tasks, run render workers in parallel, merge scene files."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import GT_VARIANT, DatasetConfig, SplitSpec
from .worker import PREFIX

PACKAGE_DIR = Path(__file__).resolve().parent


def task_seed(seed: int, split: str, class_id: int, index: int) -> int:
    digest = hashlib.sha256(f"{seed}/{split}/{class_id}/{index}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def plan_tasks(cfg: DatasetConfig, out_dir: Path, splits: Sequence[str], limit: int | None) -> list[dict[str, Any]]:
    tasks = []
    for split in splits:
        spec = cfg.splits[split]
        if limit is not None:
            spec = SplitSpec(spec.name, min(limit, spec.images_per_class), spec.variants)
        for cls in cfg.classes:
            for i in range(spec.images_per_class):
                variant = spec.variant_for(i)
                if variant not in cls.variants:
                    variant = GT_VARIANT  # classes without this variant use their ground-truth rule
                stem = f"{cfg.filename_prefix}_classid_{cls.id}_{i:06d}"
                tasks.append({
                    "id": len(tasks),
                    "split": split,
                    "class_id": cls.id,
                    "image_index": i,
                    "variant": variant,
                    "seed": task_seed(cfg.seed, split, cls.id, i),
                    "image_path": str(out_dir / split / "images" / f"{stem}.png"),
                    "scene_path": str(out_dir / split / "scenes" / f"{stem}.json"),
                })
    return tasks


def is_done(task: dict[str, Any]) -> bool:
    return Path(task["scene_path"]).is_file() and Path(task["image_path"]).is_file()


def detect_nvidia_gpus() -> list[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None or not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU ")]


class WorkerPool:
    def __init__(self, cfg: DatasetConfig, render: dict[str, Any], n_workers: int, gpus: Sequence[str],
                 blender: str | None, log_dir: Path):
        self.cfg = cfg
        self.n_workers = n_workers
        self.gpus = list(gpus)
        self.blender = blender
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        fd, self.job_path = tempfile.mkstemp(prefix="clevr_hans_job_", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump({"config": cfg.raw, "base_dir": str(cfg.base_dir), "render": render}, f)
        self.messages: queue.Queue = queue.Queue()
        self.procs: dict[int, subprocess.Popen] = {}

    def command(self) -> list[str]:
        if self.blender:
            return [self.blender, "-b", "--factory-startup", "-noaudio", "--python",
                    str(PACKAGE_DIR / "_blender_entry.py"), "--", self.job_path]
        return [sys.executable, "-m", "clevr_hans.worker", self.job_path]

    def start(self, wid: int) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE_DIR.parent), env.get("PYTHONPATH")]))
        if self.gpus:
            gpu = self.gpus[wid % len(self.gpus)]
            env["CUDA_VISIBLE_DEVICES"] = env["HIP_VISIBLE_DEVICES"] = gpu
        proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
                                cwd=tempfile.gettempdir())
        self.procs[wid] = proc
        log = open(self.log_dir / f"worker_{wid}.log", "a")
        threading.Thread(target=self._read, args=(wid, proc, log), daemon=True).start()

    def _read(self, wid: int, proc: subprocess.Popen, log) -> None:
        with log:
            for line in proc.stdout:
                pos = line.find(PREFIX)
                if pos < 0:
                    log.write(line)
                    continue
                if pos:
                    log.write(line[:pos] + "\n")
                try:
                    msg = json.loads(line[pos + len(PREFIX):])
                except json.JSONDecodeError:
                    log.write(line)
                    continue
                if "log" in msg:
                    log.write(f"[clevr-hans] {msg['log']}\n")
                self.messages.put((wid, proc, msg))
        proc.wait()
        self.messages.put((wid, proc, {"exit": proc.returncode}))

    def send(self, wid: int, msg: dict[str, Any]) -> bool:
        try:
            self.procs[wid].stdin.write(json.dumps(msg) + "\n")
            self.procs[wid].stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def close(self) -> None:
        for wid, proc in self.procs.items():
            if proc.poll() is None:
                self.send(wid, {"stop": True})
        for proc in self.procs.values():
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        os.remove(self.job_path)


def run_tasks(pool: WorkerPool, tasks: list[dict[str, Any]], max_task_failures: int = 3,
              max_restarts: int = 10) -> None:
    pending = deque(tasks)
    inflight: dict[int, dict[str, Any]] = {}
    failures: dict[int, int] = {}
    restarts = 0
    ready: set[int] = set()
    total, done, started = len(tasks), 0, time.time()
    last_report, reported = 0.0, 0
    timings = {"index_s": 0.0, "render_s": 0.0}

    def dispatch(wid: int) -> None:
        if pending:
            task = pending.popleft()
            inflight[wid] = task
            if not pool.send(wid, task):
                pending.appendleft(inflight.pop(wid))
        elif pool.procs[wid].poll() is None:
            pool.send(wid, {"stop": True})

    for wid in range(pool.n_workers):
        pool.start(wid)
    alive = set(range(pool.n_workers))
    try:
        while alive:
            wid, proc, msg = pool.messages.get()
            if proc is not pool.procs.get(wid):
                continue  # message from a worker that was already replaced
            if msg.get("ready"):
                ready.add(wid)
                if wid == 0 and restarts == 0:
                    print(f"Workers: {pool.n_workers} x render device {msg['device']}"
                          + (f" (GPUs {','.join(pool.gpus)})" if pool.gpus else ""), flush=True)
                dispatch(wid)
            elif "done" in msg:
                inflight.pop(wid, None)
                done += 1
                for k in timings:
                    timings[k] += msg.get(k, 0.0)
                dispatch(wid)
            elif "failed" in msg:
                task = inflight.pop(wid)
                if msg.get("fatal"):
                    raise SystemExit(f"\nError in {task['split']} class {task['class_id']}: {msg['error']}")
                failures[task["id"]] = failures.get(task["id"], 0) + 1
                print(f"\nTask {task['image_path']} failed ({failures[task['id']]}x):\n{msg['error']}", flush=True)
                if failures[task["id"]] >= max_task_failures:
                    raise SystemExit("Giving up; see the worker logs in " + str(pool.log_dir))
                pending.append(task)
                dispatch(wid)
            elif "exit" in msg:
                if wid not in ready and msg["exit"] != 0:
                    raise SystemExit(f"\nRender worker {wid} failed to start (exit code {msg['exit']}). "
                                     f"Last lines of {pool.log_dir / f'worker_{wid}.log'}:\n"
                                     + _tail(pool.log_dir / f"worker_{wid}.log"))
                task = inflight.pop(wid, None)
                if task is not None or (pending and msg["exit"] != 0):
                    if task is not None:
                        pending.appendleft(task)
                    restarts += 1
                    if restarts > max_restarts:
                        raise SystemExit(f"Workers keep crashing (exit code {msg['exit']}); see {pool.log_dir}")
                    print(f"\nWorker {wid} exited with code {msg['exit']}; restarting it", flush=True)
                    ready.discard(wid)
                    pool.start(wid)
                else:
                    alive.discard(wid)
            now = time.time()
            if done != reported and (now - last_report > 2 or done == total):
                last_report, reported = now, done
                rate = done / max(now - started, 1e-9)
                eta = (total - done) / rate if rate > 0 else float("inf")
                avg = (f", per image: index {timings['index_s'] / done:.2f}s + render {timings['render_s'] / done:.2f}s"
                       if done else "")
                print(f"\r  {done}/{total} images  {rate:.2f} img/s  ETA {_fmt(eta)}{avg}   ", end="", flush=True)
    finally:
        print(flush=True)
        pool.close()


def _tail(path: Path, n: int = 25) -> str:
    try:
        return "".join(path.read_text(errors="replace").splitlines(keepends=True)[-n:])
    except OSError:
        return "(no log)"


def _fmt(seconds: float) -> str:
    if seconds == float("inf"):
        return "?"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def merge_split(cfg: DatasetConfig, out_dir: Path, split: str, tasks: list[dict[str, Any]],
                render: dict[str, Any]) -> Path:
    scenes = [json.loads(Path(t["scene_path"]).read_text()) for t in tasks if t["split"] == split]
    random.Random(task_seed(cfg.seed, split, -1, -1)).shuffle(scenes)
    out = {
        "info": {
            "name": cfg.name,
            "split": split,
            "date": date.today().strftime("%m/%d/%Y"),
            "version": f"clevr-hans {__version__}",
            "license": "Creative Commons Attribution (CC-BY 4.0)",
            "classes": cfg.class_info(),
            "split_variants": cfg.splits[split].variants,
            "render": render,
        },
        "scenes": scenes,
    }
    path = out_dir / split / f"CLEVR_HANS_scenes_{split}.json"
    path.write_text(json.dumps(out))
    return path


def generate(cfg: DatasetConfig, out_dir: Path | None = None, splits: Sequence[str] | None = None,
             limit: int | None = None, workers: int | None = None, gpus: Sequence[str] | None = None,
             blender: str | None = None, overwrite: bool = False) -> None:
    out_dir = Path(out_dir or cfg.output_dir)
    splits = list(splits or cfg.splits)
    unknown = [s for s in splits if s not in cfg.splits]
    if unknown:
        raise SystemExit(f"Unknown split(s) {unknown}; config has {list(cfg.splits)}")

    if not blender and importlib.util.find_spec("bpy") is None:
        v = sys.version_info
        raise SystemExit(
            f"The bpy module (Blender as a Python module) is not installed for Python {v.major}.{v.minor}.\n"
            "  pip install 'clevr-hans[bpy]'   (bpy wheels exist for Python 3.13: Blender >= 5.1, "
            "and Python 3.11: Blender 4.2-5.0)\n"
            "or use an installed Blender:  clevr-hans generate ... --blender /path/to/blender")
    render = dataclasses.asdict(cfg.render)
    gpus = list(gpus) if gpus is not None else ([] if render["device"] == "cpu" else detect_nvidia_gpus())
    if workers is None:
        workers = 2 * len(gpus) if gpus else 2
    if render["device"] == "cpu" and not render["threads"]:
        render["threads"] = max(1, (os.cpu_count() or 1) // workers)

    tasks = plan_tasks(cfg, out_dir, splits, limit)
    todo = tasks if overwrite else [t for t in tasks if not is_done(t)]
    print(f"{cfg.name}: {len(tasks)} images in {', '.join(splits)} -> {out_dir}"
          + (f" ({len(tasks) - len(todo)} already rendered)" if len(todo) < len(tasks) else ""), flush=True)
    if todo:
        workers = max(1, min(workers, len(todo)))
        pool = WorkerPool(cfg, render, workers, gpus, blender, out_dir / "logs")
        run_tasks(pool, todo)
    for split in splits:
        path = merge_split(cfg, out_dir, split, tasks, render)
        print(f"Wrote {path}")
