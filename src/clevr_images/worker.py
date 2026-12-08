"""Render worker: one long-lived Blender session that renders images on request.

Started by the generator as ``python -m clevr_images.worker JOB.json``.
Tasks arrive as JSON lines on stdin; results are printed as JSON lines on stdout
behind :data:`PREFIX` (Blender prints its own logging to stdout as well).
"""

from __future__ import annotations

import json
import random
import sys
import time
import traceback
from pathlib import Path

PREFIX = "@@clevr-images@@"


def send(msg: dict) -> None:
    sys.stdout.write("\n" + PREFIX + json.dumps(msg) + "\n")
    sys.stdout.flush()


def scene_record(task: dict, cfg, sampled, objects: list, directions: dict) -> dict:
    cls = cfg.classes[task["class_id"]]
    record = {
        "split": task["split"],
        "image_index": task["image_index"],
        "image_filename": Path(task["image_path"]).name,
    }
    if cfg.labeled:
        record.update(class_id=cls.id, class_name=cls.name, variant=task["variant"])
    meta = {k: v for k, v in sampled.meta.items() if k not in ("class_id", "variant")}
    if not cfg.labeled:
        meta = {k: v for k, v in meta.items() if k not in ("branches", "exempt_classes")}
    return {
        **record,
        "objects": objects,
        "directions": directions,
        "relationships": sampled.relationships,
        "generation": {"seed": task["seed"], **meta},
    }


def run(job_path: str) -> None:
    from .config import config_from_data
    from .sampler import SamplingError

    job = json.loads(Path(job_path).read_text())
    cfg = config_from_data(job["config"], job["base_dir"])
    render = dict(job["render"])

    from .blender_renderer import BlenderRenderer  # imports bpy

    renderer = BlenderRenderer(cfg.assets_dir, cfg.properties, render, log=lambda m: send({"log": m}))
    sampler = cfg.sampler(renderer.directions)
    send({"ready": True, "device": renderer.device})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        task = json.loads(line)
        if task.get("stop"):
            break
        t0 = time.perf_counter()
        try:
            rng = random.Random(task["seed"])
            image_path = Path(task["image_path"])
            image_path.parent.mkdir(parents=True, exist_ok=True)
            plan = sampler.plan(task["class_id"], task["variant"], rng)
            for visibility_try in range(1, 101):
                sampled = sampler.sample(task["class_id"], task["variant"], rng, plan)
                objects, timings = renderer.render(sampled, image_path)
                if objects is not None:
                    break
            else:
                raise SamplingError("100 scenes in a row had occluded objects; lower render.min_pixels_per_object")
            sampled.meta["visibility_retries"] = visibility_try - 1
            record = scene_record(task, cfg, sampled, objects, renderer.directions)
            scene_path = Path(task["scene_path"])
            scene_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = scene_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(scene_path)  # the scene file marks the image as done (resume)
            send({"done": task["id"], "seconds": time.perf_counter() - t0, **timings})
        except SamplingError as e:
            send({"failed": task["id"], "error": str(e), "fatal": True})
        except Exception:  # noqa: BLE001
            send({"failed": task["id"], "error": traceback.format_exc()})
    renderer.close()


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("usage: python -m clevr_images.worker JOB.json")
    run(argv[0])


if __name__ == "__main__":
    main()
