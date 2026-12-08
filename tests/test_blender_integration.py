"""End-to-end test with real Blender workers (skipped if the bpy module is not installed)."""

import importlib.util
import json
import random

import numpy as np
import pytest

from clevr_hans import masks
from clevr_hans.config import config_from_data
from clevr_hans.generate import generate, plan_tasks
from clevr_hans.rules import ConcreteWorld

pytestmark = pytest.mark.skipif(importlib.util.find_spec("bpy") is None, reason="bpy not installed")

CONFIG = {
    "name": "integration",
    "scene": {"min_objects": 3, "max_objects": 5},
    "render": {"device": "cpu", "width": 96, "height": 64, "samples": 4},
    "classes": [
        {"name": "red_cube", "rule": {"exists": [{"shape": "cube", "color": "red"}]},
         "variants": {"confounded": {"exists": [{"shape": "cube", "color": "red", "material": "metal"}]}}},
        {"name": "two_spheres_no_red", "rule": {"all": [{"count": {"shape": "sphere"}, "min": 2},
                                                         {"none": {"color": "red"}}]}},
    ],
    "splits": {"train": {"images_per_class": 2, "variant": "confounded"}, "test": {"images_per_class": 1}},
}


def test_generate(tmp_path, capsys):
    cfg = config_from_data(CONFIG, tmp_path)
    generate(cfg, out_dir=tmp_path, workers=2)
    for split, n in (("train", 2), ("test", 1)):
        merged = json.loads((tmp_path / split / f"CLEVR_HANS_scenes_{split}.json").read_text())
        assert len(merged["scenes"]) == 2 * n
        assert [c["name"] for c in merged["info"]["classes"]] == ["red_cube", "two_spheres_no_red"]
        for scene in merged["scenes"]:
            image = tmp_path / split / "images" / scene["image_filename"]
            assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert scene["variant"] == ("confounded" if split == "train" and scene["class_id"] == 0 else "gt")
            world = ConcreteWorld([{**o, "rx": 0, "fy": 0} for o in scene["objects"]])
            assert cfg.classes[scene["class_id"]].variant(scene["variant"]).evaluate(world)
            union = np.zeros((64, 96), bool)
            for o in scene["objects"]:
                m = masks.decode(o["mask"])
                assert m.shape == (64, 96)
                assert m.sum() == o["visible_pixels"] >= 1
                assert masks.bbox(m) == o["visible_bbox"]
                assert not (union & m).any()
                union |= m
                x, y, w, h = o["bbox"]
                vx, vy, vw, vh = o["visible_bbox"]
                assert x - 1 <= vx and y - 1 <= vy and vx + vw <= x + w + 1 and vy + vh <= y + h + 1
            assert set(scene["relationships"]) == {"left", "right", "front", "behind"}

    # Second run resumes: nothing left to render, same scene files
    before = {p: p.read_bytes() for p in (tmp_path / "train" / "scenes").iterdir()}
    capsys.readouterr()
    generate(cfg, out_dir=tmp_path, workers=2)
    assert "already rendered" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in (tmp_path / "train" / "scenes").iterdir()}


def test_renders_are_deterministic(tmp_path):
    cfg = config_from_data({**CONFIG, "splits": {"test": {"images_per_class": 1}}}, tmp_path)
    generate(cfg, out_dir=tmp_path / "a", workers=1)
    generate(cfg, out_dir=tmp_path / "b", workers=1)
    for task in plan_tasks(cfg, tmp_path / "a", ["test"], None):
        a = json.loads(open(task["scene_path"]).read())
        b = json.loads(open(task["scene_path"].replace("/a/", "/b/")).read())
        assert a["objects"] == b["objects"]
