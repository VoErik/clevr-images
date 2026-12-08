import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest

from clevr_images import masks
from clevr_images.config import config_from_data, load_config
from clevr_images.rules import ConcreteWorld, Vocabulary, parse_formula

ROOT = Path(__file__).resolve().parents[1]
VOCAB = Vocabulary(("cube", "sphere", "cylinder"), ("large", "small"), ("red", "blue", "gray"), ("rubber", "metal"))


def obj(shape="cube", size="large", color="red", material="rubber", rx=0.0, fy=0.0):
    region = ("front" if fy > 0 else "behind") + "-" + ("right" if rx > 0 else "left")
    return dict(shape=shape, size=size, color=color, material=material, rx=rx, fy=fy, region=region)


def holds(rule, objects):
    return parse_formula(rule, VOCAB).evaluate(ConcreteWorld(objects))


def test_rules():
    cyan_front = {"exists": {"a": {"color": "blue"}, "b": {"color": "red"}, "c": {"color": "red"}},
                  "where": [["a", "front", "b"], ["a", "front", "c"]]}
    assert holds(cyan_front, [obj(color="blue", fy=1), obj(fy=0), obj(fy=-1)])
    assert not holds(cyan_front, [obj(color="blue", fy=1), obj(fy=0)])  # objects must be distinct
    assert not holds(cyan_front, [obj(color="blue", fy=1), obj(fy=0), obj(fy=2)])
    scene = [obj(), obj(size="small"), obj(color="blue", shape="sphere", material="metal")]
    assert holds({"count": {"color": "red"}, "exactly": 2}, scene)
    assert holds({"forall": {"color": "red"}, "then": {"shape": "cube"}}, scene)
    assert not holds({"forall": {"color": "red"}, "then": {"size": "large"}}, scene)
    assert holds({"none": {"color": "gray"}}, scene)
    assert not holds({"if": {"exists": [{"material": "metal"}]}, "then": {"none": {"color": "red"}}}, scene)
    assert holds({"if": {"exists": [{"color": "gray"}]}, "then": {"none": {}}, "else": {"count": {}, "min": 3}}, scene)
    assert holds({"exists": {"a": {"color": "red"}, "b": {"color": "red"}}, "where": [["a", "same_shape", "b"]]}, scene)


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_configs(path):
    """Every sampled scene satisfies its own class rule (+ variant, constraints) and no other class' rule."""
    cfg = load_config(path)
    sampler = cfg.sampler()
    rng = random.Random(0)
    variants = {v for s in cfg.splits.values() for v, _ in s.variants}
    for cls in cfg.classes:
        for variant in variants:
            for _ in range(25):
                scene = sampler.sample(cls.id, variant, rng)
                world = ConcreteWorld(scene.objects, cfg.scene.relation_eps)
                assert {c.id for c in cfg.classes if c.rule.evaluate(world)} == {cls.id, *scene.meta["exempt_classes"]}
                assert cls.variant(variant).evaluate(world) and all(c.evaluate(world) for c in cfg.constraints)
                assert cfg.scene.min_objects <= len(scene.objects) <= cfg.scene.max_objects


def test_masks():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = rng.random((40, 60)) < rng.random()
        assert np.array_equal(masks.decode(masks.encode(m)), m)
    m = np.zeros((10, 10), bool)
    m[2:5, 3:9] = True
    assert masks.encode(m)["counts"] == "P1370000000008"  # same as pycocotools.mask.encode
    assert masks.bbox(m) == [3, 2, 6, 3]


@pytest.mark.skipif(importlib.util.find_spec("bpy") is None, reason="bpy not installed")
@pytest.mark.parametrize("labeled", [False, True])
def test_generate(tmp_path, labeled):
    from clevr_images.generate import generate

    data = {
        "render": {"device": "cpu", "width": 96, "height": 64, "samples": 4},
        "constraints": [{"none": {"color": "red"}}],
        "splits": {"train": {"images": 2}},
    }
    if labeled:
        data["classes"] = [{"name": "cube", "rule": {"exists": [{"shape": "cube"}]}},
                           {"name": "no_cube", "rule": {"none": {"shape": "cube"}}}]
    cfg = config_from_data(data, tmp_path)
    generate(cfg, out_dir=tmp_path, workers=2)
    merged = json.loads((tmp_path / "train" / "CLEVR_scenes_train.json").read_text())
    assert len(merged["scenes"]) == (4 if labeled else 2)
    for scene in merged["scenes"]:
        assert ("class_id" in scene) == labeled
        assert (tmp_path / "train" / "images" / scene["image_filename"]).read_bytes()[:4] == b"\x89PNG"
        union = np.zeros((64, 96), bool)
        for o in scene["objects"]:
            assert o["color"] != "red"
            m = masks.decode(o["mask"])
            assert m.sum() == o["visible_pixels"] > 0 and not (union & m).any()
            union |= m


TETRAHEDRON = "v 0 0 0\nv 2 0 0\nv 1 0 2\nv 1 3 1\nf 1 2 3\nf 1 4 2\nf 2 4 3\nf 3 4 1\n"  # OBJ is Y-up


@pytest.mark.skipif(importlib.util.find_spec("bpy") is None, reason="needs bpy")
def test_custom_objects(tmp_path):
    from clevr_images.generate import generate

    (tmp_path / "tetra.obj").write_text(TETRAHEDRON)
    data = {
        "properties": {
            "shapes": {"cube": "SmoothCube_v2", "cone": {"primitive": "cone"}, "tetra": "tetra.obj"},
            "materials": {"metal": "MyMetal", "glass": {"principled": {"transmission": 1, "roughness": 0}}},
            "colors": {"red": "#ad2323", "blue": [42, 75, 215]},
        },
        "render": {"device": "cpu", "width": 96, "height": 64, "samples": 4},
        "scene": {"min_objects": 3, "max_objects": 4},
        "constraints": [{"exists": [{"shape": "tetra", "material": "glass"}]}],
        "splits": {"train": {"images": 2}},
    }
    cfg = config_from_data(data, tmp_path)
    assert cfg.vocab.sizes == ("large", "small") and cfg.properties["colors"]["red"] == [173, 35, 35]
    generate(cfg, out_dir=tmp_path, workers=1)
    scenes = json.loads((tmp_path / "train" / "CLEVR_scenes_train.json").read_text())["scenes"]
    for scene in scenes:
        tetra = [o for o in scene["objects"] if o["shape"] == "tetra"]
        assert any(o["material"] == "glass" for o in tetra)
        for o in tetra:  # normalized to [-1, 1] and standing on the floor
            assert o["3d_coords"][2] == pytest.approx(cfg.properties["sizes"][o["size"]])
