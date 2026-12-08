import json
import math
import random
from pathlib import Path

import pytest

from clevr_hans.config import config_from_data, config_from_legacy, load_config
from clevr_hans.rules import ConcreteWorld, parse_formula
from clevr_hans.sampler import SamplingError

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))
LEGACY = ROOT / "clevr-hans-dataset-gen" / "image_generation" / "data"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_configs_produce_exclusive_classes(path):
    cfg = load_config(path)
    sampler = cfg.sampler()
    rng = random.Random(0)
    variants = {v for s in cfg.splits.values() for v, _ in s.variants}
    for cls in cfg.classes:
        for variant in variants:
            for _ in range(40):
                scene = sampler.sample(cls.id, variant, rng)
                world = ConcreteWorld(scene.objects, cfg.scene.relation_eps)
                held = {c.id for c in cfg.classes if c.rule.evaluate(world)}
                assert held == {cls.id, *scene.meta["exempt_classes"]}
                assert cls.variant(variant).evaluate(world)
                assert all(c.evaluate(world) for c in cfg.constraints)
                assert cfg.scene.min_objects <= len(scene.objects) <= cfg.scene.max_objects


def test_spacing_constraints():
    cfg = load_config(ROOT / "configs" / "clevr_hans3.yaml")
    sampler = cfg.sampler()
    rng = random.Random(3)
    for _ in range(50):
        objs = sampler.sample(0, "gt", rng).objects
        for i, a in enumerate(objs):
            assert abs(a["x"]) <= 3 and abs(a["y"]) <= 3
            for b in objs[i + 1:]:
                assert math.hypot(a["x"] - b["x"], a["y"] - b["y"]) - a["r"] - b["r"] >= cfg.scene.min_dist
                for d in ("left", "front"):
                    v = sampler.directions[d]
                    assert abs((a["x"] - b["x"]) * v[0] + (a["y"] - b["y"]) * v[1]) >= cfg.scene.margin


def test_hans7_variation_exemption():
    cfg = load_config(ROOT / "configs" / "clevr_hans7.yaml")
    sampler = cfg.sampler()
    rng = random.Random(0)
    branches = [sampler.sample(4, "confounded", rng).meta for _ in range(400)]
    with_cylinders = [m for m in branches if m["branches"] == [1]]
    assert 0.05 < len(with_cylinders) / len(branches) < 0.16
    assert all(m["exempt_classes"] == [5] for m in with_cylinders)
    assert all(m["exempt_classes"] == [] for m in branches if m["branches"] == [0])


def test_deterministic():
    cfg = load_config(ROOT / "configs" / "clevr_hans3.yaml")
    a = cfg.sampler().sample(1, "confounded", random.Random(42))
    b = cfg.sampler().sample(1, "confounded", random.Random(42))
    assert a.objects == b.objects and a.camera_jitter == b.camera_jitter


def test_infeasible_rule_reports_error():
    cfg = config_from_data({
        "scene": {"max_scene_attempts": 20},
        "classes": [{"name": "impossible", "rule": {"all": [{"exists": [{"color": "red"}]}, {"none": {"color": "red"}}]}}],
    }, ROOT)
    with pytest.raises(SamplingError, match="impossible"):
        cfg.sampler().sample(0, "gt", random.Random(0))


def test_too_many_required_objects():
    cfg = config_from_data({"scene": {"max_objects": 3}, "classes": [{"rule": {"count": {}, "min": 4}}]}, ROOT)
    with pytest.raises(SamplingError, match="needs 4 objects"):
        cfg.sampler().sample(0, "gt", random.Random(0))


def test_split_variant_mixture():
    cfg = load_config(ROOT / "configs" / "nhm3.yaml")
    train = cfg.splits["train"]
    assert train.variant_counts() == [("confounded", 900), ("gt", 100)]
    assert train.variant_for(899) == "confounded" and train.variant_for(900) == "gt"


@pytest.mark.parametrize("n", ["3", "7"])
def test_handwritten_configs_match_legacy_rules(n):
    """configs/clevr_hans{3,7}.yaml must mean the same as the legacy JSON rule files."""
    legacy = config_from_legacy(LEGACY / f"Clevr_Hans_GTClasses_{n}.json",
                                {"confounded": LEGACY / f"Clevr_Hans_ConfClasses_{n}.json"})
    legacy_cfg = config_from_data(legacy, ROOT)
    new_cfg = load_config(ROOT / "configs" / f"clevr_hans{n}.yaml")
    assert len(legacy_cfg.classes) == len(new_cfg.classes)
    sampler = new_cfg.sampler()
    rng = random.Random(0)
    for old, new in zip(legacy_cfg.classes, new_cfg.classes):
        assert old.rule.to_data().get("weights") == new.rule.to_data().get("weights")
        for variant in ("gt", "confounded"):
            assert old.variant(variant).to_data().get("weights") == new.variant(variant).to_data().get("weights")
    # Compare truth values on random scenes and on scenes generated for each class
    scenes = []
    for cls in new_cfg.classes:
        for variant in ("gt", "confounded"):
            scenes += [sampler.sample(cls.id, variant, rng).objects for _ in range(30)]
    for _ in range(500):
        scenes.append([sampler._sample_object(parse_formula({"exists": [{}]}, new_cfg.vocab).patterns[0], rng)
                       for _ in range(rng.randint(3, 10))])
    for objects in scenes:
        world = ConcreteWorld(objects)
        for old, new in zip(legacy_cfg.classes, new_cfg.classes):
            for variant in ("gt", "confounded"):
                assert old.variant(variant).evaluate(world) == new.variant(variant).evaluate(world)


def test_config_errors():
    from clevr_hans.rules import RuleError

    with pytest.raises(RuleError, match="unknown variant"):
        config_from_data({"classes": [{"rule": {"exists": [{}]}}], "splits": {"train": {"variant": "nope"}}}, ROOT)
    with pytest.raises(RuleError, match="unknown keys"):
        config_from_data({"classes": [{"rule": {"exists": [{}]}}], "render": {"sampels": 3}}, ROOT)
    with pytest.raises(RuleError, match=r"classes\[0\].rule.exists\[0\].color"):
        config_from_data({"classes": [{"rule": {"exists": [{"color": "pink"}]}}]}, ROOT)


def test_example_config_is_json_serializable():
    cfg = load_config(ROOT / "configs" / "examples" / "conditionals.yaml")
    json.dumps(cfg.raw)
    json.dumps(cfg.class_info())
