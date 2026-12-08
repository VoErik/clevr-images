"""Sampling of scene layouts that satisfy class rules. Pure Python, no Blender.

Without classes in the config there is a single class whose rule is always
true, i.e. plain random CLEVR scenes (still subject to global constraints).

For an image of class ``c`` generated from rule variant ``v`` the sampler

1. plans the objects that rule ``v`` needs (weighted ``any`` picks a branch),
2. places those objects first (respecting regions, relations and spacing),
3. fills the scene with random objects,
4. and accepts the scene only if
   * the ground-truth rule of ``c``, rule ``v`` and all global constraints hold,
   * no other class' ground-truth rule holds. A class whose rule is already
     implied by the plan (e.g. a class 'three cylinders' inside a class
     'three spheres and three cylinders') is exempt.

Constraints that can be checked on a partial scene (``forall``, ``none``,
``count`` with a maximum, other classes' ``exists`` rules) are checked after
every object so that only the offending object is resampled.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .rules import ANY_OBJECT, ConcreteWorld, Formula, Pattern, Plan, Polarity, Vocabulary, conjuncts

# Ground-plane directions of the CLEVR base scene camera (before jitter). The
# renderer recomputes them from the .blend file; these are used for dry runs.
DEFAULT_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "behind": (-0.7544902428829425, 0.6563112625838737, 0.0),
    "front": (0.7544902428829425, -0.6563112625838737, 0.0),
    "left": (-0.6563112621919626, -0.7544902432238558, 0.0),
    "right": (0.6563112621919626, 0.7544902432238558, 0.0),
    "above": (0.0, 0.0, 1.0),
    "below": (0.0, 0.0, -1.0),
}


class SamplingError(RuntimeError):
    """The rules could not be satisfied within the allowed number of attempts."""


@dataclass
class SceneSettings:
    min_objects: int = 3
    max_objects: int = 10
    min_dist: float = 0.25
    margin: float = 0.4
    area: float = 3.0  # objects are placed in [-area, area]^2
    relation_eps: float = 0.2
    max_retries: int = 100  # tries per object before restarting the scene
    max_scene_attempts: int = 5000
    camera_jitter: float = 0.5
    key_light_jitter: float = 1.0
    fill_light_jitter: float = 1.0
    back_light_jitter: float = 1.0


@dataclass
class ClassSpec:
    id: int
    name: str
    rule: Formula
    variants: dict[str, Formula] = field(default_factory=dict)

    def variant(self, name: str) -> Formula:
        if name in ("gt", "rule", "ground_truth"):
            return self.rule
        return self.variants.get(name, self.rule)


@dataclass
class SampledScene:
    objects: list[dict[str, Any]]
    camera_jitter: tuple[float, float, float]
    light_jitter: dict[str, tuple[float, float, float]]
    relationships: dict[str, list[list[int]]]
    meta: dict[str, Any]


class SceneSampler:
    def __init__(self, vocab: Vocabulary, properties: Mapping[str, Any], classes: Sequence[ClassSpec],
                 settings: SceneSettings, constraints: Sequence[Formula] = (),
                 directions: Mapping[str, Sequence[float]] | None = None):
        self.vocab = vocab
        self.sizes = {k: float(v) for k, v in properties["sizes"].items()}
        self.classes = list(classes)
        self.settings = settings
        self.constraints = list(constraints)
        self.directions = {k: tuple(v) for k, v in (directions or DEFAULT_DIRECTIONS).items()}
        self.stats: Counter[str] = Counter()

    # ------------------------------------------------------------------ #
    def plan(self, class_id: int, variant: str, rng: random.Random) -> Plan:
        """Draw the required objects for one image (this is where weighted ``any`` picks a branch)."""
        cls = self.classes[class_id]
        plan = cls.variant(variant).plan(rng, self.vocab)
        if len(plan.patterns) > self.settings.max_objects:
            raise SamplingError(f"class {cls.name!r} needs {len(plan.patterns)} objects but "
                                f"max_objects is {self.settings.max_objects}")
        return plan

    def sample(self, class_id: int, variant: str, rng: random.Random, plan: Plan | None = None) -> SampledScene:
        """Sample a layout for one image. Raises :class:`SamplingError`.

        Pass the same ``plan`` when re-sampling an image (e.g. after a failed
        visibility check) so that weighted branches keep their probabilities.
        """
        cls = self.classes[class_id]
        generator = cls.variant(variant)
        if plan is None:
            plan = self.plan(class_id, variant, rng)
        must_hold = [*conjuncts(cls.rule), *conjuncts(generator), *self.constraints]
        incremental_own = [f for f in must_hold if f.polarity is Polarity.ANTITONE]
        abstract = plan.abstract_world(self.vocab)
        exempt = [o.id for o in self.classes if o.id != class_id and o.rule.evaluate(abstract)]
        others = [o for o in self.classes if o.id != class_id and o.id not in exempt]
        incremental_others = [o for o in others if o.rule.polarity is Polarity.MONOTONE]
        s = self.settings
        for attempt in range(1, s.max_scene_attempts + 1):
            objects = self._place(plan, rng, incremental_own, incremental_others)
            if objects is None:
                continue
            world = ConcreteWorld(objects, s.relation_eps)
            failed = next((f for f in must_hold if not f.evaluate(world)), None)
            if failed is not None:
                self.stats[f"final: own rule fails ({type(failed).__name__.rstrip('_').lower()})"] += 1
                continue
            hit = next((o for o in others if o.rule.evaluate(world)), None)
            if hit is not None:
                self.stats[f"final: also satisfies class {hit.name!r}"] += 1
                continue
            self.stats["accepted"] += 1
            return self._finish(objects, plan, rng, {
                "class_id": class_id, "variant": variant, "attempts": attempt,
                "branches": plan.choices, "exempt_classes": exempt,
            })
        top = ", ".join(f"{k} x{v}" for k, v in self.stats.most_common(4) if k != "accepted")
        raise SamplingError(
            f"could not sample a scene for class {cls.name!r} (variant {variant!r}) in "
            f"{s.max_scene_attempts} attempts; most common failures: {top}")

    # ------------------------------------------------------------------ #
    def _place(self, plan: Plan, rng: random.Random, own: list[Formula],
               others: list[ClassSpec]) -> list[dict[str, Any]] | None:
        s = self.settings
        n_required = len(plan.patterns)
        n = rng.randint(max(s.min_objects, n_required), max(s.max_objects, n_required))
        rels_by_obj: dict[int, list[tuple[int, str, int]]] = {}
        for rel in plan.relations:
            rels_by_obj.setdefault(max(rel[0], rel[2]), []).append(rel)
        objects: list[dict[str, Any]] = []
        for k in range(n):
            pattern = plan.patterns[k] if k < n_required else ANY_OBJECT
            for _ in range(s.max_retries):
                obj = self._sample_object(pattern, rng)
                if obj is None:
                    self.stats["placement: region"] += 1
                    continue
                if not self._spacing_ok(obj, objects):
                    self.stats["placement: too close"] += 1
                    continue
                candidate = objects + [obj]
                world = ConcreteWorld(candidate, s.relation_eps)
                if not all(world.relation(i, r, j) for i, r, j in rels_by_obj.get(k, ())):
                    self.stats["placement: relation"] += 1
                    continue
                broken = next((f for f in own if not f.evaluate(world)), None)
                if broken is not None:
                    self.stats[f"object breaks own rule ({type(broken).__name__.rstrip('_').lower()})"] += 1
                    continue
                hit = next((o for o in others if o.rule.evaluate(world)), None)
                if hit is not None:
                    self.stats[f"object completes class {hit.name!r}"] += 1
                    continue
                obj["required"] = k < n_required
                objects.append(obj)
                break
            else:
                self.stats["restart: object could not be placed"] += 1
                return None
        return objects

    def _sample_object(self, pattern: Pattern, rng: random.Random) -> dict[str, Any] | None:
        obj: dict[str, Any] = {a: rng.choice(pattern.choices(a, self.vocab)) for a in ("shape", "size", "material", "color")}
        regions = pattern.get("region")
        area = self.settings.area
        right, front = self.directions["right"], self.directions["front"]
        for _ in range(100):
            x, y = rng.uniform(-area, area), rng.uniform(-area, area)
            rx = x * right[0] + y * right[1]
            fy = x * front[0] + y * front[1]
            region = ("front" if fy > 0 else "behind") + "-" + ("right" if rx > 0 else "left")
            if regions is None or region in regions:
                break
        else:
            return None
        obj.update(x=x, y=y, rx=rx, fy=fy, region=region, r=self.sizes[obj["size"]],
                   rotation=360.0 * rng.random())
        return obj

    def _spacing_ok(self, obj: Mapping[str, Any], placed: Sequence[Mapping[str, Any]]) -> bool:
        s = self.settings
        for other in placed:
            dx, dy = obj["x"] - other["x"], obj["y"] - other["y"]
            if math.hypot(dx, dy) - obj["r"] - other["r"] < s.min_dist:
                return False
            for name in ("left", "right", "front", "behind"):
                d = self.directions[name]
                if 0 < dx * d[0] + dy * d[1] < s.margin:
                    return False
        return True

    def _finish(self, objects: list[dict[str, Any]], plan: Plan, rng: random.Random,
                meta: dict[str, Any]) -> SampledScene:
        s = self.settings

        def jitter(scale: float) -> tuple[float, float, float]:
            return tuple(2.0 * scale * (rng.random() - 0.5) for _ in range(3)) if scale > 0 else (0.0, 0.0, 0.0)

        camera = jitter(s.camera_jitter)
        lights = {"Lamp_Key": jitter(s.key_light_jitter), "Lamp_Fill": jitter(s.fill_light_jitter),
                  "Lamp_Back": jitter(s.back_light_jitter)}
        return SampledScene(objects, camera, lights, self.relationships(objects), meta)

    def relationships(self, objects: Sequence[Mapping[str, Any]], eps: float = 0.2) -> dict[str, list[list[int]]]:
        """CLEVR-style relationships: ``out[rel][i]`` lists objects that are ``rel`` of object i."""
        out: dict[str, list[list[int]]] = {}
        for name in ("behind", "front", "left", "right"):
            d = self.directions[name]
            out[name] = []
            for i, a in enumerate(objects):
                out[name].append(sorted(
                    j for j, b in enumerate(objects)
                    if j != i and (b["x"] - a["x"]) * d[0] + (b["y"] - a["y"]) * d[1] > eps))
        return out


def ground_directions(camera_rotation: Sequence[Sequence[float]]) -> dict[str, tuple[float, float, float]]:
    """Directions on the ground plane as seen from a camera with this 3x3 rotation."""

    def col(v: Sequence[float]) -> list[float]:
        return [sum(camera_rotation[r][c] * v[c] for c in range(3)) for r in range(3)]

    def flat(v: list[float]) -> tuple[float, float, float]:
        n = math.hypot(v[0], v[1])
        return (v[0] / n, v[1] / n, 0.0)

    behind = flat(col((0.0, 0.0, -1.0)))
    left = flat(col((-1.0, 0.0, 0.0)))
    neg = lambda v: tuple(-c + 0.0 for c in v)  # noqa: E731  (+0.0 avoids -0.0)
    return {"behind": behind, "front": neg(behind), "left": left, "right": neg(left),
            "above": (0.0, 0.0, 1.0), "below": (0.0, 0.0, -1.0)}
