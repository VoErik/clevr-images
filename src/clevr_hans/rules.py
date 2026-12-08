"""A small declarative rule language for CLEVR-Hans style classes.

A class is defined by a *formula* over the objects of a scene. Formulas are
plain dicts (written in YAML or JSON) and can be nested freely:

    exists:   there are distinct objects matching these patterns (+ relations)
    count:    the number of objects matching a pattern is within [min, max]
    forall:   every object matching a pattern also matches a second pattern
    none:     no object matches a pattern
    all / any / not:   boolean logic
    if / then / else:  conditionals between formulas

An object *pattern* constrains attributes: ``{shape: cube, color: [red, blue],
material: {not: metal}, region: left}``. Missing attributes are unconstrained.

The same formula objects are used for three things:

* checking a finished scene (``evaluate`` on a :class:`ConcreteWorld`),
* planning which objects must be placed to satisfy a rule (``plan``),
* proving that a plan already implies another class' rule (``evaluate`` on an
  :class:`AbstractWorld`), which is how classes whose rule is contained in
  another class' rule are handled.

Nothing in this module depends on Blender.
"""

from __future__ import annotations

import enum
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

ATTRIBUTES = ("shape", "size", "color", "material")
QUADRANTS = ("front-left", "front-right", "behind-left", "behind-right")

# Region names accepted in patterns and the quadrants they cover. "top" and
# "bottom" are the legacy CLEVR-Hans names for behind and front.
_REGION_AXES = {
    "left": {"front-left", "behind-left"},
    "right": {"front-right", "behind-right"},
    "front": {"front-left", "front-right"},
    "bottom": {"front-left", "front-right"},
    "behind": {"behind-left", "behind-right"},
    "back": {"behind-left", "behind-right"},
    "top": {"behind-left", "behind-right"},
}

SPATIAL_RELATIONS = {"left": "right", "right": "left", "front": "behind", "behind": "front"}
_RELATION_ALIASES = {
    "left_of": "left",
    "right_of": "right",
    "in_front_of": "front",
    "front_of": "front",
    "behind_of": "behind",
}
ATTRIBUTE_RELATIONS = tuple(f"{kind}_{attr}" for kind in ("same", "different") for attr in ATTRIBUTES)


class RuleError(ValueError):
    """Raised for malformed or inconsistent rules."""


# --------------------------------------------------------------------------- #
# Vocabulary and patterns
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Vocabulary:
    """The attribute values that exist, taken from ``properties.json``."""

    shapes: tuple[str, ...]
    sizes: tuple[str, ...]
    colors: tuple[str, ...]
    materials: tuple[str, ...]

    @classmethod
    def from_properties(cls, properties: Mapping[str, Any]) -> "Vocabulary":
        return cls(
            shapes=tuple(properties["shapes"]),
            sizes=tuple(properties["sizes"]),
            colors=tuple(properties["colors"]),
            materials=tuple(properties["materials"]),
        )

    def domain(self, attr: str) -> tuple[str, ...]:
        if attr == "region":
            return QUADRANTS
        return {"shape": self.shapes, "size": self.sizes, "color": self.colors, "material": self.materials}[attr]


@dataclass(frozen=True)
class Pattern:
    """Allowed values per constrained attribute (attributes not listed are free)."""

    allowed: tuple[tuple[str, frozenset[str]], ...] = ()

    def get(self, attr: str) -> frozenset[str] | None:
        for a, values in self.allowed:
            if a == attr:
                return values
        return None

    def matches(self, obj: Mapping[str, Any]) -> bool:
        return all(obj[a] in values for a, values in self.allowed)

    def implied_by(self, domains: Mapping[str, frozenset[str]], vocab: Vocabulary) -> bool:
        """True if every object whose attributes lie in ``domains`` matches."""
        for a, values in self.allowed:
            dom = domains.get(a)
            if dom is None:
                dom = frozenset(vocab.domain(a))
            if not dom <= values:
                return False
        return True

    def choices(self, attr: str, vocab: Vocabulary) -> tuple[str, ...]:
        allowed = self.get(attr)
        full = vocab.domain(attr)
        return full if allowed is None else tuple(v for v in full if v in allowed)

    def domains(self, vocab: Vocabulary) -> dict[str, frozenset[str]]:
        return {a: frozenset(self.choices(a, vocab)) for a in (*ATTRIBUTES, "region")}

    def to_data(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for a, values in self.allowed:
            out[a] = sorted(values) if len(values) > 1 else next(iter(values))
        return out


ANY_OBJECT = Pattern()


def parse_pattern(data: Any, vocab: Vocabulary, path: str) -> Pattern:
    if data is None:
        return ANY_OBJECT
    if not isinstance(data, Mapping):
        raise RuleError(f"{path}: an object pattern must be a mapping, got {data!r}")
    allowed: list[tuple[str, frozenset[str]]] = []
    for key, value in data.items():
        attr = "region" if key in ("region", "general_position") else key
        if attr not in (*ATTRIBUTES, "region"):
            raise RuleError(
                f"{path}: unknown attribute {key!r}; expected one of {', '.join((*ATTRIBUTES, 'region'))}"
            )
        values = _parse_values(value, attr, vocab, f"{path}.{key}")
        if values is None:
            continue
        if not values:
            raise RuleError(f"{path}.{key}: no value is allowed, so nothing can match")
        allowed.append((attr, values))
    allowed.sort()
    return Pattern(tuple(allowed))


def _parse_values(value: Any, attr: str, vocab: Vocabulary, path: str) -> frozenset[str] | None:
    full = frozenset(vocab.domain(attr))
    if value is None or value == "" or value == "*" or value == "any":
        return None
    if isinstance(value, Mapping):
        if set(value) != {"not"}:
            raise RuleError(f"{path}: expected a value, a list of values or {{not: ...}}, got {value!r}")
        excluded = _parse_values(value["not"], attr, vocab, path + ".not")
        return full - (excluded if excluded is not None else full)
    items = value if isinstance(value, (list, tuple)) else [value]
    out: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise RuleError(f"{path}: expected a string, got {item!r}")
        out |= _resolve_value(item, attr, vocab, path)
    return frozenset(out)


def _resolve_value(item: str, attr: str, vocab: Vocabulary, path: str) -> set[str]:
    if attr != "region":
        if item not in vocab.domain(attr):
            raise RuleError(f"{path}: unknown {attr} {item!r}; known: {', '.join(vocab.domain(attr))}")
        return {item}
    words = item.replace("-", " ").replace("_", " ").split()
    if not words:
        raise RuleError(f"{path}: empty region")
    quadrants = set(QUADRANTS)
    for word in words:
        if word not in _REGION_AXES:
            raise RuleError(f"{path}: unknown region {item!r}; use left, right, front, behind or e.g. 'front left'")
        quadrants &= _REGION_AXES[word]
    if not quadrants:
        raise RuleError(f"{path}: region {item!r} is empty")
    return quadrants


# --------------------------------------------------------------------------- #
# Worlds: what formulas are evaluated against
# --------------------------------------------------------------------------- #


class ConcreteWorld:
    """A placed scene. Each object is a dict with the four attributes, its
    ``region`` quadrant, and camera-aligned ground coordinates ``rx`` (to the
    right) and ``fy`` (towards the camera)."""

    abstract = False

    def __init__(self, objects: Sequence[Mapping[str, Any]], eps: float = 0.2):
        self.objects = objects
        self.eps = eps

    def __len__(self) -> int:
        return len(self.objects)

    def match(self, i: int, pattern: Pattern) -> bool:
        return pattern.matches(self.objects[i])

    def relation(self, i: int, rel: str, j: int) -> bool:
        a, b = self.objects[i], self.objects[j]
        if rel == "left":
            return b["rx"] - a["rx"] > self.eps
        if rel == "right":
            return a["rx"] - b["rx"] > self.eps
        if rel == "front":
            return a["fy"] - b["fy"] > self.eps
        if rel == "behind":
            return b["fy"] - a["fy"] > self.eps
        kind, attr = rel.split("_", 1)
        same = a[attr] == b[attr]
        return same if kind == "same" else not same


class AbstractWorld:
    """Objects that are only known by their possible attribute values plus a set
    of relations that are guaranteed. Used to prove that every scene built from a
    plan satisfies a formula, whatever the free attributes turn out to be."""

    abstract = True

    def __init__(self, domains: Sequence[Mapping[str, frozenset[str]]], relations: Iterable[tuple[int, str, int]],
                 vocab: Vocabulary):
        self.domains = domains
        self.vocab = vocab
        self.relations = set()
        for i, rel, j in relations:
            self.relations.add((i, rel, j))
            self.relations.add((j, _inverse(rel), i))

    def __len__(self) -> int:
        return len(self.domains)

    def match(self, i: int, pattern: Pattern) -> bool:
        return pattern.implied_by(self.domains[i], self.vocab)

    def relation(self, i: int, rel: str, j: int) -> bool:
        if (i, rel, j) in self.relations:
            return True
        if rel in SPATIAL_RELATIONS:
            return False
        kind, attr = rel.split("_", 1)
        a, b = self.domains[i][attr], self.domains[j][attr]
        if kind == "same":
            return len(a) == 1 and a == b
        return not (a & b)


def _inverse(rel: str) -> str:
    return SPATIAL_RELATIONS.get(rel, rel)


# --------------------------------------------------------------------------- #
# Formulas
# --------------------------------------------------------------------------- #


class Polarity(enum.Enum):
    """How a formula reacts to adding objects to a scene.

    MONOTONE formulas stay true once true (exists, count with a minimum);
    ANTITONE formulas stay false once false (forall, none, count with a maximum).
    Both kinds can be checked while a scene is being built; MIXED ones only at the end.
    """

    MONOTONE = "monotone"
    ANTITONE = "antitone"
    MIXED = "mixed"

    def flip(self) -> "Polarity":
        return {Polarity.MONOTONE: Polarity.ANTITONE, Polarity.ANTITONE: Polarity.MONOTONE}.get(self, self)


def _combine(polarities: Iterable[Polarity]) -> Polarity:
    ps = set(polarities)
    if not ps:
        return Polarity.MONOTONE
    return ps.pop() if len(ps) == 1 else Polarity.MIXED


@dataclass
class Plan:
    """Objects that must be placed for a formula to hold, and their relations."""

    patterns: list[Pattern] = field(default_factory=list)
    relations: list[tuple[int, str, int]] = field(default_factory=list)
    choices: list[int] = field(default_factory=list)  # branch taken at each weighted ``any``

    def extend(self, other: "Plan") -> None:
        offset = len(self.patterns)
        self.patterns.extend(other.patterns)
        self.relations.extend((i + offset, r, j + offset) for i, r, j in other.relations)
        self.choices.extend(other.choices)

    def abstract_world(self, vocab: Vocabulary) -> AbstractWorld:
        return AbstractWorld([p.domains(vocab) for p in self.patterns], self.relations, vocab)


class Formula:
    polarity: Polarity = Polarity.MIXED

    def evaluate(self, world: ConcreteWorld | AbstractWorld) -> bool:
        raise NotImplementedError

    def plan(self, rng: random.Random, vocab: Vocabulary, base: Plan | None = None) -> Plan:
        """Additional objects (beyond those already in ``base``) that make the
        formula true. Constraint-like formulas (forall, none, not, if) add
        nothing and are enforced by rejection instead."""
        return Plan()

    def to_data(self) -> Any:
        raise NotImplementedError


@dataclass
class Exists(Formula):
    names: list[str]
    patterns: list[Pattern]
    relations: list[tuple[int, str, int]]
    polarity = Polarity.MONOTONE

    def __post_init__(self) -> None:
        self._rels_by_var: list[list[tuple[int, str, int]]] = [[] for _ in self.patterns]
        for rel in self.relations:
            i, _, j = rel
            self._rels_by_var[max(i, j)].append(rel)

    def evaluate(self, world) -> bool:
        return self.witness(world) is not None

    def witness(self, world) -> list[int] | None:
        """Indices of scene objects bound to each variable, or None."""
        n = len(world)
        if len(self.patterns) > n:
            return None
        candidates = [[i for i in range(n) if world.match(i, p)] for p in self.patterns]
        if any(not c for c in candidates):
            return None
        assignment: list[int] = [-1] * len(self.patterns)
        used: set[int] = set()

        def search(var: int) -> bool:
            if var == len(self.patterns):
                return True
            for obj in candidates[var]:
                if obj in used:
                    continue
                assignment[var] = obj
                if all(world.relation(assignment[i], r, assignment[j]) for i, r, j in self._rels_by_var[var]):
                    used.add(obj)
                    if search(var + 1):
                        return True
                    used.discard(obj)
            assignment[var] = -1
            return False

        return assignment if search(0) else None

    def plan(self, rng: random.Random, vocab: Vocabulary, base: Plan | None = None) -> Plan:
        if base is not None and base.patterns and self.evaluate(base.abstract_world(vocab)):
            return Plan()  # already guaranteed by objects planned for another part of the rule
        return Plan(list(self.patterns), list(self.relations))

    def to_data(self) -> Any:
        out: dict[str, Any] = {"exists": {n: p.to_data() for n, p in zip(self.names, self.patterns)}}
        if self.relations:
            out["where"] = [[self.names[i], r, self.names[j]] for i, r, j in self.relations]
        return out


@dataclass
class Count(Formula):
    pattern: Pattern
    min: int | None
    max: int | None

    def __post_init__(self) -> None:
        if self.max is None:
            self.polarity = Polarity.MONOTONE
        elif not self.min:
            self.polarity = Polarity.ANTITONE
        else:
            self.polarity = Polarity.MIXED

    def evaluate(self, world) -> bool:
        if world.abstract and self.max is not None:
            return False
        n = sum(1 for i in range(len(world)) if world.match(i, self.pattern))
        return (self.min is None or n >= self.min) and (self.max is None or n <= self.max)

    def plan(self, rng: random.Random, vocab: Vocabulary, base: Plan | None = None) -> Plan:
        have = 0
        if base is not None:
            have = sum(1 for p in base.patterns if self.pattern.implied_by(p.domains(vocab), vocab))
        return Plan([self.pattern] * max(0, (self.min or 0) - have))

    def to_data(self) -> Any:
        out: dict[str, Any] = {"count": self.pattern.to_data()}
        if self.min is not None:
            out["min"] = self.min
        if self.max is not None:
            out["max"] = self.max
        return out


@dataclass
class ForAll(Formula):
    each: Pattern
    then: Pattern
    polarity = Polarity.ANTITONE

    def evaluate(self, world) -> bool:
        if world.abstract:
            return False
        return all(not world.match(i, self.each) or world.match(i, self.then) for i in range(len(world)))

    def to_data(self) -> Any:
        return {"forall": self.each.to_data(), "then": self.then.to_data()}


@dataclass
class Not(Formula):
    child: Formula

    def __post_init__(self) -> None:
        self.polarity = self.child.polarity.flip()

    def evaluate(self, world) -> bool:
        if world.abstract:
            return False
        return not self.child.evaluate(world)

    def to_data(self) -> Any:
        return {"not": self.child.to_data()}


@dataclass
class All(Formula):
    children: list[Formula]

    def __post_init__(self) -> None:
        self.polarity = _combine(c.polarity for c in self.children)

    def evaluate(self, world) -> bool:
        return all(c.evaluate(world) for c in self.children)

    def plan(self, rng: random.Random, vocab: Vocabulary, base: Plan | None = None) -> Plan:
        acc = Plan()
        if base is not None:
            acc.extend(base)
        added = Plan()
        for child in self.children:
            extra = child.plan(rng, vocab, acc)
            acc.extend(extra)
            added.extend(extra)
        return added

    def conjuncts(self) -> list[Formula]:
        out: list[Formula] = []
        for child in self.children:
            out.extend(child.conjuncts() if isinstance(child, All) else [child])
        return out

    def to_data(self) -> Any:
        return {"all": [c.to_data() for c in self.children]}


@dataclass
class Any_(Formula):
    children: list[Formula]
    weights: list[float] | None = None

    def __post_init__(self) -> None:
        self.polarity = _combine(c.polarity for c in self.children)

    def evaluate(self, world) -> bool:
        return any(c.evaluate(world) for c in self.children)

    def plan(self, rng: random.Random, vocab: Vocabulary, base: Plan | None = None) -> Plan:
        idx = rng.choices(range(len(self.children)), weights=self.weights)[0]
        plan = self.children[idx].plan(rng, vocab, base)
        plan.choices.insert(0, idx)
        return plan

    def to_data(self) -> Any:
        out: dict[str, Any] = {"any": [c.to_data() for c in self.children]}
        if self.weights is not None:
            out["weights"] = self.weights
        return out


@dataclass
class If(Formula):
    cond: Formula
    then: Formula
    otherwise: Formula | None = None

    def __post_init__(self) -> None:
        parts = [self.cond.polarity.flip(), self.then.polarity]
        if self.otherwise is not None:
            parts += [self.cond.polarity, self.otherwise.polarity]
        self.polarity = _combine(parts)

    def evaluate(self, world) -> bool:
        if world.abstract:
            return False
        if self.cond.evaluate(world):
            return self.then.evaluate(world)
        return self.otherwise.evaluate(world) if self.otherwise is not None else True

    def to_data(self) -> Any:
        out = {"if": self.cond.to_data(), "then": self.then.to_data()}
        if self.otherwise is not None:
            out["else"] = self.otherwise.to_data()
        return out


TRUE = All([])


def conjuncts(formula: Formula) -> list[Formula]:
    return formula.conjuncts() if isinstance(formula, All) else [formula]


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

_FORMULA_KEYS = ("exists", "count", "forall", "none", "all", "any", "not", "if")
_ALLOWED_EXTRA = {
    "exists": {"where"},
    "count": {"min", "max", "exactly"},
    "forall": {"then"},
    "none": set(),
    "all": set(),
    "any": {"weights"},
    "not": set(),
    "if": {"then", "else"},
}


def parse_formula(data: Any, vocab: Vocabulary, path: str = "rule") -> Formula:
    if isinstance(data, list):
        # A bare list is shorthand for "all of these"
        return All([parse_formula(d, vocab, f"{path}[{i}]") for i, d in enumerate(data)])
    if not isinstance(data, Mapping):
        raise RuleError(f"{path}: a rule must be a mapping with one of {', '.join(_FORMULA_KEYS)}, got {data!r}")
    keys = [k for k in _FORMULA_KEYS if k in data]
    if len(keys) != 1:
        raise RuleError(f"{path}: a rule needs exactly one of {', '.join(_FORMULA_KEYS)}; got keys {sorted(data)}")
    kind = keys[0]
    extra = set(data) - {kind} - _ALLOWED_EXTRA[kind]
    if extra:
        raise RuleError(f"{path}: unexpected keys {sorted(extra)} for '{kind}'")
    body = data[kind]
    sub = f"{path}.{kind}"

    if kind == "exists":
        return _parse_exists(body, data.get("where") or [], vocab, sub, path)
    if kind == "count":
        pattern = parse_pattern(body, vocab, sub)
        lo, hi = data.get("min"), data.get("max")
        if "exactly" in data:
            if lo is not None or hi is not None:
                raise RuleError(f"{path}: use either 'exactly' or 'min'/'max'")
            lo = hi = data["exactly"]
        for name, v in (("min", lo), ("max", hi)):
            if v is not None and (not isinstance(v, int) or v < 0):
                raise RuleError(f"{path}.{name}: expected a non-negative integer, got {v!r}")
        if lo is None and hi is None:
            raise RuleError(f"{path}: 'count' needs min, max or exactly")
        if lo is not None and hi is not None and lo > hi:
            raise RuleError(f"{path}: min ({lo}) is larger than max ({hi})")
        if lo and hi is not None:
            # Split so that the maximum can be checked while objects are being placed
            return All([Count(pattern, lo, None), Count(pattern, None, hi)])
        return Count(pattern, lo, hi)
    if kind == "forall":
        if "then" not in data:
            raise RuleError(f"{path}: 'forall' needs a 'then' pattern")
        return ForAll(parse_pattern(body, vocab, sub), parse_pattern(data["then"], vocab, f"{path}.then"))
    if kind == "none":
        return Count(parse_pattern(body, vocab, sub), None, 0)
    if kind == "not":
        return Not(parse_formula(body, vocab, sub))
    if kind == "all":
        if not isinstance(body, list):
            raise RuleError(f"{sub}: expected a list of rules")
        return All([parse_formula(d, vocab, f"{sub}[{i}]") for i, d in enumerate(body)])
    if kind == "any":
        if not isinstance(body, list) or not body:
            raise RuleError(f"{sub}: expected a non-empty list of rules")
        weights = data.get("weights")
        if weights is not None:
            if len(weights) != len(body) or any(not isinstance(w, (int, float)) or w < 0 for w in weights) \
                    or sum(weights) <= 0:
                raise RuleError(f"{path}.weights: need one non-negative number per alternative")
            weights = [float(w) for w in weights]
        return Any_([parse_formula(d, vocab, f"{sub}[{i}]") for i, d in enumerate(body)], weights)
    if kind == "if":
        if "then" not in data:
            raise RuleError(f"{path}: 'if' needs a 'then' rule")
        otherwise = parse_formula(data["else"], vocab, f"{path}.else") if "else" in data else None
        return If(parse_formula(body, vocab, sub), parse_formula(data["then"], vocab, f"{path}.then"), otherwise)
    raise AssertionError(kind)


def _parse_exists(body: Any, where: Any, vocab: Vocabulary, sub: str, path: str) -> Exists:
    if isinstance(body, Mapping):
        names = [str(k) for k in body]
        patterns = [parse_pattern(v, vocab, f"{sub}.{k}") for k, v in body.items()]
    elif isinstance(body, list):
        names = [str(i) for i in range(len(body))]
        patterns = [parse_pattern(v, vocab, f"{sub}[{i}]") for i, v in enumerate(body)]
    else:
        raise RuleError(f"{sub}: expected a mapping of name -> pattern or a list of patterns")
    if not patterns:
        raise RuleError(f"{sub}: needs at least one object")
    index = {n: i for i, n in enumerate(names)}
    relations: list[tuple[int, str, int]] = []
    if not isinstance(where, list):
        raise RuleError(f"{path}.where: expected a list of [object, relation, object]")
    for k, item in enumerate(where):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise RuleError(f"{path}.where[{k}]: expected [object, relation, object], got {item!r}")
        a, rel, b = (str(x) for x in item)
        rel = _RELATION_ALIASES.get(rel, rel)
        if rel not in SPATIAL_RELATIONS and rel not in ATTRIBUTE_RELATIONS:
            raise RuleError(f"{path}.where[{k}]: unknown relation {rel!r}; known: "
                            f"{', '.join((*SPATIAL_RELATIONS, *ATTRIBUTE_RELATIONS))}")
        for name in (a, b):
            if name not in index:
                raise RuleError(f"{path}.where[{k}]: {name!r} is not an object of this 'exists' ({', '.join(names)})")
        if a == b:
            raise RuleError(f"{path}.where[{k}]: an object cannot be related to itself")
        relations.append((index[a], rel, index[b]))
    return Exists(names, patterns, relations)


# --------------------------------------------------------------------------- #
# Legacy CLEVR-Hans JSON rules
# --------------------------------------------------------------------------- #


def legacy_class_to_data(class_set: Any) -> dict[str, Any]:
    """Convert one class of a legacy ``*Classes_*.json`` file to the new syntax.

    A list of object dicts becomes an ``exists``; a dict of variations with
    probabilities (``{"a": {"0.9": [...]}, "b": {"0.1": [...]}}``) becomes a
    weighted ``any``. Legacy ``relationships`` (``obj i: {behind: [j]}`` meaning
    "object j is behind object i") become ``where`` triples.
    """
    if isinstance(class_set, Mapping):
        alternatives, weights = [], []
        for variation in class_set.values():
            (prob, objs), = variation.items()
            alternatives.append(legacy_class_to_data(objs))
            weights.append(float(prob))
        return {"any": alternatives, "weights": weights}
    objects: dict[str, Any] = {}
    where: list[list[str]] = []
    for i, obj in enumerate(class_set):
        pattern = {k: v for k, v in obj.items() if k in ATTRIBUTES and v}
        if obj.get("general_position"):
            pattern["region"] = obj["general_position"]
        objects[f"o{i}"] = pattern
        for rel, others in (obj.get("relationships") or {}).items():
            for j in others or []:
                where.append([f"o{j}", rel, f"o{i}"])
    out: dict[str, Any] = {"exists": objects}
    if where:
        # Legacy files state each relation from both sides; keep one of each.
        seen, unique = set(), []
        for a, rel, b in where:
            key = frozenset({(a, rel, b), (b, SPATIAL_RELATIONS.get(rel, rel), a)})
            if key not in seen:
                seen.add(key)
                unique.append([a, rel, b])
        out["where"] = unique
    return out
