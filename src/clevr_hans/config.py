"""Dataset configuration files (YAML or JSON)."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .rules import Formula, RuleError, Vocabulary, legacy_class_to_data, parse_formula
from .sampler import ClassSpec, SceneSampler, SceneSettings

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
GT_VARIANT = "gt"


@dataclass
class RenderSettings:
    width: int = 480
    height: int = 320
    # auto picks the best GPU backend (OptiX > CUDA > HIP > oneAPI > Metal) and falls back to CPU.
    device: str = "auto"
    samples: int = 64
    adaptive_threshold: float = 0.02  # 0 disables adaptive sampling
    denoise: bool = True
    denoiser: str = "auto"  # auto | openimagedenoise | optix
    max_bounces: int = 4
    diffuse_bounces: int = 2
    glossy_bounces: int = 4
    transmission_bounces: int = 0
    transparent_max_bounces: int = 8
    caustics: bool = False
    blur_glossy: float = 2.0
    light_tree: bool = True
    persistent_data: bool = True
    color_mode: str = "RGB"  # RGB or RGBA
    png_compression: int = 15
    threads: int = 0  # CPU threads per worker, 0 = automatic
    min_pixels_per_object: int = 200  # visible pixels per object at 480x320 (scaled with resolution)


@dataclass
class SplitSpec:
    name: str
    images_per_class: int
    variants: list[tuple[str, float]]

    def variant_for(self, index: int) -> str:
        """Variant used for the ``index``-th image of a class (first fraction first)."""
        for name, count in self.variant_counts():
            if index < count:
                return name
            index -= count
        return self.variants[-1][0]

    def variant_counts(self) -> list[tuple[str, int]]:
        n = self.images_per_class
        total = sum(f for _, f in self.variants)
        raw = [(name, n * f / total) for name, f in self.variants]
        counts = [math.floor(x) for _, x in raw]
        order = sorted(range(len(raw)), key=lambda i: raw[i][1] - counts[i], reverse=True)
        for i in order[: n - sum(counts)]:
            counts[i] += 1
        return [(name, c) for (name, _), c in zip(raw, counts)]


@dataclass
class DatasetConfig:
    name: str
    seed: int
    assets_dir: Path
    properties: dict[str, Any]
    vocab: Vocabulary
    scene: SceneSettings
    render: RenderSettings
    classes: list[ClassSpec]
    constraints: list[Formula]
    splits: dict[str, SplitSpec]
    filename_prefix: str
    output_dir: Path
    raw: dict[str, Any] = field(repr=False)
    base_dir: Path = field(repr=False)

    def sampler(self, directions=None) -> SceneSampler:
        return SceneSampler(self.vocab, self.properties, self.classes, self.scene, self.constraints, directions)

    def class_info(self) -> list[dict[str, Any]]:
        return [{"id": c.id, "name": c.name, "rule": c.rule.to_data(),
                 "variants": {k: v.to_data() for k, v in c.variants.items()}} for c in self.classes]


def load_config(path: str | Path) -> DatasetConfig:
    path = Path(path)
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise SystemExit("YAML configs need PyYAML: pip install pyyaml (or use a .json config)") from e
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    return config_from_data(data, path.resolve().parent)


def config_from_data(data: Mapping[str, Any], base_dir: str | Path) -> DatasetConfig:
    base_dir = Path(base_dir)
    raw = copy.deepcopy(dict(data))
    known = {"name", "seed", "assets", "properties", "scene", "render", "classes", "splits", "constraints",
             "filename_prefix", "output_dir"}
    unknown = set(raw) - known
    if unknown:
        raise RuleError(f"config: unknown top-level keys {sorted(unknown)}; known: {sorted(known)}")

    assets_dir = _resolve(raw.get("assets"), base_dir) or ASSETS_DIR
    props_path = _resolve(raw.get("properties"), base_dir) or assets_dir / "properties.json"
    properties = json.loads(Path(props_path).read_text())
    vocab = Vocabulary.from_properties(properties)

    scene = _dataclass_from(SceneSettings, raw.get("scene") or {}, "scene")
    render = _dataclass_from(RenderSettings, raw.get("render") or {}, "render")

    classes_data = raw.get("classes")
    if not classes_data:
        raise RuleError("config: 'classes' must list at least one class")
    classes = []
    for i, c in enumerate(classes_data):
        if "rule" not in c:
            raise RuleError(f"classes[{i}]: missing 'rule'")
        extra = set(c) - {"name", "rule", "variants", "description"}
        if extra:
            raise RuleError(f"classes[{i}]: unknown keys {sorted(extra)}")
        name = str(c.get("name", f"class_{i}"))
        variants = {str(k): parse_formula(v, vocab, f"classes[{i}].variants.{k}")
                    for k, v in (c.get("variants") or {}).items()}
        if GT_VARIANT in variants:
            raise RuleError(f"classes[{i}].variants: '{GT_VARIANT}' is reserved for the ground-truth rule")
        classes.append(ClassSpec(i, name, parse_formula(c["rule"], vocab, f"classes[{i}].rule"), variants))

    constraints = [parse_formula(f, vocab, f"constraints[{i}]") for i, f in enumerate(raw.get("constraints") or [])]

    known_variants = {GT_VARIANT} | {v for c in classes for v in c.variants}
    splits = {}
    for name, s in (raw.get("splits") or {"test": {"images_per_class": 10}}).items():
        s = s or {}
        extra = set(s) - {"images_per_class", "variant"}
        if extra:
            raise RuleError(f"splits.{name}: unknown keys {sorted(extra)}")
        variant = s.get("variant", GT_VARIANT)
        mix = [(variant, 1.0)] if isinstance(variant, str) else [(str(k), float(v)) for k, v in variant.items()]
        for v, frac in mix:
            if v not in known_variants:
                raise RuleError(f"splits.{name}: unknown variant {v!r}; known: {sorted(known_variants)}")
            if frac < 0:
                raise RuleError(f"splits.{name}: negative fraction for {v!r}")
        splits[str(name)] = SplitSpec(str(name), int(s.get("images_per_class", 10)), mix)

    return DatasetConfig(
        name=str(raw.get("name", "clevr-hans")),
        seed=int(raw.get("seed", 0)),
        assets_dir=Path(assets_dir),
        properties=properties,
        vocab=vocab,
        scene=scene,
        render=render,
        classes=classes,
        constraints=constraints,
        splits=splits,
        filename_prefix=str(raw.get("filename_prefix", "CLEVR_Hans")),
        output_dir=_resolve(raw.get("output_dir"), base_dir) or Path("output") / _slug(raw.get("name", "dataset")),
        raw=raw,
        base_dir=base_dir,
    )


def _resolve(p: Any, base_dir: Path) -> Path | None:
    if not p:
        return None
    p = Path(p).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def _slug(s: Any) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(s)).strip("_").lower() or "dataset"


def _dataclass_from(cls, data: Mapping[str, Any], path: str):
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise RuleError(f"{path}: unknown keys {sorted(unknown)}; known: {sorted(fields)}")
    kwargs = {}
    for k, v in data.items():
        default = getattr(cls(), k)
        try:
            kwargs[k] = type(default)(v) if not isinstance(default, bool) else bool(v)
        except (TypeError, ValueError) as e:
            raise RuleError(f"{path}.{k}: expected {type(default).__name__}, got {v!r}") from e
    return cls(**kwargs)


def config_from_legacy(gt_json: str | Path, variants: Mapping[str, str | Path], name: str = "legacy") -> dict[str, Any]:
    """Build a config dict from legacy ``*Classes_*.json`` files (one ground truth + named variants)."""
    gt = json.loads(Path(gt_json).read_text())
    variant_data = {k: json.loads(Path(p).read_text()) for k, p in variants.items()}
    classes = []
    for key in sorted(gt, key=int):
        rule = legacy_class_to_data(gt[key])
        entry: dict[str, Any] = {"name": f"class_{key}", "rule": rule}
        vs = {}
        for vname, vd in variant_data.items():
            if key in vd:
                converted = legacy_class_to_data(vd[key])
                if converted != rule:
                    vs[vname] = converted
        if vs:
            entry["variants"] = vs
        classes.append(entry)
    return {"name": name, "classes": classes}
