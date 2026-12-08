"""Object properties: shapes, colors, materials and sizes.

``properties`` in a config is either a path to a JSON/YAML file or an inline
mapping. Each category it defines (``shapes``, ``colors``, ``materials``,
``sizes``) replaces the built-in one; categories it leaves out keep the
built-in values from ``assets/properties.json``.

The result is normalized into plain JSON data (absolute paths, explicit
``source``) that the Blender renderer consumes:

* shapes:    ``{"source": "blend", "file", "object"}``, ``{"source": "mesh", "file"}``
             (OBJ/STL/PLY/glTF/FBX) or ``{"source": "primitive", "primitive", "args"}``,
             each with ``normalize``, ``smooth`` and ``rotate``;
* materials: ``{"source": "node_group", "file", "node_group"}`` or
             ``{"source": "principled", "inputs"}``;
* colors:    ``[r, g, b]`` in 0..255;
* sizes:     object radius in Blender units.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .rules import RuleError

CATEGORIES = ("shapes", "colors", "materials", "sizes")
MESH_SUFFIXES = (".obj", ".stl", ".ply", ".glb", ".gltf", ".fbx")
PRIMITIVES = ("cube", "cylinder", "cone", "torus", "uv_sphere", "ico_sphere", "monkey")
SHAPE_OPTIONS = {"normalize", "smooth", "rotate"}


def load_properties(spec: Any, base_dir: Path, assets_dir: Path) -> dict[str, Any]:
    """Merge ``spec`` (path, mapping or None) over the built-in properties and normalize."""
    builtin_file = assets_dir / "properties.json"
    builtin = json.loads(builtin_file.read_text())
    merged = {k: (builtin[k], assets_dir) for k in CATEGORIES}  # category -> (data, dir for relative paths)
    where = "properties"
    if spec:
        if isinstance(spec, (str, Path)):
            path = Path(spec).expanduser()
            path = path if path.is_absolute() else (base_dir / path).resolve()
            where = str(path)
            data, data_dir = _read(path), path.parent
        elif isinstance(spec, Mapping):
            data, data_dir = spec, base_dir
        else:
            raise RuleError("properties: expected a file path or a mapping")
        unknown = set(data) - set(CATEGORIES)
        if unknown:
            raise RuleError(f"{where}: unknown keys {sorted(unknown)}; known: {list(CATEGORIES)}")
        for k in CATEGORIES:
            if k in data:
                merged[k] = (data[k], data_dir)
    out = {}
    for k in CATEGORIES:
        data, data_dir = merged[k]
        if not isinstance(data, Mapping) or not data:
            raise RuleError(f"{where}.{k}: expected a non-empty mapping name -> definition")
        norm = {"shapes": _shape, "colors": _color, "materials": _material, "sizes": _size}[k]
        out[k] = {str(name): norm(v, data_dir, assets_dir, f"{where}.{k}.{name}") for name, v in data.items()}
    return out


def _read(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise RuleError(f"properties: file not found: {path}")
    if path.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(path.read_text()) or {}
    return json.loads(path.read_text())


def _file(p: Any, base: Path, where: str) -> str:
    path = Path(str(p)).expanduser()
    path = path if path.is_absolute() else (base / path).resolve()
    if not path.is_file():
        raise RuleError(f"{where}: file not found: {path}")
    return str(path)


def _shape(v: Any, base: Path, assets: Path, where: str) -> dict[str, Any]:
    if isinstance(v, str):
        if Path(v).suffix.lower() in (".blend", *MESH_SUFFIXES):
            v = {"file": v}
        else:  # built-in: assets/shapes/<name>.blend with an object <name> spanning [-1, 1]
            return {"source": "blend", "file": _file(assets / "shapes" / f"{v}.blend", base, where),
                    "object": v, "normalize": False, "smooth": None, "rotate": [0.0, 0.0, 0.0]}
    if not isinstance(v, Mapping):
        raise RuleError(f"{where}: expected a built-in name, a file or a mapping")
    v = dict(v)
    opts = {"normalize": bool(v.pop("normalize", True)), "smooth": v.pop("smooth", "auto"),
            "rotate": [float(a) for a in v.pop("rotate", [0, 0, 0])]}
    if opts["smooth"] not in ("auto", True, False):
        raise RuleError(f"{where}.smooth: expected auto, true or false")
    if len(opts["rotate"]) != 3:
        raise RuleError(f"{where}.rotate: expected [x, y, z] in degrees")
    if "primitive" in v:
        prim = v.pop("primitive")
        if prim not in PRIMITIVES:
            raise RuleError(f"{where}.primitive: {prim!r} is not one of {list(PRIMITIVES)}")
        return {"source": "primitive", "primitive": prim, "args": v, **opts}
    if "file" not in v:
        raise RuleError(f"{where}: needs 'primitive' or 'file'")
    path = _file(v.pop("file"), base, where)
    suffix = Path(path).suffix.lower()
    if suffix == ".blend":
        obj = v.pop("object", None)
        out = {"source": "blend", "file": path, "object": obj, **opts}
    elif suffix in MESH_SUFFIXES:
        out = {"source": "mesh", "file": path, **opts}
    else:
        raise RuleError(f"{where}: unsupported file type {suffix!r}; use .blend or one of {list(MESH_SUFFIXES)}")
    if v:
        raise RuleError(f"{where}: unknown keys {sorted(v)}")
    return out


def _material(v: Any, base: Path, assets: Path, where: str) -> dict[str, Any]:
    if isinstance(v, str):
        if Path(v).suffix.lower() == ".blend":
            v = {"file": v}
        else:  # built-in: assets/materials/<name>.blend with a node group <name>
            return {"source": "node_group", "file": _file(assets / "materials" / f"{v}.blend", base, where),
                    "node_group": v}
    if not isinstance(v, Mapping):
        raise RuleError(f"{where}: expected a built-in name, a .blend file or a mapping")
    v = dict(v)
    if "principled" in v:
        inputs = v.pop("principled") or {}
        if not isinstance(inputs, Mapping):
            raise RuleError(f"{where}.principled: expected a mapping input -> value")
        out = {"source": "principled", "inputs": dict(inputs)}
    elif "file" in v:
        path = _file(v.pop("file"), base, where)
        out = {"source": "node_group", "file": path, "node_group": v.pop("node_group", Path(path).stem)}
    else:
        raise RuleError(f"{where}: needs 'principled' or 'file'")
    if v:
        raise RuleError(f"{where}: unknown keys {sorted(v)}")
    return out


def _color(v: Any, base: Path, assets: Path, where: str) -> list[int]:
    if isinstance(v, str) and v.startswith("#") and len(v) == 7:
        try:
            return [int(v[i:i + 2], 16) for i in (1, 3, 5)]
        except ValueError:
            pass
    elif isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(c, (int, float)) and 0 <= c <= 255 for c in v):
        return [int(round(c)) for c in v]
    raise RuleError(f"{where}: expected [r, g, b] in 0..255 or '#rrggbb', got {v!r}")


def _size(v: Any, base: Path, assets: Path, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise RuleError(f"{where}: expected a positive number (object radius), got {v!r}")
    return float(v)
