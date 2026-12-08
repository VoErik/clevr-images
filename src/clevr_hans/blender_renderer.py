"""Rendering of sampled scenes with Blender (>= 4.2, tested with 5.3) and Cycles.

Compared to the original CLEVR script this keeps one Blender session alive per
worker and only swaps the objects between images:

* the base scene, shape meshes and materials are loaded once;
* objects are cheap linked duplicates of the cached meshes;
* one material per (material, color) pair is created once and reused;
* visibility check, instance masks and the image need two renders: a 1-sample
  "index" render (every object emits its own index, read back from a float
  EXR) and the final render on the GPU with adaptive sampling + denoising.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from . import masks
from .sampler import SampledScene, ground_directions

GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")
LIGHTS = ("Lamp_Key", "Lamp_Fill", "Lamp_Back")


class BlenderRenderer:
    def __init__(self, assets_dir: str | Path, properties: Mapping[str, Any], render: Mapping[str, Any],
                 log=print):
        self.cfg = dict(render)
        self.log = log
        assets = Path(assets_dir)
        self.properties = properties
        bpy.ops.wm.open_mainfile(filepath=str(assets / "base_scene.blend"))
        self.scene = bpy.context.scene
        self.view_layer = self.scene.view_layers[0]
        self.collection = self.scene.collection
        self.camera = self.scene.objects["Camera"]
        self.view_layer.update()
        self.base_locations = {name: self.scene.objects[name].location.copy() for name in ("Camera", *LIGHTS)}
        self.directions = ground_directions([list(r) for r in self.camera.matrix_world.to_3x3()])

        self._load_node_groups(assets / "materials", properties["materials"].values())
        self.meshes = self._load_meshes(assets / "shapes", properties["shapes"])
        self.mesh_vertices = {k: self._vertices(m) for k, m in self.meshes.items()}
        self.materials: dict[tuple[str, str], bpy.types.Material] = {}
        self.index_material = self._make_index_material()
        self.objects: list[bpy.types.Object] = []
        # The threshold is given for 480x320 images (as in CLEVR); scale it with the image area.
        area = self.cfg["width"] * self.cfg["height"] / (480 * 320)
        self.min_pixels = max(1, round(self.cfg["min_pixels_per_object"] * area))
        self.device = self._configure_device(str(self.cfg["device"]).lower())
        self._configure_render()
        fd, self._index_path = tempfile.mkstemp(suffix=".exr", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        os.close(fd)

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _load_node_groups(self, material_dir: Path, names) -> None:
        for name in names:
            with bpy.data.libraries.load(str(material_dir / f"{name}.blend")) as (src, dst):
                if name not in src.node_groups:
                    raise RuntimeError(f"{material_dir / name}.blend has no node group {name!r}")
                dst.node_groups = [name]

    def _load_meshes(self, shape_dir: Path, shapes: Mapping[str, str]) -> dict[str, bpy.types.Mesh]:
        meshes = {}
        for shape, filename in shapes.items():
            with bpy.data.libraries.load(str(shape_dir / f"{filename}.blend")) as (src, dst):
                dst.objects = [filename]
            obj = dst.objects[0]
            mesh = obj.data
            mesh.materials.clear()
            mesh.materials.append(None)  # one slot; the material is linked per object
            mesh.use_fake_user = True
            bpy.data.objects.remove(obj)
            meshes[shape] = mesh
        return meshes

    @staticmethod
    def _vertices(mesh) -> np.ndarray:
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        return np.c_[co.reshape(-1, 3), np.ones(len(mesh.vertices))]

    def _new_material(self, name: str) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        if mat.node_tree is None:  # Blender < 5 creates materials without nodes
            mat.use_nodes = True
        mat.node_tree.nodes.clear()
        return mat

    def _material(self, material: str, color: str) -> bpy.types.Material:
        key = (material, color)
        if key not in self.materials:
            mat = self._new_material(f"{material}_{color}")
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            out = nodes.new("ShaderNodeOutputMaterial")
            group = nodes.new("ShaderNodeGroup")
            group.node_tree = bpy.data.node_groups[self.properties["materials"][material]]
            rgba = [c / 255.0 for c in self.properties["colors"][color]] + [1.0]
            group.inputs["Color"].default_value = rgba
            links.new(group.outputs["Shader"], out.inputs["Surface"])
            self.materials[key] = mat
        return self.materials[key]

    def _make_index_material(self) -> bpy.types.Material:
        """Emission shader whose radiance equals the object's pass index."""
        mat = self._new_material("clevr_index")
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        out = nodes.new("ShaderNodeOutputMaterial")
        info = nodes.new("ShaderNodeObjectInfo")
        emit = nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        links.new(info.outputs["Object Index"], emit.inputs["Color"])
        links.new(emit.outputs["Emission"], out.inputs["Surface"])
        return mat

    def _configure_device(self, wanted: str) -> str:
        cycles = self.scene.cycles
        if wanted == "cpu":
            cycles.device = "CPU"
            return "CPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        backends = GPU_BACKENDS if wanted in ("auto", "gpu") else (wanted.upper(),)
        for backend in backends:
            try:
                prefs.compute_device_type = backend
            except TypeError:  # backend not compiled into this build / platform
                continue
            prefs.refresh_devices()
            devices = [d for d in prefs.devices if d.type == backend]
            if not devices:
                continue
            for d in prefs.devices:
                d.use = d.type == backend
            cycles.device = "GPU"
            self.log(f"Cycles device: {backend} ({', '.join(d.name for d in devices)})")
            return backend
        if wanted not in ("auto",):
            raise RuntimeError(f"No {wanted.upper()} device found; available: "
                               f"{[(d.type, d.name) for d in prefs.devices] or 'none'}")
        self.log("Cycles device: CPU (no GPU found)")
        cycles.device = "CPU"
        return "CPU"

    def _configure_render(self) -> None:
        r, c, cfg = self.scene.render, self.scene.cycles, self.cfg
        r.engine = "CYCLES"
        r.resolution_x, r.resolution_y, r.resolution_percentage = cfg["width"], cfg["height"], 100
        r.use_persistent_data = bool(cfg["persistent_data"])
        r.dither_intensity = 0.0
        r.use_compositing = False
        r.use_sequencer = False
        if cfg["threads"]:
            r.threads_mode, r.threads = "FIXED", int(cfg["threads"])
        c.max_bounces = cfg["max_bounces"]
        c.diffuse_bounces = cfg["diffuse_bounces"]
        c.glossy_bounces = cfg["glossy_bounces"]
        c.transmission_bounces = cfg["transmission_bounces"]
        c.transparent_max_bounces = cfg["transparent_max_bounces"]
        c.caustics_reflective = c.caustics_refractive = bool(cfg["caustics"])
        c.blur_glossy = cfg["blur_glossy"]
        c.use_light_tree = bool(cfg["light_tree"])
        self.scene.view_settings.view_transform = "Standard"
        self.view_layer.use_pass_object_index = False
        self._main = {
            "samples": cfg["samples"],
            "use_adaptive_sampling": cfg["adaptive_threshold"] > 0,
            "adaptive_threshold": cfg["adaptive_threshold"] or 0.01,
            "use_denoising": bool(cfg["denoise"]),
            "filter_width": 1.5,
        }
        if cfg["denoise"]:
            denoiser = str(cfg["denoiser"]).upper()
            if denoiser == "AUTO":
                denoiser = "OPTIX" if self.device == "OPTIX" else "OPENIMAGEDENOISE"
            c.denoiser = denoiser
            c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            c.denoising_prefilter = "ACCURATE"
            if hasattr(c, "denoising_use_gpu"):
                c.denoising_use_gpu = self.device != "CPU"
        self._index = {"samples": 1, "use_adaptive_sampling": False, "use_denoising": False, "filter_width": 0.01}

    # ------------------------------------------------------------------ #
    # Per image
    # ------------------------------------------------------------------ #
    def _clear(self) -> None:
        for obj in self.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        self.objects = []

    def build(self, scene: SampledScene) -> None:
        self._clear()
        for name, offset in [("Camera", scene.camera_jitter), *scene.light_jitter.items()]:
            self.scene.objects[name].location = self.base_locations[name] + Vector(offset)
        for i, spec in enumerate(scene.objects):
            obj = bpy.data.objects.new(f"obj_{i}", self.meshes[spec["shape"]])
            self.collection.objects.link(obj)
            r = spec["r"]
            obj.location = (spec["x"], spec["y"], r)
            obj.scale = (r, r, r)
            obj.rotation_euler = (0.0, 0.0, math.radians(spec["rotation"]))
            obj.pass_index = i + 1
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = self._material(spec["material"], spec["color"])
            self.objects.append(obj)
        self.view_layer.update()

    def _apply(self, settings: Mapping[str, Any]) -> None:
        c = self.scene.cycles
        for k, v in settings.items():
            setattr(c, k, v)

    def render_index(self) -> np.ndarray:
        """Integer image (H, W, top row first): 0 = background, i + 1 = object i."""
        r = self.scene.render
        self._apply(self._index)
        saved_bounces = self.scene.cycles.max_bounces
        self.scene.cycles.max_bounces = 0
        self.view_layer.material_override = self.index_material
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_mode = "RGB"
        r.image_settings.color_depth = "32"
        r.image_settings.exr_codec = "NONE"
        r.filepath = self._index_path
        try:
            bpy.ops.render.render(write_still=True)
        finally:
            self.view_layer.material_override = None
            self.scene.cycles.max_bounces = saved_bounces
        img = bpy.data.images.load(self._index_path, check_existing=False)
        try:
            w, h = img.size
            px = np.empty(w * h * img.channels, dtype=np.float32)
            img.pixels.foreach_get(px)
        finally:
            bpy.data.images.remove(img)
        return np.rint(px.reshape(h, w, -1)[::-1, :, 0]).astype(np.int32)

    def render_image(self, path: str | Path) -> None:
        r = self.scene.render
        self._apply(self._main)
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = self.cfg["color_mode"]
        r.image_settings.color_depth = "8"
        r.image_settings.compression = self.cfg["png_compression"]
        r.filepath = str(path)
        bpy.ops.render.render(write_still=True)

    def annotate(self, scene: SampledScene, index: np.ndarray) -> list[dict[str, Any]] | None:
        """Per-object annotations, or None if an object is (almost) hidden."""
        counts = np.bincount(index.ravel(), minlength=len(scene.objects) + 1)
        if (counts[1:len(scene.objects) + 1] < self.min_pixels).any():
            return None
        boxes = self._projected_boxes()
        out = []
        for i, (spec, obj) in enumerate(zip(scene.objects, self.objects)):
            mask = index == i + 1
            px, py, depth = self._pixel_coords(obj.location)
            out.append({
                "idx": i + 1,
                "shape": spec["shape"],
                "size": spec["size"],
                "material": spec["material"],
                "color": spec["color"],
                "3d_coords": [spec["x"], spec["y"], spec["r"]],
                "rotation": spec["rotation"],
                "pixel_coords": [px, py, depth],
                "bbox": boxes[i],
                "visible_bbox": masks.bbox(mask),
                "visible_pixels": int(counts[i + 1]),
                "mask": masks.encode(mask),
                "region": spec["region"],
                "required": spec["required"],
            })
        return out

    def _pixel_coords(self, loc) -> tuple[int, int, float]:
        x, y, z = world_to_camera_view(self.scene, self.camera, loc)
        w, h = self.cfg["width"], self.cfg["height"]
        return int(round(x * w)), int(round(h - y * h)), float(z)

    def _projected_boxes(self) -> list[list[int]]:
        """Amodal boxes [x, y, w, h] of the projected meshes (as in CLEVR-Hans)."""
        w, h = self.cfg["width"], self.cfg["height"]
        depsgraph = bpy.context.evaluated_depsgraph_get()
        proj = np.array(self.camera.calc_matrix_camera(depsgraph, x=w, y=h))
        view = np.array(self.camera.matrix_world.normalized().inverted())
        pv = proj @ view
        boxes = []
        for obj in self.objects:
            verts = self.mesh_vertices[_shape_of(obj, self.meshes)]
            clip = verts @ (pv @ np.array(obj.matrix_world)).T
            ndc = clip[:, :2] / clip[:, 3:4]
            lo = np.clip((ndc.min(0) + 1) / 2, 0, 1)
            hi = np.clip((ndc.max(0) + 1) / 2, 0, 1)
            bw, bh = round((hi[0] - lo[0]) * w), round((hi[1] - lo[1]) * h)
            boxes.append([0, 0, 0, 0] if bw == 0 or bh == 0 else
                         [round(lo[0] * w), round(h - hi[1] * h), bw, bh])
        return boxes

    def render(self, scene: SampledScene, image_path: str | Path) -> tuple[list[dict[str, Any]] | None, dict]:
        """Build, check visibility and render. Returns (objects or None if rejected, timings)."""
        t0 = time.perf_counter()
        self.build(scene)
        index = self.render_index()
        t1 = time.perf_counter()
        objects = self.annotate(scene, index)
        if objects is None:
            return None, {"index_s": t1 - t0}
        self.render_image(image_path)
        return objects, {"index_s": t1 - t0, "render_s": time.perf_counter() - t1}

    def close(self) -> None:
        try:
            os.remove(self._index_path)
        except OSError:
            pass


def _shape_of(obj, meshes) -> str:
    for shape, mesh in meshes.items():
        if obj.data == mesh:
            return shape
    raise KeyError(obj.name)
