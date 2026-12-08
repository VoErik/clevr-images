# clevr-images

Generate [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/)-style images with current Blender (Cycles, GPU),
with optional rules that constrain the scenes or define classes (e.g. CLEVR-Hans style confounded datasets).

## Install

Blender is used as a Python module (`bpy`), whose wheels exist for **Python 3.13** (Blender ≥ 5.1) and
**Python 3.11** (Blender 4.2–5.0).

```
uv venv --python 3.13
uv pip install -e .
```

Rendering needs only a GPU driver: Cycles picks OptiX, CUDA, HIP, oneAPI or Metal automatically and falls back to
the CPU.

## Usage

```
clevr-images generate configs/clevr.yaml --limit 10     # 10 images per split
clevr-images generate configs/clevr.yaml                # full CLEVR-sized dataset (70k/15k/15k)
clevr-images check configs/conditionals.yaml --show     # test rules without rendering (~1 ms/scene)
```

Options of `generate`: `-o DIR`, `--splits train,test`, `--limit N`, `--gpus 0,1,2,3` (default: all NVIDIA
GPUs), `--workers N` (default: 2 per GPU), `--device cpu|optix|cuda|hip|...`, `--samples N`, `--width/--height`,
`--seed`, `--overwrite`. Runs resume: existing images are skipped. Each image has its own seed, so the output does
not depend on the number of workers.

Configs:

| config | |
|---|---|
| `configs/clevr.yaml` | plain random CLEVR scenes, optional global constraints |
| `configs/conditionals.yaml` | example classes defined with conditional rules |
| `configs/clevr_hans3.yaml`, `configs/clevr_hans7.yaml` | [CLEVR-Hans](https://arxiv.org/abs/2011.12854) (confounded train/val) |
| `configs/nhm3.yaml` | confounded classes with an inverted confounder at test time |
| `configs/custom_objects.yaml` | extra shapes (cone, torus) and materials (glass, plastic) |

## Writing a config

A config is a YAML (or JSON) file. Everything except `splits` is optional; a minimal config is

```yaml
splits:
  train: {images: 100}
```

which renders 100 random CLEVR scenes with default settings to `output/clevr/`. Check a config without rendering
with `clevr-images check my.yaml --show`; it reports errors with the exact location (e.g.
`classes[0].rule.exists.cube.color: unknown color 'pink'`) and shows what rejects scenes.

### Top-level keys

| key | default | meaning |
|---|---|---|
| `name` | `clevr` | stored in the output's `info` |
| `seed` | `0` | base seed; every image derives its own seed from it (also `--seed`) |
| `output_dir` | `output/<name>` in the current directory | where to write; relative paths are relative to the config file (also `-o`) |
| `filename_prefix` | `CLEVR` | prefix of image, scene and merged file names |
| `splits` | `train: {images: 10}` | which splits to render and how many images, see [Splits](#splits) |
| `scene` | | object placement, see [Scene settings](#scene-settings) |
| `render` | | image and Cycles settings, see [Render settings](#render-settings) |
| `constraints` | `[]` | rules that hold in every image, see [Rules](#rules) |
| `classes` | `[]` | labeled classes, see [Classes](#classes) |
| `properties` | built-in | shapes, colors, materials and sizes (inline or a file), see [Shapes, materials, colors, sizes](#shapes-materials-colors-sizes) |
| `assets` | built-in | directory with `base_scene.blend` (floor, camera, lights), `properties.json`, `shapes/` and `materials/` |

### Splits

```yaml
splits:
  train: {images: 70000}
  val: {images: 15000}
  test: {images: 15000}
```

Split names are free. `images` is the number of images, or the number per class if the config has `classes`.
With classes, `variant` chooses which rule variant generates the images (see [Classes](#classes)): a name
(`variant: confounded`), or a mix (`variant: {confounded: 0.9, gt: 0.1}`). The fractions are normalized; the first
90% of each class's images use `confounded`, the rest `gt` (the ground-truth rule, the default).
`--splits train,val` renders only some splits; `--limit N` caps the images per split (and class) for quick tests.

### Scene settings

```yaml
scene:
  min_objects: 3          # objects per scene, uniformly between min and max
  max_objects: 10         # a class rule that requires more objects than this is an error
  min_dist: 0.25          # minimum gap between objects
  margin: 0.4             # minimum distance along left/right and front/behind between any two objects,
                          # so that spatial relations are unambiguous (set 0 to allow overlap in these axes)
  area: 3.0               # objects are placed in [-3, 3] x [-3, 3] on the ground
  relation_eps: 0.2       # "a left of b" needs a to be at least this much further left
  camera_jitter: 0.5      # random offset of the camera per image (0 = fixed camera)
  key_light_jitter: 1.0   # same for the three lights
  fill_light_jitter: 1.0
  back_light_jitter: 1.0
  max_retries: 100        # tries per object before restarting the scene
  max_scene_attempts: 5000  # restarts before giving up with an error
```

Object sizes are `large` (radius 0.7) and `small` (0.35), placed within `[-area, area]²`, so many large objects
with a big `margin` may not fit: lower `max_objects`, `margin` or `min_dist` if `check` reports many
"too close" restarts.

### Render settings

```yaml
render:
  width: 480
  height: 320
  device: auto            # auto (best GPU, else CPU), gpu, cpu, optix, cuda, hip, oneapi, metal
  samples: 64             # Cycles samples per pixel (also --samples)
  adaptive_threshold: 0.02  # stop sampling converged pixels early; 0 = off
  denoise: true
  denoiser: auto          # auto (OptiX on OptiX devices, else OpenImageDenoise), openimagedenoise, optix
  max_bounces: 4          # light bounces; more = slightly more realistic, slower
  diffuse_bounces: 2
  glossy_bounces: 4
  transmission_bounces: 4  # only matters for glass-like materials
  caustics: false
  color_mode: RGB         # or RGBA
  threads: 0              # CPU threads per worker (0 = automatic)
  min_pixels_per_object: 200  # an object must show at least this many pixels (at 480x320; scaled with the
                              # resolution), otherwise the scene is resampled
```

For quick previews use e.g. `samples: 16`; for the original CLEVR look use
`{samples: 512, denoise: false, max_bounces: 12, caustics: true}` (about 7x slower).

### Rules

Rules describe what a scene must contain. They are used in `constraints` (must hold in every image) and as class
rules. A rule is a mapping with one of the keys below; rules can be nested to any depth.

**Patterns.** Most rules refer to objects through a *pattern*, a mapping of attributes:

```yaml
{shape: cube, size: large}                 # a large cube of any color and material
{color: [red, blue]}                       # red or blue
{material: {not: metal}}                   # anything but metal
{color: {not: [gray, brown]}}
{shape: sphere, region: left}              # a sphere in the left half of the image
{region: front left}                       # the front-left quarter
{}                                         # any object
```

| attribute | values (built-in) |
|---|---|
| `shape` | `cube`, `sphere`, `cylinder` |
| `size` | `large`, `small` |
| `color` | `gray`, `red`, `blue`, `green`, `brown`, `purple`, `cyan`, `yellow` |
| `material` | `rubber`, `metal` |
| `region` | `left`, `right`, `front`, `behind`, or combined: `front left`, `behind right`, ... |

Regions and relations are as seen from the camera: `front` is closer to the camera, `left` is the left side of
the image. A missing attribute, `""` or `"*"` means "any".

**`exists`**: there are *distinct* objects matching the patterns. Name them to relate them with `where`:

```yaml
exists:
  cyan: {color: cyan}
  red1: {color: red}
  red2: {color: red}
where:
  - [cyan, front, red1]          # the cyan object is in front of red1
  - [cyan, front, red2]
```

Spatial relations: `left`, `right`, `front`, `behind` (`[a, left, b]`: a is left of b). Attribute relations:
`same_shape`, `same_size`, `same_color`, `same_material` and `different_...`, e.g.
`[a, same_color, b]`. Without names, use a list and refer to objects by index:
`exists: [{color: red}, {shape: cube}]` with `where: [[0, left, 1]]`.

**`count`**: how many objects match a pattern.

```yaml
count: {material: metal}
max: 2                           # also: min: N, exactly: N, or min and max together
```

`count: {}` counts all objects.

**`forall` / `then`**: every object matching the first pattern also matches the second. Useful for "if an object
is X, it must be Y":

```yaml
forall: {color: red}
then: {shape: cube}              # every red object is a cube (also true if there is no red object)
```

**`none`**: no object matches: `none: {shape: cylinder, size: large}`.

**`all`, `any`, `not`**: logic. A plain list is short for `all`.

```yaml
all:
  - exists: [{color: red}]
  - none: {color: blue}
```
```yaml
any:                             # at least one alternative holds
  - exists: [{shape: sphere, region: left}]
  - count: {shape: cube}
    min: 3
weights: [0.7, 0.3]              # optional: how often each alternative is *generated* (does not change the meaning)
```
```yaml
not:
  exists: {a: {shape: cube}, b: {shape: cube}}
  where: [[a, same_color, b]]    # no two cubes share a color
```

**`if` / `then` / `else`**: conditionals between rules.

```yaml
if:
  exists: [{shape: sphere, size: large}]
then:                            # if there is a large sphere, a cube is to its left ...
  exists: {cube: {shape: cube}, sphere: {shape: sphere, size: large}}
  where: [[cube, left, sphere]]
else:                            # ... otherwise there are at least two cylinders (else is optional)
  count: {shape: cylinder}
  min: 2
```

Note that variables are local to one `exists`: in the example, the sphere in `then` is *some* large sphere, not
necessarily the one found by `if`.

**How rules are satisfied.** The generator first places the objects that `exists` and `count` (minimum) require,
picking an `any` alternative according to its `weights`. It then adds random objects up to the sampled object
count. `forall`, `none`, `not exists` and maximum counts are checked after every object, and only that object is
resampled. Everything else (`if`, `not` of mixed rules, ...) is checked when the scene is complete, and the scene is
resampled if it fails. Sampling takes about 1 ms per attempt, so this is cheap unless a condition is very rare:
`check` shows the rejection counts. Two tips:

- To make a rare situation common, require it with `exists`/`count` rather than relying on chance. For example, to
  get the `then` branch of an `if` most of the time, write
  `any: [{all: [IF, THEN]}, {all: [{not: IF}, ELSE]}]` with `weights: [0.8, 0.2]`.
- Rules that can never hold (e.g. `exists: [{color: red}]` together with `none: {color: red}`) end with an error
  after `max_scene_attempts`. Run `check` to find them before rendering.

### Classes

With `classes`, every image belongs to one class, and the class id is stored in the scene files.

```yaml
classes:
  - name: large_cube_and_large_cylinder   # optional (default class_0, class_1, ...)
    description: free text, ignored
    rule:                                 # ground truth: this defines the class
      exists:
        cube: {shape: cube, size: large}
        cylinder: {shape: cylinder, size: large}
    variants:                             # optional alternative rules for generating images
      confounded:
        exists:
          cube: {shape: cube, size: large, color: gray}
          cylinder: {shape: cylinder, size: large}
  - name: small_spheres
    rule:
      count: {shape: sphere, size: small}
      min: 2
```

Every image of a class satisfies its class `rule`, the variant it was generated from, and the global
`constraints`. It does **not** satisfy the `rule` of any other class, so the label is unambiguous. The exception
is a class whose rule is implied by the objects the rule requires: e.g. if class A is "three spheres and three
cylinders" and class B is "three cylinders", images of A necessarily contain B. This is detected automatically,
and the scene file lists such classes in `generation.exempt_classes`.

**Variants** generate images that follow a stricter (or different) rule than the ground truth. This is how
confounded datasets are made: the training split uses `variant: confounded`, where the large cube is always gray,
while the test split uses the ground truth (`gt`), where it can have any color. A class without the requested
variant uses its ground-truth rule. A variant should imply the ground-truth rule; otherwise no image can satisfy
both and generation fails.

YAML anchors avoid repeating patterns:

```yaml
rule:
  exists: &spheres_left
    s1: {shape: sphere, region: left}
    s2: {shape: sphere, region: left}
variants:
  confounded:
    exists:
      <<: *spheres_left
      c1: {shape: cylinder, material: metal}
```

### Shapes, materials, colors, sizes

The built-in values are those of CLEVR (`src/clevr_images/assets/properties.json`): shapes `cube`, `sphere`,
`cylinder`; materials `rubber`, `metal`; eight colors; sizes `large` and `small`. `properties` changes them, either
inline or as a path to a YAML/JSON file with the same content. Each category you give **replaces** the built-in
one; categories you leave out stay built-in. The names you choose are what rules use (`{shape: torus}`) and what
the scene files contain.

```yaml
properties:
  shapes:
    cube: SmoothCube_v2                     # keep the built-in ones by listing them
    sphere: Sphere
    cylinder: SmoothCylinder
    cone: {primitive: cone, vertices: 64}   # generated by Blender
    torus: {primitive: torus, minor_radius: 0.4}
    teapot: models/teapot.obj               # a mesh file
    rock: {file: models/rocks.blend, object: Rock_03, rotate: [0, 0, 45], smooth: false}
  materials:
    rubber: Rubber
    metal: MyMetal
    glass: {principled: {transmission: 1.0, roughness: 0.0, ior: 1.45}}
    plastic: {principled: {roughness: 0.3, coat: 1.0, coat_roughness: 0.03}}
    glowing: {principled: {emission_color: color, emission_strength: 3}}
    velvet: {file: materials/velvet.blend, node_group: Velvet}
  colors:
    red: [173, 35, 35]                      # RGB 0-255
    orange: "#e8820c"                       # quote hex colors in YAML (# starts a comment)
  sizes:
    large: 0.7                              # object radius (half the largest extent) in Blender units
    medium: 0.5
    small: 0.35
```

Removing values restricts the vocabulary (e.g. only two colors). Relative paths are relative to the file that
contains them (the config, or the properties file). Every combination of shape, size, material and color can
occur, unless rules or `constraints` say otherwise.

**Shapes** can be

| form | meaning |
|---|---|
| `Name` | built-in shape `assets/shapes/Name.blend` (`SmoothCube_v2`, `Sphere`, `SmoothCylinder`) |
| `{primitive: P, ...}` | a Blender primitive: `cube`, `cylinder`, `cone`, `torus`, `uv_sphere`, `ico_sphere`, `monkey`; other keys are passed to Blender's `bpy.ops.mesh.primitive_<P>_add` (e.g. `vertices`, `radius1`/`radius2`/`depth` for `cone`, `major_radius`/`minor_radius`/`major_segments` for `torus`, `subdivisions` for `ico_sphere`) |
| `path.obj` or `{file: path.obj}` | a mesh file: `.obj`, `.stl`, `.ply`, `.glb`/`.gltf`, `.fbx`; all its mesh objects are merged |
| `path.blend` or `{file: path.blend, object: Name}` | an object from a .blend file (`object` may be left out if the file has one object or one named like the file) |

Options for all but the built-in shapes:

- `normalize` (default `true`): center the mesh and scale it so that its largest dimension spans [-1, 1], like the
  built-in shapes. A size then is the half-extent of the object. With `false` the mesh is used in its own units
  (multiplied by the size).
- `rotate: [x, y, z]`: rotate the mesh by these angles in degrees first (e.g. for a model that lies on its side).
  Objects are also rotated randomly about the vertical axis in every scene.
- `smooth`: `auto` (default; smooth shading, but edges sharper than 30° stay sharp), `true` (all smooth) or
  `false` (flat).

Every object stands on the floor, whatever its shape. `3d_coords` in the scene files is the position of the
object's origin (the center of its bounding box when normalized). Object spacing (`min_dist`, `margin`) uses the
size as the radius, so long, thin shapes can come closer to others than round ones. Materials in mesh files are
ignored; the object gets the material and color of the scene.

**Materials** can be

| form | meaning |
|---|---|
| `Name` | built-in node group `assets/materials/Name.blend` (`Rubber`, `MyMetal`) |
| `{principled: {...}}` | a Principled BSDF with the object's color as base color. Keys are its inputs, written as in Blender's UI in lower case with `_` (`metallic`, `roughness`, `ior`, `alpha`, `coat_roughness`, `sheen_tint`, ...); `_weight` may be left out (`transmission`, `coat`, `sheen`, `subsurface`). A color input set to `color` takes the object's color (e.g. `emission_color: color`) |
| `path.blend` or `{file: path.blend, node_group: Name}` | a shader node group from a .blend file with a `Color` input (the object's color) and a shader output, like the built-in materials (`node_group` defaults to the file name) |

Glass needs a few light bounces: raise `render.transmission_bounces` and `render.max_bounces` (e.g. to 6) if it
looks too dark. A typo in a shape or material shows up when rendering starts, with the list of valid names.

### A complete example

```yaml
name: metal-pairs
seed: 1
output_dir: ../output/metal_pairs
scene: {min_objects: 4, max_objects: 8}
render: {samples: 32}
constraints:
  - none: {color: gray}                    # no gray objects anywhere
classes:
  - name: same_color_metal_pair
    rule:
      - exists: {a: {material: metal}, b: {material: metal}}
        where: [[a, same_color, b]]
      - count: {material: metal}
        exactly: 2
  - name: no_metal
    rule: {none: {material: metal}}
splits:
  train: {images: 1000}
  test: {images: 200}
```

## Output

```
<output_dir>/<split>/images/CLEVR_<split>_000000.png      # with classes: <prefix>_classid_<c>_000000.png
<output_dir>/<split>/scenes/CLEVR_<split>_000000.json     # one file per image
<output_dir>/<split>/CLEVR_scenes_<split>.json            # all scenes of the split (shuffled)
<output_dir>/logs/worker_<n>.log
```

Each scene has the CLEVR fields (`objects` with `shape`, `size`, `material`, `color`, `3d_coords`, `rotation`,
`pixel_coords`; `relationships`; `directions`) plus, per object, `bbox` (projected), `visible_bbox`,
`visible_pixels`, `mask` (COCO compressed RLE), `region` and `required`. With classes, there are also `class_id`,
`class_name` and `variant`.

## Speed

Each worker keeps one Blender session with cached meshes and materials. A 1-sample "index" render gives the
visibility check and instance masks. The final render uses 64 adaptive samples plus denoising, instead of the
original CLEVR settings (512 samples, no denoising).

On a 4-core CPU, one 480×320 image took 56.8 s with the original settings and 7.7 s with the defaults (PSNR
48.6 dB, visually identical); 16 samples took 2.2 s. Building the scene plus the index render took about 0.4 s.
GPU timings have not been measured yet; the progress line shows the time per image. For the original look, set
`render: {samples: 512, denoise: false, max_bounces: 12, caustics: true}`.

## Tests

```
uv pip install pytest && pytest
```

## Credits

Scene assets (`src/clevr_images/assets`) are from
[clevr-dataset-gen](https://github.com/facebookresearch/clevr-dataset-gen), BSD license (see `LICENSE-CLEVR` and
`PATENTS-CLEVR` there).

> Johnson, J., Hariharan, B., Van Der Maaten, L., Fei-Fei, L., Lawrence Zitnick, C., & Girshick, R. (2017).
> CLEVR: A diagnostic dataset for compositional language and elementary visual reasoning. CVPR.

> Stammer, W., Schramowski, P., & Kersting, K. (2021). Right for the Right Concept: Revising Neuro-Symbolic
> Concepts by Interacting with their Explanations. CVPR.
