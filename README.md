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

## Config

```yaml
name: CLEVR
seed: 0
output_dir: ../output/clevr          # relative to the config file
scene:  {min_objects: 3, max_objects: 10, min_dist: 0.25, margin: 0.4}
render: {width: 480, height: 320, samples: 64, denoise: true, device: auto}
constraints: []                      # rules every image must satisfy (optional)
classes: []                          # optional, see below
splits:
  train: {images: 70000}             # per class if classes are defined
  val: {images: 15000}
```

All settings and their defaults are in `src/clevr_images/config.py` (`RenderSettings`) and
`src/clevr_images/sampler.py` (`SceneSettings`).

### Rules

Constraints and class rules use the same syntax and can be nested:

| rule | meaning |
|---|---|
| `exists: {a: P, b: P}` + `where: [[a, left, b], [a, same_color, b]]` | distinct objects matching the patterns; relations `left right front behind` and `same_/different_` + `shape size color material` |
| `count: P` + `min:` / `max:` / `exactly:` | number of objects matching P |
| `forall: P` + `then: Q` | every object matching P also matches Q |
| `none: P` | no object matches P |
| `all: [...]`, `any: [...]` (+ `weights: [...]`), `not: R` | boolean logic; `weights` sets how often each alternative is generated |
| `if: R` + `then: R` (+ `else: R`) | conditional |

A pattern `P` constrains `shape`, `size`, `color`, `material` and `region` (`left`, `right`, `front`, `behind`,
or e.g. `front left`). Each takes a value, a list of values (any of them) or `{not: value}`. The shapes, sizes,
colors and materials come from `src/clevr_images/assets/properties.json`.

### Classes

With `classes`, every image gets a label. Each class has a ground-truth `rule` and optional named `variants`
(e.g. a confounded rule for training). Splits choose a variant or a mix:

```yaml
classes:
  - name: large_cube_and_large_cylinder
    rule:
      exists: {cube: {shape: cube, size: large}, cylinder: {shape: cylinder, size: large}}
    variants:
      confounded:                       # the large cube is gray
        exists: {cube: {shape: cube, size: large, color: gray}, cylinder: {shape: cylinder, size: large}}
splits:
  train: {images: 3000, variant: {confounded: 0.9, gt: 0.1}}   # gt = the ground-truth rule
  test: {images: 750}
```

An image of a class satisfies that class's rule and variant, and no other class's rule. The exception is a class
whose rule is implied by the generated objects themselves (e.g. "three cylinders" inside "three spheres and three
cylinders"). Objects required by `exists`/`count` are placed first, then random objects are added. `forall`,
`none` and maximum counts are checked after every object; `if` and other rules only at the end, so rare
conditions slow sampling down. `check` shows what rejects scenes. To steer how often each branch of an `if`
appears, write it as a weighted `any`.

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
