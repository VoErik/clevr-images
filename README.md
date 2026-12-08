# CLEVR-Hans
Repository for the CLEVR-Hans3 and CLEVR-Hans7 data set introduced in 
[Right for the Right Concept: Revising Neuro-Symbolic Concepts by Interacting with their 
Explanations](https://arxiv.org/pdf/2011.12854.pdf) by Wolfgang Stammer, Patrick Schramowski, 
Kristian Kersting, to be published at CVPR 2021.

## General description
Using the available framework of [CLEVR: A Diagnostic Dataset for
Compositional Language and Elementary Visual Reasoning](https://cs.stanford.edu/people/jcjohns/clevr/) [[1]](#1), 
we have created a confounded data set, which we refer to as the CLEVR-Hans data set. This data set consists of CLEVR 
images divided into several classes. The membership of a class is based on combinations of objects’ attributes and 
relations. Additionally, certain classes within the data set are confounded.  Thus, within the data set, consisting of 
train, validation, and test splits, all train, and validation images of confounded classes will be confounded with a 
specific attribute or combination of attributes.

Each class is represented by 3000 training images, 750 validation images, and 750 test images. The training, validation,
and test set splits contain 9000, 2250, and 2250 samples, respectively, for CLEVR-Hans3 and 21000, 5250, and 5250 
samples for CLEVR-Hans7. The class distribution is balanced for all data splits.

For CLEVR-Hans classes for which class rules contain more than three objects, the number of objects to be placed per 
scene was randomly chosen between the minimal required number of objects for that class and ten, rather than between 
three and ten, as in the original CLEVR data set.

Finally, the images were created such that the exact combinations of the class rules did not occur in images of other 
classes. It is possible that a subset of objects from one class rule occur in an image of another class. However, it 
is not possible that more than one complete class rule is contained in an image.

## Download

#### CLEVR-Hans3 (~ 2.4 GB):

```
wget https://tudatalib.ulb.tu-darmstadt.de/bitstream/handle/tudatalib/2611/CLEVR-Hans3.zip
unzip CLEVR-Hans3.zip
```

#### CLEVR-Hans7 (~ 5.5 GB):

```
wget https://tudatalib.ulb.tu-darmstadt.de/bitstream/handle/tudatalib/2618/CLEVR-Hans7.zip
unzip CLEVR-Hans7.zip
```

## CLEVR-Hans3

![CLEVR-Hans3 overview](./figures/CLEVR-Hans3.png)

CLEVR-Hans3 contains three classes, of which two are confounded. Fig. 4 shows a schematic representation of this data 
set. Images of the first class contain a large cube and large cylinder. The large cube has the color gray in every 
image of the train and validation set. Within the test set, the color of the large cube is shuffled randomly. 
Images of the second class contain a small sphere and small metal cube. The small sphere is made of metal in all 
training and validation set images, however, can be made of either rubber or metal in the test set. Images of the 
third class contain a large blue sphere and a small yellow sphere in all images of the data set. This class is not 
confounded.

## CLEVR-Hans7

![CLEVR-Hans7 overview](./figures/CLEVR-Hans7.png)

The first, second, and seventh class rules of CLEVR-Hans7 correspond to classes one, two, and three of CLEVR-Hans3. 
Images of the third class of CLEVR-Hans7 contain a small cyan object in front of two red objects. 
The cyanobject is a small cube in all images of the training and validation set, yet it can be any shape and size 
within the test set. Images of the fourth class contain at least five small objects. One of these must be green, one 
brown, and one purple. There are no constraints on the remaining small objects. This class is not confounded. 
Images of class five consist of two rules. There are three spheres present in the left half of the image 
(class rule 5a), or there are three spheres present in the left half of the image and three metal cylinders in the right 
half of the image (class rule 5b). Within all data splits, including the test split, class rule5a occurs 90 % of the 
time and class rule 5b 10% of the time. The class rule of the sixth class is contained in class rule 5b, namely three 
metal cylinders in the right half of the image. This is the same for all splits.

## Generating CLEVR-Hans (and your own variants)

`src/clevr_hans` is a rewrite of the generator for current Blender (tested with 5.3 and 4.5 LTS) that renders
on the GPU, keeps one Blender session per worker, and describes classes in a small rule language that supports
conditionals. The original Blender 2.78 scripts are kept unchanged in `clevr-hans-dataset-gen/` for reference.

### Install

Blender is used as a Python module (`bpy`). Its wheels exist for **Python 3.13** (Blender ≥ 5.1) and
**Python 3.11** (Blender 4.2–5.0).

```
uv venv --python 3.13 && uv pip install -e ".[bpy]"      # or: pip install -e ".[bpy]"
```

Rendering then needs only a GPU driver: Cycles picks OptiX, CUDA, HIP, oneAPI or Metal automatically and falls
back to the CPU. Alternatively, use an existing Blender installation with `--blender /path/to/blender` (then `bpy`
does not need to be installed), or the Docker image:

```
docker build -t clevr-hans -f docker/Dockerfile .
docker run --rm --gpus all -v "$PWD/output:/app/output" clevr-hans generate configs/clevr_hans3.yaml
```

### Usage

```
clevr-hans check configs/clevr_hans3.yaml --show          # test the class rules without rendering (~1 ms/scene)
clevr-hans generate configs/clevr_hans3.yaml --limit 5    # 5 images per class and split
clevr-hans generate configs/clevr_hans3.yaml              # the full dataset
```

Useful options of `generate`: `--splits train,test`, `--gpus 0,1,2,3` (workers are spread over the GPUs; all
NVIDIA GPUs are used by default), `--workers N` (default: 2 per GPU), `--device cpu|optix|cuda|hip|...`,
`--samples N`, `--width/--height`, `--seed`, `--overwrite`. Generation **resumes**: images that already exist are
skipped, so an interrupted run can simply be restarted. Every image has its own seed, so results do not depend on
the number of workers.

Configs in `configs/`: `clevr_hans3.yaml`, `clevr_hans7.yaml` (same rules as the original JSON files; a test
checks this), `nhm3.yaml` (port of `run_nhm_clevr.sh`) and `examples/conditionals.yaml`. Legacy rule files can
be converted with
`clevr-hans convert-legacy --gt GT.json --variant confounded=Conf.json -o my_dataset.yaml`.

### Speed

What changed compared to the original scripts:

| | original (Blender 2.78) | now |
|---|---|---|
| device | CPU only (GPU rendering did not work with current NVIDIA drivers) | GPU (OptiX/CUDA/HIP/oneAPI/Metal) or CPU |
| sampling | 512 samples, 12 bounces | 64 adaptive samples, 4 bounces, OpenImageDenoise/OptiX denoiser |
| per image | reload .blend, append meshes/materials, extra render for the visibility check, compositor mask render, `cv2`/`pycocotools` subprocess | one session per worker, cached meshes and materials, 1-sample index render for visibility + masks, numpy RLE |

Measured on a 4-core CPU for the same 480×320 scene, render only: legacy settings 56.8 s, the new defaults 7.7 s
(PSNR 48.6 dB vs. the legacy image, visually identical), 16 samples 2.2 s (46.7 dB). Building the scene plus the
index render (visibility check and masks) took about 0.4 s. A GPU makes the final render much faster again; GPU
timings have not been measured yet. The progress line prints the time per image (index render + final render), so
this is easy to check on your hardware.
To get the legacy look exactly, set `render: {samples: 512, denoise: false, max_bounces: 12, caustics: true}`.

### Defining classes: the rule language

A config lists classes. Each has a ground-truth `rule`, which defines the label, and optional named `variants`,
e.g. a confounded version used for the training split. Splits choose a variant, or a mix of variants:

```yaml
classes:
  - name: large_cube_and_large_cylinder
    rule:
      exists:
        cube: {shape: cube, size: large}
        cylinder: {shape: cylinder, size: large}
    variants:
      confounded:                       # in train/val the large cube is gray
        exists:
          cube: {shape: cube, size: large, color: gray}
          cylinder: {shape: cylinder, size: large}
splits:
  train: {images_per_class: 3000, variant: {confounded: 0.9, gt: 0.1}}   # 90% confounded
  test:  {images_per_class: 750}                                         # gt = the ground-truth rule
```

Rules can be nested freely:

| rule | meaning |
|---|---|
| `exists: {a: P, b: P}` + `where: [[a, left, b], [a, same_color, b]]` | distinct objects matching the patterns; relations `left right front behind` and `same_/different_` + `shape size color material` |
| `count: P` + `min:` / `max:` / `exactly:` | number of objects matching P |
| `forall: P` + `then: Q` | every object matching P also matches Q (e.g. "every red object is a cube") |
| `none: P` | no object matches P |
| `all: [...]`, `any: [...]` (+ `weights: [...]`), `not: R` | boolean logic; `weights` sets how often each alternative is generated |
| `if: R` + `then: R` (+ `else: R`) | conditional between rules |

A pattern `P` constrains `shape`, `size`, `color`, `material` and `region` (`left`, `right`, `front`, `behind`,
or combinations like `front left`). Each takes a value, a list of values (any of them) or `{not: value}`.
Top-level `constraints:` apply to every image of every class.
See [`configs/examples/conditionals.yaml`](configs/examples/conditionals.yaml) for examples.

How images are generated: the objects needed by `exists`/`count` are placed first, then random objects are added.
An image is kept only if it satisfies its class's ground-truth rule and variant and **no other class's
ground-truth rule**. The exception is a class whose rule is implied by the generated objects themselves (as with
CLEVR-Hans7 class 6 inside rule 5b), which is detected automatically. `forall`, `none` and maximum counts are
checked after every object; `if`/`then` and other rules only at the end, so very rare conditions make sampling
slower. `clevr-hans check` shows how often each check rejects a scene. To steer the branches of an `if`, write it as
a weighted `any`.

### Output

```
output/<dataset>/<split>/images/CLEVR_Hans_classid_<c>_<index>.png
output/<dataset>/<split>/scenes/CLEVR_Hans_classid_<c>_<index>.json   # one per image
output/<dataset>/<split>/CLEVR_HANS_scenes_<split>.json              # all scenes of the split, shuffled
output/<dataset>/logs/worker_<n>.log
```

Scene files keep the CLEVR-Hans fields (`objects` with `shape`, `size`, `material`, `color`, `3d_coords`,
`rotation`, `pixel_coords`, `bbox` and `mask` as COCO compressed RLE; `relationships`; `directions`; `class_id`).
They add `class_name`, `variant`, the `generation` details (seed, chosen `any` branches, exempt classes) and, per
object, `visible_bbox`, `visible_pixels`, `region` and `required` (placed because the rule needs it). `split` now
holds the split name. The merged file's `info` contains the class rules used.

Small behavioural differences to the original scripts: rules of other classes are excluded as a whole (the
original also forbade single relations of other classes' rules, e.g. any cyan object in front of a red one).
Weighted variations keep their probabilities even when one alternative is harder to place. Images are written
as RGB PNGs (`render.color_mode: RGBA` adds alpha).

### Tests

```
uv pip install pytest pycocotools && pytest      # Blender tests are skipped if bpy is missing
```

## References
<a id="1">[1]</a> 
Johnson, J., Hariharan, B., Van Der Maaten, L., Fei-Fei, L., Lawrence Zitnick, C., & Girshick, R. (2017). 
Clevr: A diagnostic dataset for compositional language and elementary visual reasoning. 
In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (pp. 2901-2910).

## Citation
If you find this dataset useful in your research, please consider citing:

> @article{stammer2020right,
  title={Right for the Right Concept: Revising Neuro-Symbolic Concepts by Interacting with their Explanations},
  author={Stammer, Wolfgang and Schramowski, Patrick and Kersting, Kristian},
  journal={arXiv preprint arXiv:2011.12854},
  year={2020}
}
