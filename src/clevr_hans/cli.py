"""Command line interface: ``clevr-hans generate | check | convert-legacy``."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

from .rules import ConcreteWorld, RuleError


def _csv(s: str | None) -> list[str] | None:
    return None if s is None else [x for x in s.split(",") if x]


def cmd_generate(args: argparse.Namespace) -> None:
    from .config import load_config
    from .generate import generate

    cfg = load_config(args.config)
    overrides = {"device": args.device, "samples": args.samples, "width": args.width, "height": args.height}
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg.render, k, v)
    if args.seed is not None:
        cfg.seed = args.seed
    generate(cfg, out_dir=args.output, splits=_csv(args.splits), limit=args.limit, workers=args.workers,
             gpus=_csv(args.gpus), blender=args.blender, overwrite=args.overwrite)


def cmd_check(args: argparse.Namespace) -> None:
    """Sample scenes without rendering and report how well the rules behave."""
    from .config import GT_VARIANT, load_config
    from .sampler import SamplingError

    cfg = load_config(args.config)
    sampler = cfg.sampler()
    splits = _csv(args.splits) or list(cfg.splits)
    variants = sorted({v for s in splits for v, _ in cfg.splits[s].variants}, key=lambda v: v != GT_VARIANT)
    rng = random.Random(args.seed)
    print(f"{cfg.name}: {len(cfg.classes)} classes, variants {variants}, {args.n} scenes each (no rendering)\n")
    ok, infeasible = True, False
    for cls in cfg.classes:
        for variant in variants:
            if variant != GT_VARIANT and variant not in cls.variants:
                continue
            sampler.stats.clear()
            t0 = time.perf_counter()
            labels: Counter[str] = Counter()
            n_objects = []
            example = None
            print(f"[{cls.id}] {cls.name}  variant={variant}")
            try:
                scenes = [sampler.sample(cls.id, variant, rng) for _ in range(args.n)]
            except SamplingError as e:
                print(f"    FAILED: {e}")
                infeasible = True
                continue
            for scene in scenes:
                world = ConcreteWorld(scene.objects, cfg.scene.relation_eps)
                held = [c.id for c in cfg.classes if c.rule.evaluate(world)]
                expected = sorted([cls.id, *scene.meta["exempt_classes"]])
                if cls.id not in held or sorted(held) != expected:
                    ok = False
                labels[",".join(map(str, held))] += 1
                n_objects.append(len(scene.objects))
                example = example or scene
            dt = (time.perf_counter() - t0) / args.n
            print(f"    {dt * 1000:.1f} ms/scene, {min(n_objects)}-{max(n_objects)} objects, "
                  f"rules satisfied by the scenes: " + ", ".join(f"{{{k}}} x{v}" for k, v in labels.most_common()))
            rejected = [(k, v) for k, v in sampler.stats.most_common() if k != "accepted"]
            if rejected:
                print("    rejections: " + ", ".join(f"{k} x{v}" for k, v in rejected[:5]))
            if args.show and example:
                for o in example.objects:
                    print(f"      {'*' if o['required'] else ' '} {o['size']:5s} {o['color']:6s} {o['material']:6s} "
                          f"{o['shape']:8s} {o['region']}")
    if not ok:
        print("\nWARNING: some scenes satisfy unexpected class rules (see 'rules satisfied' above).")
    if infeasible:
        print("\nSome classes could not be sampled (FAILED above); check their rules and scene.max_objects.")
    if ok and not infeasible:
        print("\nAll scenes carry exactly their own class rule (plus exempt sub-rules).")
    else:
        raise SystemExit(1)


def cmd_convert_legacy(args: argparse.Namespace) -> None:
    from .config import config_from_legacy

    variants = {}
    for item in args.variant or []:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--variant expects name=path, got {item!r}")
        variants[name] = path
    data = config_from_legacy(args.gt, variants, name=args.name)
    if args.output and str(args.output).endswith((".yaml", ".yml")):
        import yaml

        text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=110)
    else:
        text = json.dumps(data, indent=2)
    if args.output:
        Path(args.output).write_text(text)
        print(f"Wrote {args.output}; add 'splits' (and render settings) before generating.")
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="clevr-hans", description="Generate CLEVR-Hans style datasets with Blender.")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="render a dataset described by a config file")
    g.add_argument("config", help="YAML or JSON dataset config (see configs/)")
    g.add_argument("-o", "--output", type=Path, help="output directory (default: config output_dir)")
    g.add_argument("--splits", help="comma-separated splits to render (default: all)")
    g.add_argument("--limit", type=int, help="render at most this many images per class and split")
    g.add_argument("--workers", type=int, help="parallel Blender processes (default: 2 per GPU, or 2)")
    g.add_argument("--gpus", help="comma-separated GPU ids to spread workers over (default: all NVIDIA GPUs)")
    g.add_argument("--device", help="auto, cpu, gpu, optix, cuda, hip, oneapi or metal")
    g.add_argument("--samples", type=int, help="Cycles samples per pixel (overrides config)")
    g.add_argument("--width", type=int)
    g.add_argument("--height", type=int)
    g.add_argument("--seed", type=int, help="override the config seed")
    g.add_argument("--blender", help="path to a Blender binary to use instead of the bpy Python module")
    g.add_argument("--overwrite", action="store_true", help="re-render images that already exist")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("check", help="sample scenes without rendering to test the class rules")
    c.add_argument("config")
    c.add_argument("-n", type=int, default=200, help="scenes per class and variant (default 200)")
    c.add_argument("--splits", help="only check the variants used by these splits")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--show", action="store_true", help="print one example scene per class (* = required object)")
    c.set_defaults(func=cmd_check)

    v = sub.add_parser("convert-legacy", help="convert legacy *Classes_*.json rule files to a config")
    v.add_argument("--gt", required=True, help="ground-truth rules, e.g. Clevr_Hans_GTClasses_3.json")
    v.add_argument("--variant", action="append", metavar="NAME=PATH",
                   help="additional rule set, e.g. confounded=Clevr_Hans_ConfClasses_3.json (repeatable)")
    v.add_argument("--name", default="converted")
    v.add_argument("-o", "--output", help=".yaml or .json file (default: print JSON)")
    v.set_defaults(func=cmd_convert_legacy)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except RuleError as e:
        raise SystemExit(f"Invalid config: {e}") from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
