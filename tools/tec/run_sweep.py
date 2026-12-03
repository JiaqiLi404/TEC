#!/usr/bin/env python
"""Evaluate TEC, CoverFold and their baselines on timestamped video."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tec.config.benchmarks import Benchmark, DEFAULT_METHODS, DEFAULT_RATIOS, METHODS, MODELS, SUBSETS
from src.tec.config.env import REPO_ROOT, load_env
from src.tec.data.samples import load_subset, shard
from src.tec.eval.runner import Variant, load_done_run, run_sweep
from src.tec.eval.stats import format_table, load_records, run_files, summarize
from src.tec.models.qwen3 import build_engine


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--benchmark", choices=SUBSETS, help="select the dataset split, checkpoint, decoder and prompt")
    data.add_argument("--subset", help="dataset/split for a custom run")
    parser.add_argument("--model-size", choices=MODELS, default="4b")
    parser.add_argument("--model", help="local checkpoint name or absolute directory")
    parser.add_argument("--env", help="environment profile name or TOML path")
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        help="named methods (default: coverfold+tec). Use baselines for the full comparison group")
    parser.add_argument("--ratios", nargs="+", type=float, help="retention fractions (default: 0.125)")
    parser.add_argument("--variants", nargs="+", default=[], help="explicit selector and TEC specifications")
    parser.add_argument("--variants-file", type=Path, help="one variant per line, with optional # comments")
    parser.add_argument("--name", help="run folder name")
    parser.add_argument("--experiment", help="group of run folders")
    parser.add_argument("--limit", type=int, help="stop at this annotation index (exclusive)")
    parser.add_argument("--skip", type=int, default=0, help="start at this annotation index")
    parser.add_argument("--shard", help="zero-based video shard i/n")
    parser.add_argument("--tag", help="records file suffix (defaults to the Slurm job ID)")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="maximum grounding answer length")
    parser.add_argument("--decoder", choices=("torchcodec", "torchvision", "decord"))
    parser.add_argument("--attn", help="Transformers attention implementation")
    parser.add_argument("--weight-bits", type=int, choices=(8,), help="use INT8 language-model linear layers")
    parser.add_argument("--prompt", choices=("v1", "timechat", "ewb"))
    parser.add_argument("--quota", choices=("video", "step"), default="video")
    parser.add_argument("--frame-tokens", type=int, help="maximum visual tokens per temporal patch")
    parser.add_argument("--protocol", choices=("full", "rekv"))
    parser.add_argument("--stamps", choices=("time", "zero"), default="time")
    parser.add_argument("--count-text", action=argparse.BooleanOptionalAction, default=None,
                        help="count timestamps and markers in the retention budget")
    parser.add_argument("--rekv-topk", type=int, help="retrieval blocks per layer (ReKV default 64)")
    parser.add_argument("--check", action="store_true", help="check files and display resolved settings without inference")
    args = parser.parse_args()
    explicit = bool(args.variants or args.variants_file)
    if (args.methods or args.ratios) and (explicit or not args.benchmark):
        parser.error("--methods and --ratios require --benchmark and use its built-in variants")
    if args.subset and (not explicit or not args.name):
        parser.error("--subset requires --name and --variants or --variants-file")
    if args.skip < 0 or (args.limit is not None and args.limit <= args.skip):
        parser.error("--limit must exceed --skip, and --skip must be nonnegative")
    return args


def check_inputs(samples, model_path):
    missing = [path for path in sorted({s.video_path for s in samples}) if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing video(s), first: {missing[0]}")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(model_path / "config.json")
    if not (model_path / "tokenizer_config.json").is_file():
        raise FileNotFoundError(model_path / "tokenizer_config.json")
    index = model_path / "model.safetensors.index.json"
    weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    for name in weights:
        if not (model_path / name).is_file():
            raise FileNotFoundError(model_path / name)


def record_settings(run_dir, settings):
    """Concurrent shards must agree on the inference settings before writing any answers."""
    path = run_dir / "settings.json"
    if not path.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=run_dir, suffix=".tmp", delete=False, encoding="utf-8") as temp:
            json.dump(settings, temp, indent=2)
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass
        finally:
            Path(temp.name).unlink()
    if json.loads(path.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"{path} has different inference settings. Choose a different --name.")


def report_results(run_dir, samples, variants, sharded):
    if sharded:
        print(f"To score all shards, run python -m tec summarize {run_dir.parent.name}/{run_dir.name}")
        return

    selected = {variant.name for variant in variants}
    question_ids = {sample.uid for sample in samples}
    records = load_records(run_files(run_dir), variants=selected | {"full"})
    rows = summarize([r for r in records if r["uid"] in question_ids], reference="full")
    print(format_table([row for row in rows if row["variant"] in selected]))


def main():
    args = parse_args()
    env = load_env(args.env)
    preset = Benchmark(args.benchmark, args.model_size) if args.benchmark else None
    subset = args.subset or SUBSETS[args.benchmark]
    args.model = args.model or (preset.checkpoint if preset else "Qwen3-VL-4B-Thinking")
    args.prompt = args.prompt or (preset.prompt if preset else "v1")
    args.protocol = args.protocol or ("rekv" if preset and preset.qa else "full")
    args.decoder = args.decoder or (preset.decoder if preset else None)
    if args.frame_tokens is None and preset:
        args.frame_tokens = 196
    if args.count_text is None:
        args.count_text = bool(preset)
    args.experiment = args.experiment or ("eval" if preset else "sweeps")
    args.name = args.name or f"{args.benchmark}-{args.model_size}"
    model_path = env.model_path(args.model)
    names = list(args.variants)
    if args.variants_file:
        lines = args.variants_file.read_text(encoding="utf-8").splitlines()
        names.extend(value for line in lines if (value := line.partition("#")[0].strip()))
        if not names:
            raise ValueError(f"empty variants file: {args.variants_file}")
    variants = ([Variant.parse(name) for name in dict.fromkeys(names)] if names else
                preset.variants(dict.fromkeys(args.methods or DEFAULT_METHODS),
                                dict.fromkeys(args.ratios or DEFAULT_RATIOS)))
    samples = load_subset(env, subset)[args.skip:args.limit]
    tag = args.tag or os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    suffix = f".{tag}" if tag else ""
    if args.shard:
        index, count = map(int, args.shard.split("/"))
        samples = shard(samples, index, count)
        suffix += f".shard{index:03d}-of-{count:03d}"
    prompt_label = "ReKV multiple-choice" if preset and preset.qa else args.prompt
    print(f"{subset} | {args.model} | {args.protocol} | {prompt_label} | {args.decoder or 'auto'} | "
          f"{len(samples)} questions on {len({s.video_id for s in samples})} videos", flush=True)
    print("Methods: " + ", ".join(v.name for v in variants), flush=True)
    if args.check:
        for variant in variants:
            if variant.name != variant.spec:
                print(f"{variant.name} = {variant.spec}")
        check_inputs(samples, model_path)
        print("Annotation file, selected videos and checkpoint files are present.")
        return
    if not samples:
        print("This shard has no questions.")
        return

    import torch

    run_dir = env.run_dir(args.experiment, args.name)
    print(f"Results directory: {run_dir}", flush=True)
    records = run_dir / f"records{suffix}.jsonl"
    settings = {key: getattr(args, key) for key in ("model", "prompt", "stamps", "protocol", "decoder", "quota",
                "frame_tokens", "count_text", "weight_bits", "rekv_topk", "max_new_tokens")}
    settings.update(subset=subset, attention=args.attn or env.runtime.get("attn", "sdpa"),
                    dtype=env.runtime.get("dtype", "bfloat16"))
    # Resumed shards may add questions or methods, but must share the same inference settings.
    specs = {variant.name: variant.spec for variant in variants}
    for path in run_dir.glob("manifest*.json"):
        prior = json.loads(path.read_text(encoding="utf-8"))
        previous = prior.get("settings")
        if previous is not None:
            previous.pop("model_path", None)
        for name, spec in prior.get("specs", {}).items():
            if specs.setdefault(name, spec) != spec:
                raise ValueError(f"{name} has different settings in {path}. Choose a different --name.")
        if previous is not None and previous != settings:
            raise ValueError(f"{path} has different inference settings. Choose a different --name.")
    record_settings(run_dir, settings)
    done = load_done_run(records)
    if all((sample.uid, variant.name) in done for sample in samples for variant in variants):
        print("All requested questions and methods have already been evaluated.")
        report_results(run_dir, samples, variants, args.shard)
        return
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {"args": vars(args), "settings": settings, "variants": [v.name for v in variants], "commit": commit,
                "specs": specs, "torch": torch.__version__, "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                "samples": len(samples), "videos": len({s.video_id for s in samples})}
    path = run_dir / f"manifest{suffix}.json"
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)
    engine = build_engine(model_path, device=env.runtime.get("device", "cuda"), dtype=settings["dtype"],
                          attn=settings["attention"], prompt=args.prompt, stamps=args.stamps)
    if args.weight_bits:
        from src.tec.models.wquant import quantize_weights
        quantize_weights(engine.lm)
    video = {"patch_size": engine.patch_size, "decoder": args.decoder, "frame_tokens": args.frame_tokens}
    if args.protocol == "rekv":
        video["sample"] = "rekv"
    run_sweep(engine, samples, variants, records, video_kwargs=video, max_new_tokens=args.max_new_tokens,
              protocol=args.protocol, count_text=args.count_text, quota=args.quota, rekv_topk=args.rekv_topk, done=done)
    report_results(run_dir, samples, variants, args.shard)


if __name__ == "__main__":
    main()
