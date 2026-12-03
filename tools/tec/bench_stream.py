#!/usr/bin/env python
"""Measure stream-update latency and cache size on a repeated video."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.tec.config.benchmarks import Benchmark, DEFAULT_METHODS, DEFAULT_RATIOS, MODELS, SUBSETS  # noqa: E402
from src.tec.config.env import load_env  # noqa: E402
from src.tec.data.samples import load_subset  # noqa: E402
from src.tec.eval.latency import (bench_kind, counted_flops, streamed,  # noqa: E402
                                      tile_keep, tile_tokens, time_stream)
from src.tec.eval.runner import Variant, folded, variant_budget, video_text_tokens  # noqa: E402
from src.tec.models.qwen3 import build_engine  # noqa: E402
from src.tec.selection import Selection, SelectionContext  # noqa: E402
from src.tec.video.loading import load_video  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default=None)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--benchmark", choices=("charades_sta", "activitynet"),
                      help="use a grounding preset to time streaming updates; QA retrieval is not measured")
    data.add_argument("--subset", help="dataset/split for a custom timing run with --variants")
    parser.add_argument("--index", type=int, default=0, help="which query's video to repeat")
    parser.add_argument("--frame-tokens", type=int, default=196, help="at most this many tokens a step (196 by default)")
    parser.add_argument("--count-text", action=argparse.BooleanOptionalAction, default=True, help="the timestamp text counts toward the budget")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model-size", choices=MODELS, help="benchmark checkpoint size (default: 4b)")
    parser.add_argument("--model", help="checkpoint for a custom --subset (default: Qwen3-VL-4B-Thinking)")
    parser.add_argument("--methods", nargs="+", choices=("full", "coverfold", "coverfold+tec", "dtd", "dtd+tec",
                                                         "novacov", "novacov+tec"),
                        help="streaming methods to time with --benchmark (default: coverfold+tec)")
    parser.add_argument("--ratios", nargs="+", type=float,
                        help="retained token fractions for compressed methods (default: 0.125)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--variants", nargs="+", help="explicit selector and cache specifications for --subset")
    parser.add_argument("--lengths", nargs="+", type=float,
                        help="stream lengths in minutes (default: 1 with --benchmark, 10 and 60 with --subset)")
    parser.add_argument("--select-on", type=float, default=None,
                        help="reference selection length in minutes for --subset (default: shortest requested length)")
    parser.add_argument("--offload-full", action="store_true",
                        help="with --variants: every token's cache in host memory, the stream before its last minute untimed "
                             "and fed by whole minutes, then the question timed")
    parser.add_argument("--stages", action="store_true",
                        help="with --variants: the stage table - every row's question timed, TFLOPs of every stage, the "
                             "language model's last minute under torch.profiler")
    parser.add_argument("--count-only", action="store_true",
                        help="with --variants: only the stream's TFLOPs, counted once per row (nothing timed; not every "
                             "token in host memory)")
    parser.add_argument("--weight-bits", type=int, choices=(8,), default=None,
                        help="the language model's linear layers in INT8, per output channel (models/wquant.py)")
    parser.add_argument("--kv-quant", type=int, choices=(16, 8, 4),
                        help="read BF16, INT8 or INT4 cache entries with the same Triton kernel")
    args = parser.parse_args(argv)
    if args.benchmark:
        if args.variants or args.model or args.select_on is not None:
            parser.error("--model, --variants and --select-on require --subset; benchmark selection uses each stream's length")
        args.model_size = args.model_size or "4b"
        args.methods = args.methods or DEFAULT_METHODS
        args.ratios = args.ratios or DEFAULT_RATIOS
        if any(not 0 < ratio < 1 for ratio in args.ratios):
            parser.error("--ratios must be fractions between zero and one")
        if args.offload_full or args.stages or args.kv_quant is not None:
            parser.error("use --subset for answer profiling, host offloading or custom cache precision")
        preset = Benchmark(args.benchmark, args.model_size)
        args.subset = SUBSETS[preset.dataset]
        args.model, args.prompt, args.decoder = preset.checkpoint, preset.prompt, preset.decoder
        args.method_names = {v.spec: method if method == "full" else f"{method}@{v.ratio:g}"
                             for method in args.methods for v in preset.variants([method], args.ratios)}
        args.variants = list(args.method_names)
    else:
        if not args.variants or args.methods or args.ratios or args.model_size:
            parser.error("--subset requires --variants; --methods, --ratios and --model-size require --benchmark")
        args.model, args.prompt, args.decoder = args.model or "Qwen3-VL-4B-Thinking", "v1", None
    args.lengths = args.lengths or ([1.0] if args.benchmark else [10.0, 60.0])
    if any(m <= 0 or not np.isfinite(m) for m in args.lengths) or (args.stages and min(args.lengths) < 1):
        parser.error("stream lengths must be positive and stage profiling requires at least one minute")
    if args.select_on is not None and (args.select_on <= 0 or not np.isfinite(args.select_on)):
        parser.error("--select-on must be a positive number of minutes")
    if args.kv_quant is not None and args.offload_full and args.kv_quant != 16:
        parser.error("--offload-full with --kv-quant only as --kv-quant 16")
    if args.count_only and (args.stages or args.offload_full):
        parser.error("--count-only times nothing: not with --stages or --offload-full")
    return args


def reserve_run(run_dir, args):
    """Give each named timing run its own output, including when two processes start together."""
    path = run_dir / "manifest.json"
    conflict = f"{run_dir} already contains timing results. Choose a different --name."
    if args.benchmark and (run_dir / "variants.jsonl").exists():
        raise FileExistsError(conflict)
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump({"args": vars(args)}, file, indent=2)
    except FileExistsError:
        if args.benchmark:
            raise FileExistsError(conflict) from None
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise FileExistsError(conflict) from None
        if previous.get("args", {}).get("benchmark"):
            raise FileExistsError(conflict)


def main():
    args = parse_args()
    env = load_env(args.env)
    sample = load_subset(env, args.subset)[args.index]
    run_dir = env.run_dir("latency", args.name)
    reserve_run(run_dir, args)
    engine = build_engine(env.model_path(args.model), device=env.runtime.get("device", "cuda"),
                          dtype=env.runtime.get("dtype", "bfloat16"), attn=env.runtime.get("attn", "sdpa"),
                          prompt=args.prompt)
    if args.weight_bits:
        from src.tec.models.wquant import quantize_weights

        quantize_weights(engine.lm)
    video = load_video(sample.video_path, patch_size=engine.patch_size, frame_tokens=args.frame_tokens, decoder=args.decoder)
    vit_ms = vit_tflops = None
    # Warm up the vision tower before timing the shared encoder.
    engine.encode_video(video)
    engine._sync()
    tick = time.perf_counter()
    plain = engine.encode_video(video)
    engine._sync()
    vit_ms = 1000 * (time.perf_counter() - tick) / plain.T
    if args.stages:
        vit_tflops = counted_flops(lambda: engine.encode_video(video))[1]["total"] / plain.T
    if args.benchmark:
        base = plain
    else:
        del plain
        base = engine.encode_video(video, saliency=True)  # StreamingTOM and VisionZip read the tower's attention.
    if base.T < 2:
        raise ValueError("the source video needs at least two temporal steps; choose a different --index")
    spacing = float(base.times[1] - base.times[0])
    manifest = {"args": vars(args), "env": env.name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tokens_per_step": base.P,
                "spacing_s": spacing, "video": sample.video_id, "vit_ms": vit_ms, "vit_tflops": vit_tflops,
                "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"vision tower: {vit_ms:.1f} ms per step", flush=True)
    by_variant(engine, base, sample, args, run_dir, vit_ms, vit_tflops)


def selected(engine, variant, kind: str, tokens, prompt, budget: int, timed: bool):
    """Prepare the retained features and time the selector on the reference clip."""
    if kind == "full":
        return Selection(torch.arange(tokens.N)), 0.0
    if kind in ("infinipot", "hermes"):  # they select inside their own stream
        return Selection(torch.arange(budget)), 0.0
    select_s = 0.0
    for i in range(2 if timed else 1):
        engine._sync()
        tick = time.perf_counter()
        selection = variant.selector.select(SelectionContext(tokens=tokens, prompt=prompt), budget)
        engine._sync()
        select_s = time.perf_counter() - tick
        if timed and i == 0:
            del selection
    return selection, select_s


def stages(engine, stream, prompt, keep, kind: str, window: int, comp, variant, offload: bool, per_minute: int,
           max_new_tokens: int, kv_quant: int | None = None) -> dict:
    """Measure video encoding, streaming and answering at the requested length."""
    steps = stream.T
    options = {"state": variant.kv_state, "readers": variant.kv_readers, "offload": offload,
               "fast": steps - per_minute if offload else 0, "kv_quant": kv_quant, "triton": kv_quant is not None,
               "withdraw": variant.kv_withdraw}
    profiled = time_stream(engine, stream, prompt, keep, kind, window, comp, keep_memory=offload,
                           profile_from=steps - per_minute, **options)
    out = {"llm_gpu_ms": {k: ms / profiled["profiled_steps"] for k, ms in profiled["gpu_ms"].items()},
           "stream_tflops": None, "stream_attn_tflops": None}
    if not offload:
        del profiled
        profiled, counts = counted_flops(lambda keep=keep: time_stream(engine, stream, prompt, keep, kind, window, comp,
                                                             keep_memory=True, **options))
        out.update(stream_tflops=counts["total"], stream_attn_tflops=counts["attention"])
    memory, every = profiled.pop("memory"), profiled["every"]
    counts = counted_flops(lambda: engine.run(stream, prompt, every, max_new_tokens=max_new_tokens, memory=memory))[1]
    out.update(answer_tflops=counts["total"], answer_attn_tflops=counts["attention"])
    return out


def by_variant(engine, base, sample, args, run_dir, vit_ms: float, vit_tflops: float | None = None) -> None:
    """Time each method on the same video at the requested stream lengths."""
    spacing = float(base.times[1] - base.times[0])
    per_minute = int(round(60 / spacing))
    width = next(engine.lm.parameters()).element_size()
    def nbytes(tensor):
        return tensor.numel() * tensor.element_size() if tensor is not None else 0

    held_by_base = nbytes(base.feats) + sum(nbytes(layer) for layer in base.deepstack or []) + nbytes(base.saliency)
    shortest = min(args.lengths)
    reference_steps = max(1, int(round((args.select_on or shortest) * 60 / spacing)))
    reference_prompt = None if args.benchmark else engine.build_prompt(streamed(base, reference_steps), sample.query)
    warm_steps = min(reference_steps, 2 * per_minute) if args.benchmark else 2 * per_minute
    warm_prompt = engine.build_prompt(streamed(base, warm_steps), sample.query)
    chosen = {}  # Custom runs can repeat a shorter selection across several stream lengths.
    others = [n for n in args.variants if n != "full"]
    with open(run_dir / "variants.jsonl", "w", encoding="utf-8") as out:
        for minutes in sorted(args.lengths):
            steps = max(1, int(round(minutes * 60 / spacing)))
            plain_stream = streamed(base, steps)
            prompt = engine.build_prompt(plain_stream, sample.query)
            select_steps = steps if args.benchmark else reference_steps
            select_prompt = prompt if args.benchmark else reference_prompt
            text = video_text_tokens(prompt)
            embeds = (plain_stream.N + text) * engine.lm.config.hidden_size * width
            every = ["full"] if "full" in args.variants else []
            for name in (every + others if minutes == shortest else others + every):
                if name.split("@")[0].split("+")[-1].split(":")[0] in ("flashvid", "holitom", "semvid_v1"):
                    print(f"{name}: sees the whole video (and the question) before it selects - no stream", flush=True)
                    continue
                variant = Variant.parse(name)
                kind = bench_kind(variant)
                stream = plain_stream
                merge = args.benchmark and (variant.kv_fold or
                                            (kind == "pruned" and getattr(variant.selector, "fold", False)))
                held_by_bench = held_by_base + embeds
                window = variant.kv_window if variant.kv_window is not None else 4
                comp = variant.kv_comp or (0, 18)
                budget = variant_budget(variant, stream, prompt, args.count_text) if kind != "full" else stream.N
                select_budget = budget if steps == select_steps else max(1, int(round(budget * select_steps / steps)))
                row = {"variant": name, "kind": kind, "minutes": minutes, "steps": steps, "vit_ms": vit_ms,
                       "vit_tflops": vit_tflops, "select_steps": select_steps, "budget": budget, "select_budget": select_budget}
                if args.benchmark:
                    row.update(variant=args.method_names[name], spec=name)
                label = row["variant"]
                display = label if args.benchmark else f"{label[:70]:>70}"
                try:
                    if not args.count_only:
                        warm = tile_tokens(base, warm_steps)
                        warm_budget = variant_budget(variant, warm, warm_prompt, args.count_text)
                        warm_selection, _ = selected(engine, variant, kind, warm, warm_prompt, warm_budget, timed=False)
                        if merge:
                            warm = folded(warm, warm_selection)
                        time_stream(engine, warm, warm_prompt, warm_selection.keep, kind, window, comp, state=variant.kv_state,
                                    readers=variant.kv_readers, kv_quant=args.kv_quant,
                                    triton=args.kv_quant is not None, withdraw=variant.kv_withdraw)
                        del warm, warm_selection
                    if kind in ("full", "infinipot", "hermes"):
                        selection, select_s = selected(engine, variant, kind, stream, prompt, budget, timed=False)
                        keep = selection.keep
                        del selection
                    else:
                        if args.benchmark or (name, select_budget) not in chosen:
                            tokens = tile_tokens(base, select_steps)
                            selection, select_s = selected(engine, variant, kind, tokens, select_prompt, select_budget, timed=True)
                            keep = selection.keep.cpu()
                            select_tf = counted_flops(lambda: variant.selector.select(
                                SelectionContext(tokens=tokens, prompt=select_prompt), select_budget))[1]["total"] \
                                if args.stages else None
                            if merge:
                                # Use the same folded features as evaluation, keeping the repeated video in host memory.
                                reference = folded(tokens, selection)
                                stream = replace(reference, feats=reference.feats.cpu())
                                held_by_bench += sum(nbytes(layer) for layer in reference.deepstack or [])
                                del reference
                            elif not args.benchmark:
                                chosen[name, select_budget] = (keep, select_s, select_tf)
                            del tokens, selection
                        else:
                            keep, select_s, select_tf = chosen[name, select_budget]
                        keep = tile_keep(keep, select_steps, steps, base.P)
                        if select_tf is not None:
                            row["select_tflops"] = select_tf / select_steps
                    if args.count_only:  # the stream's TFLOPs, counted once - nothing timed
                        counts = counted_flops(lambda keep=keep: time_stream(engine, stream, prompt, keep, kind, window, comp,
                                                                   state=variant.kv_state, readers=variant.kv_readers,
                                                                   kv_quant=args.kv_quant, triton=args.kv_quant is not None,
                                                                   withdraw=variant.kv_withdraw))[1]
                        row.update(stream_tflops=counts["total"], stream_attn_tflops=counts["attention"], kept=int(len(keep)))
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        print(f"{display} @ {minutes:g} min: {counts['total']:.1f} TFLOPs in the stream (attention "
                              f"{counts['attention']:.1f})", flush=True)
                        del keep, stream
                        torch.cuda.empty_cache()
                        continue
                    offload = bool(args.offload_full) and kind == "full"
                    result = time_stream(engine, stream, prompt, keep, kind, window, comp, state=variant.kv_state,
                                         keep_memory=offload or args.stages, offload=offload,
                                         fast=steps - per_minute if offload else 0, readers=variant.kv_readers,
                                         kv_quant=args.kv_quant, triton=args.kv_quant is not None,
                                         withdraw=variant.kv_withdraw)
                    last = np.asarray(result["seconds"][-per_minute:])
                    row.update(llm_ms=1000 * float(last.mean()), select_ms=1000 * select_s / select_steps,
                               held_gb=result["end_allocated_gb"] - held_by_bench / 2 ** 30, peak_gb=result["peak_gb"],
                               bench_gb=held_by_bench / 2 ** 30, positions=int(result["positions"][-1]), kept=int(len(keep)),
                               cache_gb=(result["cache_bytes"] or 0) / 2 ** 30, stream_s=float(np.sum(result["seconds"])),
                               last_step_ms=1000 * float(result["seconds"][-1]),
                               minute_ms=[round(1000 * float(np.mean(result["seconds"][i:i + per_minute])), 2)
                                          for i in range(0, steps, per_minute)] if not offload else None)
                    row["step_ms"] = row["llm_ms"] + row["select_ms"]  # what differs between the methods
                    row["total_ms"] = row["step_ms"] + vit_ms  # with the vision tower: the step from frames to cache
                    if "blocks" in result:  # InfiniPot-V: each block's last step, steps and seconds
                        row["blocks"] = result["blocks"]
                    if offload or args.stages:  # the question on the memory, timed to its first answer token
                        answer = engine.run(stream, prompt, result["every"], max_new_tokens=args.max_new_tokens,
                                            memory=result.pop("memory"))
                        row.update(ttft_s=answer.timing["prefill_s"], decode_s=answer.timing["decode_s"],
                                   answer=answer.text, new_tokens=len(answer.token_ids))
                        if offload:
                            row.update(offload=True, fast_steps=steps - per_minute)
                        del answer
                    del result
                    if args.stages:
                        torch.cuda.empty_cache()
                        row.update(stages(engine, stream, prompt, keep, kind, window, comp, variant, offload, per_minute,
                                          args.max_new_tokens, args.kv_quant))
                    del keep
                except (torch.OutOfMemoryError, RuntimeError) as error:
                    if "out of memory" not in str(error).lower():
                        raise
                    row["oom"] = str(error).splitlines()[0][:160]
                del stream
                torch.cuda.empty_cache()
                out.write(json.dumps(row) + "\n")
                out.flush()
                if row.get("oom"):
                    print(f"{label} @ {minutes:g} min: out of GPU memory", flush=True)
                else:
                    print(f"{display} @ {minutes:g} min: {row['step_ms']:.1f} ms/step at the end (language model "
                          f"{row['llm_ms']:.1f} + selection {row['select_ms']:.2f}), held {row['held_gb']:.2f} GiB "
                          f"(cache {row['cache_gb']:.2f}{' in host memory' if row.get('offload') else ''}), peak "
                          f"{row['peak_gb']:.1f} GiB" + (f"; the question {row['ttft_s']:.2f} s to its first answer token"
                                                       if 'ttft_s' in row else ""), flush=True)
                    if args.stages:
                        gpu = "  ".join(f"{kind} {ms:.2f}" for kind, ms in row["llm_gpu_ms"].items())
                        print(f"{'':>70}   last minute's GPU ms per step: {gpu}; TFLOPs: stream "
                              f"{row['stream_tflops'] or float('nan'):.1f} (attention {row['stream_attn_tflops'] or float('nan'):.1f}), "
                              f"answer {row['answer_tflops']:.3f}, vision tower {vit_tflops:.4f} and selection "
                              f"{row.get('select_tflops') or 0:.5f} per step", flush=True)


if __name__ == "__main__":
    main()
