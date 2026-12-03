#!/usr/bin/env python
"""Compare the evidence written into timestamp representations."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.tec.config.env import load_env  # noqa: E402
from src.tec.data.samples import load_subset, shard  # noqa: E402
from src.tec.eval.runner import _grouped, folded, kept_budget, video_text_tokens  # noqa: E402
from src.tec.eval.stats import mean_ci  # noqa: E402
from src.tec.models.qwen3 import build_engine  # noqa: E402
from src.tec.selection.base import SelectionContext, budget_tokens, build_selector  # noqa: E402
from src.tec.video.loading import load_video  # noqa: E402

METHOD = "coverfold"
PARTS = ("time", "markers")
KINDS = ("keys", "values")


def stamp_cosines(full: dict, other: dict, places: torch.Tensor) -> dict:
    """{kind: [layers] mean cosine} of the cache columns at the prompt positions ``places`` (in both memories)."""
    if len(places) == 0:
        return {}
    a, b = torch.searchsorted(full["rows"], places), torch.searchsorted(other["rows"], places)
    out = {}
    for kind in KINDS:
        layers = []
        for x, y in zip(full["cache"].layers, other["cache"].layers):
            u, v = getattr(x, kind)[0][:, a], getattr(y, kind)[0][:, b]  # [kv heads, n, d]
            u, v = u.transpose(0, 1).flatten(1).float(), v.transpose(0, 1).flatten(1).float()
            layers.append(float(torch.nn.functional.cosine_similarity(u, v, dim=-1).mean()))
        out[kind] = layers
    return out


def stamp_vectors(full: dict, places: torch.Tensor, owner: torch.Tensor) -> dict:
    """{(step, rank within the step's time text): [layers] {kind: the heads' keys or values concatenated}} of every token's
    memory at the time-text positions ``places``."""
    columns = torch.searchsorted(full["rows"], places)
    steps = owner[places].tolist()
    keys, rank, last = [], 0, None
    for step in steps:
        rank = rank + 1 if step == last else 0
        keys.append((step, rank))
        last = step
    out = {key: [] for key in keys}
    for layer in full["cache"].layers:
        for i, key in enumerate(keys):
            out[key].append({kind: getattr(layer, kind)[0][:, columns[i]].flatten().float() for kind in KINDS})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default=None)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", default=None, help="i/n: the i-th of n video-level shards")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default="Qwen3-VL-4B-Thinking")
    parser.add_argument("--method", default=METHOD, help="the selector of pruning (with or without merging)")
    parser.add_argument("--ratio", type=float, default=0.125)
    parser.add_argument("--comp", default="0:18", help="a:b, the compensated layers")
    parser.add_argument("--window", type=int, default=4, help="the steps whose readers read the pruned tokens")
    parser.add_argument("--readers", default="all", choices=("all", "text", "stamps", "markers", "visual"))
    parser.add_argument("--count-text", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--frame-tokens", type=int, default=196)
    parser.add_argument("--decoder", default=None)
    args = parser.parse_args()

    env = load_env(args.env)
    samples = load_subset(env, args.subset)[: args.limit or None]
    suffix = ""
    if args.shard:
        index, count = (int(x) for x in args.shard.split("/"))
        samples = shard(samples, index, count)
        suffix = f".shard{index:03d}-of-{count:03d}"
    out_path = env.run_dir("analysis", "stamp-memory") / f"stamp-memory-{args.name}{suffix}.json"
    engine = build_engine(env.model_path(args.model), device=env.runtime.get("device", "cuda"),
                          dtype=env.runtime.get("dtype", "bfloat16"), attn=env.runtime.get("attn", "sdpa"))
    selector = build_selector(args.method)
    comp = tuple(int(x) for x in args.comp.split(":"))
    video_kwargs = {"patch_size": engine.patch_size, **({"decoder": args.decoder} if args.decoder else {}),
                    **({"frame_tokens": args.frame_tokens} if args.frame_tokens else {})}
    vision = (engine.model.config.vision_start_token_id, engine.model.config.vision_end_token_id)
    sums = {(m, p, k): None for m in ("pruned", "comp", "ref") for p in PARTS for k in KINDS}
    counts = {(m, p): 0 for m in ("pruned", "comp", "ref") for p in PARTS}
    previous = None  # the previous video's every-token keys and values at its stamps: {(step, rank): [layers][kind]}
    per_video = []
    start = time.perf_counter()
    groups = _grouped(samples)
    with torch.inference_mode():
        for number, group in enumerate(groups, 1):
            video = load_video(group[0].video_path, **video_kwargs)
            tokens = engine.encode_video(video, saliency=bool(getattr(selector, "needs_saliency", False)))
            prompt = engine.build_prompt(tokens, group[0].query)  # the video part does not depend on the question
            budget = (kept_budget(tokens.N, video_text_tokens(prompt), args.ratio) if args.count_text
                      else budget_tokens(tokens.N, args.ratio))
            selection = selector.select(SelectionContext(tokens=tokens, prompt=prompt), budget)
            keep = selection.keep.to(engine.device)
            source = folded(tokens, selection) if selection.feats is not None else tokens
            full = engine.stream_memory(tokens, prompt, torch.arange(tokens.N, device=engine.device), window=None)
            memories = {"pruned": engine.stream_memory(source, prompt, keep, window=None, feed="kept"),
                        "comp": engine.stream_memory(source, prompt, keep, window=args.window, comp=comp,
                                                     readers=args.readers)}
            ids, owner = prompt.input_ids.to(engine.device), prompt.step_of_pos.to(engine.device)
            is_video = torch.zeros(len(ids), dtype=torch.bool, device=engine.device)
            is_video[prompt.video_pos] = True
            marker = (ids == vision[0]) | (ids == vision[1])
            places = {"time": ((owner >= 0) & ~is_video & ~marker).nonzero(as_tuple=True)[0],
                      "markers": ((owner >= 0) & marker).nonzero(as_tuple=True)[0]}
            row = {"video": group[0].video_id}
            for name, memory in memories.items():
                for part, where in places.items():
                    cos = stamp_cosines(full, memory, where)
                    if not cos:
                        continue
                    for kind in KINDS:
                        layer_sum = np.asarray(cos[kind]) * len(where)
                        key = (name, part, kind)
                        sums[key] = layer_sum if sums[key] is None else sums[key] + layer_sum
                        row[f"{name}/{part}/{kind}"] = float(np.mean(cos[kind]))
                    counts[(name, part)] += len(where)
            stamps = stamp_vectors(full, places["time"], owner)
            if previous is not None:  # the reference: an unrelated video's timestamps at the same places
                shared = sorted(set(stamps) & set(previous))
                if shared:
                    for kind in KINDS:
                        cos = np.array([[float(torch.nn.functional.cosine_similarity(stamps[key][layer][kind],
                                                                                     previous[key][layer][kind], dim=0))
                                         for key in shared] for layer in range(len(full["cache"].layers))]).mean(1)
                        sums[("ref", "time", kind)] = cos * len(shared) if sums[("ref", "time", kind)] is None                             else sums[("ref", "time", kind)] + cos * len(shared)
                        row[f"ref/time/{kind}"] = float(cos.mean())
                    counts[("ref", "time")] += len(shared)
            previous = stamps
            per_video.append(row)
            del full, memories
            if number % 20 == 0 or number == len(groups):
                print(f"[stamp-memory] video {number}/{len(groups)}  elapsed {(time.perf_counter() - start) / 60:.1f} min",
                      flush=True)
    layers = {f"{m}/{p}/{k}": (sums[(m, p, k)] / max(counts[(m, p)], 1)).tolist()
              for m in ("pruned", "comp", "ref") for p in PARTS for k in KINDS if sums[(m, p, k)] is not None}
    report = {"args": vars(args), "videos": len(per_video), "layers": layers, "per_video": per_video}
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {out_path}")
    clusters = np.arange(len(per_video))
    for part in PARTS:
        for kind in KINDS:
            pruned = np.array([r.get(f"pruned/{part}/{kind}", np.nan) for r in per_video])
            comped = np.array([r.get(f"comp/{part}/{kind}", np.nan) for r in per_video])
            ok = ~(np.isnan(pruned) | np.isnan(comped))
            gap_mean, gap_lo, gap_hi = mean_ci(comped[ok] - pruned[ok], clusters[ok])
            restored = (comped[ok] - pruned[ok]).mean() / max((1.0 - pruned[ok]).mean(), 1e-9)
            print(f"{part:7s} {kind:6s} cos to every token: pruning {pruned[ok].mean():.4f}  compensation {comped[ok].mean():.4f}"
                  f"  difference {gap_mean:+.4f} [{gap_lo:+.4f}, {gap_hi:+.4f}]  share of the loss restored {restored:.0%}")
    for kind in KINDS:
        ref = np.array([r[f"ref/time/{kind}"] for r in per_video if f"ref/time/{kind}" in r])
        if len(ref):
            print(f"time    {kind:6s} reference - two different videos' timestamps at the same places: {ref.mean():.4f} "
                  f"({len(ref)} pairs of videos)")


if __name__ == "__main__":
    main()
