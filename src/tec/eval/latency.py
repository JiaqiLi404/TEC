"""Measure the cost of selection, video encoding, streaming and answering."""

from __future__ import annotations

import torch

STREAM_MODES = ("full", "evict", "pruned", "comp", "infinipot", "hermes")


def tile_tokens(tokens, steps: int):
    """Repeat visual features and advance timestamps at the original sampling interval."""
    from ..models.base import VisualTokens

    reps = -(-int(steps) // tokens.T)
    feats = tokens.feats.repeat(reps, 1, 1)[:steps]
    deep = None if tokens.deepstack is None else [
        layer.reshape(tokens.T, tokens.P, -1).repeat(reps, 1, 1)[:steps].reshape(steps * tokens.P, -1) for layer in tokens.deepstack]
    spacing = float(tokens.times[1] - tokens.times[0]) if tokens.T > 1 else 1.0
    times = tokens.times[0] + spacing * torch.arange(steps, dtype=tokens.times.dtype)
    saliency = None if tokens.saliency is None else tokens.saliency.repeat(reps, 1)[:steps]
    return VisualTokens(feats=feats, grid=tokens.grid, times=times, duration=spacing * steps, deepstack=deep,
                        saliency=saliency)


class Periodic:
    """Index features of a repeating video without copying each repetition."""

    def __init__(self, layer: torch.Tensor, n: int):
        self.layer, self.n = layer, int(n)

    def __getitem__(self, rows):
        return self.layer[torch.as_tensor(rows, device=self.layer.device).remainder(self.n)]


def streamed(tokens, steps: int):
    """Keep long timing inputs in host memory and reuse the original DeepStack features."""
    from dataclasses import replace

    long = tile_tokens(replace(tokens, feats=tokens.feats.cpu(), deepstack=None, saliency=None), steps)
    deep = None if tokens.deepstack is None else [Periodic(layer, tokens.N) for layer in tokens.deepstack]
    return replace(long, deepstack=deep)


def tile_keep(keep: torch.Tensor, steps: int, total: int, per_step: int) -> torch.Tensor:
    """Tokens kept over ``steps`` steps (index: step * per_step + place) repeated step by step over ``total`` steps."""
    keep = torch.sort(torch.as_tensor(keep).cpu()).values
    reps = max(1, -(-int(total) // int(steps)))
    tiled = (keep[None, :] + torch.arange(reps)[:, None] * (int(steps) * int(per_step))).flatten()
    return tiled[tiled < int(total) * int(per_step)]


def time_stream(engine, tokens, prompt, keep: torch.Tensor, mode: str, window: int = 2,
                comp: tuple[int, int] = (12, 18), keep_memory: bool = False, state: str = "aux", offload: bool = False,
                fast: int = 0, readers: str = "text", profile_from: int | None = None,
                kv_quant: int | None = None, triton: bool = False, withdraw: bool = False) -> dict:
    """Measure the time and cache size of each step, including blockwise eviction."""
    options = stream_options(mode, window, comp, state, readers, withdraw)
    if offload or fast:
        if mode not in ("full", "pruned"):
            raise ValueError("offload and fast take the full or the pruned stream")
        options = {**options, "offload": bool(offload), "fast": int(fast)}
    if kv_quant is not None:
        if not triton or mode in ("infinipot", "hermes"):
            raise ValueError("packed-cache timing requires the Triton stream backend")
        options = {**options, "kv_quant": int(kv_quant)}
    if triton:
        options = {**options, "triton": True}
    if profile_from is not None and (mode in ("infinipot", "hermes") or not 0 <= int(profile_from) < tokens.T):
        raise ValueError("profile_from is a step of the stream, not with infinipot or hermes")
    profiler = gpu_profiler() if profile_from is not None else None
    if profiler is not None and int(profile_from) == 0:
        profiler.start()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    steps, held, blocks = [], [], []  # held: the GPU memory allocated as each step (block) ends
    if mode == "infinipot":
        def per_step(last, seconds, positions):  # one call per block, which ends at step ``last``
            count = last + 1 - len(steps)
            steps.extend([(seconds / count, positions)] * count)
            blocks.append((int(last), int(count), float(seconds)))
            held.append(torch.cuda.memory_allocated() if cuda else 0)

        memory = engine.infinipot_memory(tokens, prompt, int(len(keep)), on_step=per_step)
        every = memory["keep"]  # per layer and key-value head
    elif mode == "hermes":
        def per_step(step, seconds, positions):  # after every step, its cut included, the GPU synchronised
            steps.append((seconds, positions))
            held.append(torch.cuda.memory_allocated() if cuda else 0)

        memory = engine.hermes_memory(tokens, prompt, int(len(keep)), on_step=per_step)
        every = memory["keep"]  # per layer
    else:
        def per_step(step, seconds, positions):  # after the step, the GPU synchronised
            steps.append((seconds, positions))
            held.append(torch.cuda.memory_allocated() if cuda else 0)
            if profiler is not None and step == int(profile_from) - 1:
                profiler.start()
            elif profiler is not None and step == tokens.T - 1:  # before the end of the video's last evictions
                profiler.stop()  # raises if it never started: profile_from was not right after a step or a block

        every = torch.arange(tokens.N) if mode.startswith("full") else keep
        memory = engine.stream_memory(tokens, prompt, every, on_step=per_step, **options)
    result = {"mode": mode, "window": int(window) if mode in ("evict", "comp") else None,
              "comp": list(options["comp"]) if mode == "comp" else None, "seconds": [s for s, _ in steps],
              "positions": [n for _, n in steps], "cache_bytes": cache_nbytes(memory["cache"]) if "cache" in memory else None,
              "kv_quant": options.get("kv_quant"), "triton": bool(triton),
              "end_allocated_gb": held[-1] / 2 ** 30 if held else 0.0,
              "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0}
    if mode == "infinipot":
        result["blocks"] = blocks
    if profiler is not None:
        result.update(gpu_ms=gpu_by_kind(profiler), profiled_steps=tokens.T - int(profile_from))
    if keep_memory:
        result["memory"], result["every"] = memory, every
    return result


def stream_options(mode: str, window: int, comp: tuple[int, int], state: str = "aux", readers: str = "text",
                   withdraw: bool = False) -> dict:
    """Translate a timing mode into the engine's stream settings."""
    if mode not in STREAM_MODES:
        raise ValueError(f"mode is one of {STREAM_MODES}")
    options = {"full": {"window": None}, "evict": {"window": int(window)}, "pruned": {"window": None, "feed": "kept"},
               "comp": {"window": int(window), "comp": tuple(int(x) for x in comp)}, "infinipot": {}, "hermes": {}}[mode]
    if mode == "comp" and state != "aux":  # Qwen3.5: the pruned tokens into the main linear-attention state
        options = {**options, "state": state}
    if mode == "comp" and readers != "text":  # who reads the pruned tokens (the engines' default: the text)
        options = {**options, "readers": readers}
    if withdraw:
        if mode != "comp":
            raise ValueError("withdraw takes the comp mode")
        options = {**options, "withdraw": True}
    return options


def cache_nbytes(cache) -> int:
    """Count the actual stored cache tensors, including low-bit codes and scales."""
    if hasattr(cache, "nbytes"):
        return int(cache.nbytes())
    return sum(x.numel() * x.element_size() for layer in cache.layers
               for x in (getattr(layer, "keys", None), getattr(layer, "values", None)) if x is not None)


def bench_kind(variant) -> str:
    """Identify the stream implementation used by a timing variant."""
    if variant.name == "full":
        return "full"
    if variant.infinipot:
        return "infinipot"
    if variant.hermes:
        return "hermes"
    if not variant.kv_stream:
        return "pruned"
    if variant.kv_delay:
        raise ValueError(f"'{variant.name}': the delayed-reader control has no latency benchmark")
    return "comp" if variant.kv_comp is not None else "evict"


def _attention_flops(query_shape, key_shape, value_shape, *args, out_shape=None, **kwargs) -> int:
    """Count operations for attention scores and value aggregation."""
    batch, heads, queries, width = query_shape
    return 2 * batch * heads * queries * key_shape[2] * (width + value_shape[3])


def counted_flops(fn):
    """Measure floating-point operations by stage during one forward pass."""
    from torch.utils.flop_counter import FlopCounterMode

    kernels = ("_scaled_dot_product_efficient_attention", "_scaled_dot_product_flash_attention",
               "_scaled_dot_product_cudnn_attention", "_scaled_dot_product_flash_attention_for_cpu")
    mapping = {getattr(torch.ops.aten, name): _attention_flops for name in kernels if hasattr(torch.ops.aten, name)}
    with FlopCounterMode(display=False, custom_mapping=mapping) as counter:
        out = fn()
    ops = {str(op): count / 1e12 for op, count in counter.get_flop_counts().get("Global", {}).items()}
    attention = sum(v for op, v in ops.items() if "attention" in op or "bmm" in op)
    return out, {"total": float(sum(ops.values())), "attention": float(attention)}


GPU_KINDS = {"linear": ("aten::mm", "aten::addmm", "aten::bmm"),  # the linear layers' products (and the rotary angles)
             "cache": ("aten::cat", "aten::copy_", "aten::clone", "aten::index", "aten::index_select")}
TRITON_KINDS = {"partial": "attention", "combine": "attention",  # qattn.attention: the new positions reading the cache
                "quantize_into": "cache",  # qattn.quantize_into: a step's keys and values written into a low-bit cache
                "matmul": "linear"}  # wquant.int8_matmul: the INT8 linear layers


def gpu_profiler():
    """A torch.profiler of the CPU and (when there is one) the GPU, not started yet (``gpu_by_kind`` reads it)."""
    from torch.profiler import ProfilerActivity, profile

    return profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else []))


def gpu_by_kind(prof) -> dict:
    """Group GPU time by the operations used to process the stream."""
    kinds = dict.fromkeys(("linear", "attention", "cache", "other"), 0.0)
    for event in prof.key_averages():
        name, ms = event.key, event.self_device_time_total / 1000
        if ms <= 0:
            continue
        if name in TRITON_KINDS:
            kinds[TRITON_KINDS[name]] += ms
        elif name.startswith("aten::"):  # the ops only: not their kernels again, nor the profiler's own events
            kind = "attention" if "attention" in name else next((k for k, ops in GPU_KINDS.items() if name in ops), "other")
            kinds[kind] += ms
    return kinds
