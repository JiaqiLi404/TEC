"""Encode each video once and append one resumable record per question and method."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

import torch

from ..data.samples import Sample, ask_time
from ..selection.base import Selection, SelectionContext, budget_tokens, check_selection
from ..utils.allocation import step_counts
from ..video.loading import load_video
from ..models.rekv import rekv_choice
from .variants import Variant
from . import ovobench
from .metrics import parse_span, temporal_iou


def _grouped(samples: Iterable[Sample]) -> list[list[Sample]]:
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(sample.video_path, []).append(sample)
    return list(groups.values())


def load_done(path: Path) -> dict[tuple[str, str], dict]:
    """Existing records keyed by (uid, variant). A torn final line from an interrupted run is cut off."""
    done = {}
    if not path.exists():
        return done
    valid_bytes = 0
    with open(path, "rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break
            if raw.strip():
                record = json.loads(raw)
                done[(record["uid"], record["variant"])] = record
            valid_bytes += len(raw)
    if valid_bytes != path.stat().st_size:
        with open(path, "r+b") as stream:
            stream.truncate(valid_bytes)
    return done


def load_done_run(path: Path) -> dict[tuple[str, str], dict]:
    """Read completed questions across shards so a run can resume on another machine."""
    done = load_done(path)
    for other in sorted(path.parent.glob("records*.jsonl")):
        if other == path:
            continue
        with open(other, "rb") as stream:
            for raw in stream:
                if raw.endswith(b"\n") and raw.strip():
                    record = json.loads(raw)
                    done.setdefault((record["uid"], record["variant"]), record)
    return done


def answer_stem(query: str) -> str:
    """Suggest the usual grounding prefix for speculative decoding."""
    return f"\n\nThe given query '{query}' happens in the"


def video_text_tokens(prompt) -> int:
    """The timestamp text and vision markers of a prompt's video part (the template before it not counted)."""
    is_video = torch.zeros(len(prompt.input_ids), dtype=torch.bool)
    is_video[prompt.video_pos.cpu()] = True
    return int(((prompt.step_of_pos.cpu() >= 0) & ~is_video).sum())


def step_text(prompt, steps: int) -> list[int]:
    """Each step's timestamp text and vision markers in a prompt (``video_text_tokens`` step by step)."""
    is_video = torch.zeros(len(prompt.input_ids), dtype=torch.bool)
    is_video[prompt.video_pos.cpu()] = True
    owner = prompt.step_of_pos.cpu()
    return torch.bincount(owner[(owner >= 0) & ~is_video], minlength=int(steps)).tolist()


def step_quotas(variant, tokens, prompt) -> torch.Tensor | None:
    if variant.per_step or variant.ratio >= 1.0:
        return None
    return step_counts(tokens.P, step_text(prompt, tokens.T), variant.ratio)


def variant_budget(variant, tokens, prompt, count_text: bool) -> int:
    """Apply a fixed per-step allowance or a share of the timestamp-inclusive video budget."""
    if variant.per_step:
        return min(int(tokens.N), int(variant.per_step) * int(tokens.T))
    return (kept_budget(tokens.N, video_text_tokens(prompt), variant.ratio) if count_text
            else budget_tokens(tokens.N, variant.ratio))


def kept_budget(visual: int, text: int, ratio: float) -> int:
    """Reserve every timestamp and marker before allocating the visual budget."""
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    return max(1, min(int(visual), int(round((visual + text) * ratio)) - int(text)))


def folded(tokens, selection: Selection):
    """Replace retained visual and DeepStack features at their original positions."""
    if selection.feats is None:
        raise ValueError("fold=1 requires a selector that merges visual features")
    feats = tokens.feats.reshape(tokens.N, -1).clone()
    feats[selection.keep] = selection.feats.to(feats.dtype)
    deep = tokens.deepstack
    if deep is not None and selection.deepstack is not None:
        deep = [layer.clone().index_copy_(0, selection.keep.to(layer.device), merged.to(layer.dtype))
                for layer, merged in zip(deep, selection.deepstack)]
    return replace(tokens, feats=feats.reshape(tokens.feats.shape), deepstack=deep)


def swapped(tokens, keep: torch.Tensor):
    """Exchange discarded content between distant steps for the temporal binding control."""
    leaving = torch.ones(tokens.N, dtype=torch.bool)
    leaving[keep.cpu()] = False
    shift = tokens.T // 2
    feats = tokens.feats.reshape(tokens.T, tokens.P, -1)
    moved = feats.roll(-shift, dims=0).reshape(tokens.N, -1)
    mask = leaving.to(feats.device)[:, None]
    new = torch.where(mask, moved, feats.reshape(tokens.N, -1)).reshape(tokens.feats.shape)
    deep = tokens.deepstack
    if deep is not None:
        deep = [torch.where(leaving.to(layer.device)[:, None],
                            layer.reshape(tokens.T, tokens.P, -1).roll(-shift, dims=0).reshape(tokens.N, -1), layer)
                for layer in deep]
    return replace(tokens, feats=new, deepstack=deep)


def build_stream_memory(engine, variant: Variant, ctx: SelectionContext, selection: Selection) -> dict:
    """Encode the selected stream and apply its cache interventions before answering."""
    pruned_source = folded(ctx.tokens, selection) if variant.kv_fold else ctx.tokens
    source = swapped(pruned_source, selection.keep) if variant.kv_swap else pruned_source
    settings = {"comp": variant.kv_comp, "readers": variant.kv_readers,
                "delay": variant.kv_delay, "flush": variant.kv_flush, "blind": variant.kv_blind,
                "feed": variant.kv_feed, "state": variant.kv_state, "kv_quant": variant.kv_quant,
                "withdraw": variant.kv_withdraw}
    defaults = {"readers": "text", "feed": "all", "state": "aux", "delay": 0, "flush": False, "withdraw": False}
    options = {key: value for key, value in settings.items() if value != defaults.get(key)}
    memory = engine.stream_memory(source, ctx.prompt, selection.keep, variant.kv_window, **options)
    if variant.kv_textkv is not None:
        if variant.kv_textkv == "full":
            donor = engine.stream_memory(ctx.tokens, ctx.prompt, torch.arange(ctx.tokens.N), None)
            memory = with_text_kv(memory, donor, ctx.prompt)
        else:
            pruned = engine.stream_memory(pruned_source, ctx.prompt, selection.keep, None, feed="kept")
            memory = (with_text_kv(memory, pruned, ctx.prompt) if variant.kv_textkv == "prune"
                      else with_text_kv(pruned, memory, ctx.prompt))
    if variant.kv_q8:
        quantize_kv(memory["cache"])
    return memory


def with_text_kv(target: dict, donor: dict, prompt) -> dict:
    """Exchange text keys and values between streams to isolate what timestamps carry."""
    import copy

    is_video = torch.zeros(len(prompt.input_ids), dtype=torch.bool)
    is_video[prompt.video_pos.cpu()] = True
    rows, donor_rows = target["rows"].cpu(), donor["rows"].cpu()
    text = (~is_video[rows]).nonzero(as_tuple=True)[0]
    where = torch.searchsorted(donor_rows, rows[text])
    if not torch.equal(donor_rows[where], rows[text]):
        raise ValueError("with_text_kv: the donor lacks text positions of the target")
    out = dict(target, cache=copy.deepcopy(target["cache"]))
    for mine, theirs in zip(out["cache"].layers, donor["cache"].layers):
        index_t, index_d = text.to(mine.keys.device), where.to(theirs.keys.device)
        mine.keys[:, :, index_t] = theirs.keys[:, :, index_d].to(mine.keys.dtype)
        mine.values[:, :, index_t] = theirs.values[:, :, index_d].to(mine.values.dtype)
    return out


def quantize_kv(cache, bits: int = 8) -> None:
    """Round the final cache to INT8 precision for the mediation control."""
    qmax = 2 ** (bits - 1) - 1
    for layer in cache.layers:
        for name in ("keys", "values"):
            x = getattr(layer, name)
            scale = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) / qmax
            setattr(layer, name, ((x.float() / scale).round().clamp(-qmax, qmax) * scale).to(x.dtype))


def score_answer(sample: Sample, text: str):
    """Return the task score and the fields needed to interpret a generated answer."""
    if sample.task == "qa":
        choice = rekv_choice(text, len(sample.extra["options"]))
        answer = sample.extra.get("answer")
        span, score = None, None if answer is None else float(choice == answer)
        qa = {"choice": choice, "answer": answer,
              "meta": {k: sample.extra.get(k) for k in ("category", "level", "duration_group", "topic")}}
    elif sample.task == "ovo":
        response, task = ovobench.final_line(text), sample.extra["ovo"]
        options = sample.extra.get("options")
        span = None
        score = float(ovobench.score(task, response, sample.extra["answer"], options and len(options)))
        qa = {"response": response, "answer": sample.extra["answer"],
              "official": ovobench.official_score(task, response, sample.extra["answer"]),
              "ovo": {k: sample.extra.get(k) for k in ("ovo", "category", "item", "point")}}
    else:
        span, qa = parse_span(text), {}
        score = temporal_iou(span, sample.target) if sample.target else None
    return span, score, qa


def encode_retrieval(engine, tokens, prompt, variant: Variant, selection: Selection | None, budget: int):
    """Encode the selected evidence into the retrieval baseline's video memory."""
    if variant.infinipot:
        return engine.infinipot_rekv_memory(tokens, prompt, budget)
    if variant.hermes:
        return engine.hermes_rekv_memory(tokens, prompt, budget)
    merged = selection.feats is not None and (not variant.kv_stream or variant.kv_fold)
    source = folded(tokens, selection) if merged else tokens
    options = {}
    if variant.kv_stream:
        options.update(comp=variant.kv_comp, readers=variant.kv_readers, reach=variant.kv_window)
        if variant.kv_state != "aux":
            options["state"] = variant.kv_state
    if selection.late is not None and len(selection.late) > 2:
        options["capture"] = int(selection.late[0])
    return engine.rekv_memory(source, prompt, selection.keep, **options)


def run_sweep(engine, samples: list[Sample], variants: list[Variant], out_path: Path, *,
              video_kwargs: dict | None = None, max_new_tokens: int = 64, prefetch: int = 2, log_every: int = 20,
              log: Callable[[str], None] | None = None, protocol: str = "full", count_text: bool = False,
              quota: str = "video", rekv_topk: int | None = None, done: dict | None = None) -> None:
    """Encode each video and evaluate unfinished questions at each budget."""
    if protocol not in ("full", "rekv"):
        raise ValueError("protocol is full or rekv")
    rekv = protocol == "rekv"
    if rekv_topk is not None and (not rekv or int(rekv_topk) < 1):
        raise ValueError("rekv_topk: the blocks a question retrieves under protocol=rekv (at least one)")
    retrieve = {} if rekv_topk is None else {"topk": int(rekv_topk)}

    def rekv_comp(v):
        return (v.kv_comp is not None and v.kv_window is not None and not v.kv_delay and not v.kv_withdraw
                and not v.kv_swap and not v.kv_textkv and not v.kv_q8)

    if rekv and (any(s.task not in ("qa", "grounding", "ovo") for s in samples)
                 or any(v.kv_stream and not rekv_comp(v) for v in variants) or any(v.kv_quant for v in variants)):
        raise ValueError("protocol=rekv supports pruning and windowed TEC with reader, layer, folding and state controls")
    if not rekv and any(s.task in ("qa", "ovo") for s in samples):
        raise ValueError("multiple-choice questions run under protocol=rekv")
    if any(v.infinipot and v.infinipot != ("rekv" if rekv else "stream") for v in variants):
        raise ValueError("InfiniPot-V is infinipot_rekv under protocol=rekv (ReKV's blocks), infinipot otherwise")
    if any(v.hermes and v.hermes != ("rekv" if rekv else "stream") for v in variants):
        raise ValueError("HERMES is hermes_rekv under protocol=rekv (ReKV's blocks), hermes otherwise")
    if quota not in ("video", "step") or (quota != "video" and (not count_text or any(
            v.infinipot or v.hermes or (v.ratio < 1.0 and not v.per_step and not getattr(v.selector, "step_quotas", False))
            for v in variants))):
        raise ValueError("per-patch quotas require timestamp accounting and a selector that accepts per-patch counts")
    if any("ask" in s.extra and not ((s.task == "grounding" and s.target is not None) or "at" in s.extra["ask"])
           for s in samples):
        raise ValueError("the online protocol asks grounding queries with a target, or at a fixed time (OVO-Bench)")
    if any(s.task == "ovo" and "ask" not in s.extra for s in samples):
        raise ValueError("OVO-Bench's questions are asked while the video streams")
    if any("ask" in s.extra for s in samples) and quota != "step":
        raise ValueError("the online protocol needs per-step quotas that do not look ahead (quota='step')")
    video_kwargs = video_kwargs or {}
    log = log or (lambda message: print(message, flush=True))
    if done is None:
        done = load_done_run(out_path)
    variants = sorted(variants, key=lambda v: v.name != "full")
    saliency = {"saliency": True} if any(getattr(v.selector, "needs_saliency", False) for v in variants) else {}
    all_groups = _grouped(samples)
    groups = [g for g in all_groups if any((s.uid, v.name) not in done for s in g for v in variants)]
    log(f"[sweep] {len(samples)} samples / {len(all_groups)} videos, {len(variants)} variants, "
        f"{len(done)} records already present, {len(groups)} videos to process -> {out_path}")
    with ThreadPoolExecutor(max_workers=max(prefetch, 1)) as pool:
        futures = {}

        def fetch(index):
            if index < len(groups) and index not in futures:
                group = groups[index]
                until = ({"until": max(float(s.extra["ask"]["at"]) for s in group)}
                         if all("at" in s.extra.get("ask", {}) for s in group) else {})
                futures[index] = pool.submit(load_video, group[0].video_path, **video_kwargs, **until)

        start = time.perf_counter()
        written = 0
        with open(out_path, "a", encoding="utf-8") as stream:
            for index, group in enumerate(groups):
                for ahead in range(index, index + prefetch + 1):
                    fetch(ahead)
                tick = time.perf_counter()
                video = futures.pop(index).result()
                load_s = time.perf_counter() - tick
                tick = time.perf_counter()
                tokens = engine.encode_video(video, **saliency)
                engine._sync()
                vit_s = time.perf_counter() - tick
                asked_prompts = {}
                asks = {}
                if any("ask" in sample.extra for sample in group):
                    ends = video.step_ends()
                    if len(ends) != tokens.T:
                        raise RuntimeError("the video's steps and their arrival times differ")
                    for sample in group:
                        if "ask" in sample.extra:
                            when = ask_time(sample.extra["ask"], sample.target, video.duration)
                            asks[sample.uid] = (when, max(1, int((ends <= when + 1e-6).sum())))
                seen = {sample.uid: tokens.prefix(asks[sample.uid][1], asks[sample.uid][0]) if sample.uid in asks else tokens
                        for sample in group}
                if rekv:  # Online retrieval exposes only the blocks available when a question arrives.
                    def rekv_prompt(view, sample):
                        if sample.task == "qa":
                            return engine.rekv_prompt(view, sample.query, sample.extra["options"])
                        if sample.task == "ovo":
                            return engine.rekv_text_prompt(view, ovobench.prompt(sample.extra["ovo"], sample.query,
                                                                                 sample.extra.get("options")))
                        return engine.rekv_grounding_prompt(view, sample.query)
                    prompts = {sample.uid: rekv_prompt(tokens, sample) for sample in group}
                    asked_prompts = {sample.uid: rekv_prompt(seen[sample.uid], sample) for sample in group if sample.uid in asks}
                else:
                    prompts = {sample.uid: engine.build_prompt(seen[sample.uid], sample.query) for sample in group}
                # Answer every question on one memory before preparing the next method.
                for variant in variants:
                    selection = memory = None
                    selection_size = None
                    memory_steps = None
                    own = variant.infinipot or variant.hermes
                    for sample in group:
                        if (sample.uid, variant.name) in done:
                            continue
                        prompt = prompts[sample.uid]
                        view = tokens if rekv else seen[sample.uid]
                        counts = step_quotas(variant, view, prompt) if quota != "video" else None
                        ctx = SelectionContext(tokens=view, prompt=prompt, target=sample.target if variant.oracle else None,
                                               counts=counts)
                        budget = int(counts.sum()) if counts is not None else variant_budget(variant, view, prompt, count_text)
                        engine._sync()
                        tick = time.perf_counter()
                        if not own:
                            size = (view.T, budget)
                            if variant.selector.name != "coverfold" or size != selection_size:
                                selection = variant.selector.select(ctx, budget)
                                selection_size = size
                        engine._sync()
                        select_s = time.perf_counter() - tick
                        if selection is not None:
                            check_selection(selection, view.N)
                        if not rekv:
                            full_ids = done.get((sample.uid, "full"), {}).get("token_ids")
                            draft = full_ids or engine.answer_ids(answer_stem(sample.query), eos=False)
                        late = {} if selection is None or selection.late is None else {"late": selection.late}
                        timing = {}
                        if rekv:
                            if memory is None or getattr(variant.selector, "reads_question", False):
                                memory = None
                                tick = time.perf_counter()
                                memory = encode_retrieval(engine, tokens, prompt, variant, selection, budget)
                                engine._sync()
                                timing["encode_s"] = time.perf_counter() - tick
                            elif selection is not None and not torch.equal(memory["keep"].cpu(), selection.keep.cpu()):
                                raise ValueError(f"'{variant.name}': the selection depends on the question - ReKV encodes once per video")
                            if sample.uid in asks:
                                asked = asked_prompts[sample.uid]
                                out = engine.rekv_answer(engine.rekv_cut(memory, asked), asked, max_new_tokens=max_new_tokens,
                                                         **retrieve)
                            else:
                                out = engine.rekv_answer(memory, prompt, **late, **retrieve,
                                                         **({"max_new_tokens": max_new_tokens} if sample.task == "grounding" else {}))
                        elif own:
                            if memory is None:
                                build = engine.infinipot_memory if variant.infinipot else engine.hermes_memory
                                memory = build(view, prompt, budget)
                            out = engine.run(view, prompt, memory["keep"], max_new_tokens=max_new_tokens, draft=draft, memory=memory)
                        elif variant.kv_stream:
                            if memory is None or memory_steps != view.T or not torch.equal(memory["keep"].cpu(), selection.keep.cpu()):
                                memory = None
                                memory = build_stream_memory(engine, variant, ctx, selection)
                                memory_steps = view.T
                            out = engine.run(view, prompt, selection.keep, max_new_tokens=max_new_tokens, draft=draft, memory=memory,
                                             **late)
                        else:
                            out = engine.run(view, prompt, selection.keep, feats=selection.feats, deepstack=selection.deepstack,
                                             max_new_tokens=max_new_tokens, draft=draft, **late)
                        span, score, qa = score_answer(sample, out.text)
                        record = {
                            "uid": sample.uid, "dataset": sample.dataset, "video_id": sample.video_id,
                            "query": sample.query, "target": sample.target, "variant": variant.name,
                            "ratio": variant.ratio, "budget": budget, "kept": out.kept_tokens,
                            "total_tokens": tokens.N, "T": tokens.T, "P": tokens.P, "duration": tokens.duration,
                            "prefix_len": out.prefix_len, "full_len": int(prompt.input_ids.shape[0]),
                            "pred": out.text, "span": span, "iou": score, **qa,
                            "logprob": out.logprob, "new_tokens": len(out.token_ids),
                            "load_s": load_s, "vit_s": vit_s, "select_s": select_s, **out.timing, **timing, "decoder": video.backend,
                            "protocol": protocol, "count_text": bool(count_text),
                            "info": selection.info if selection is not None else memory["info"],
                        }
                        if quota != "video":
                            record["quota"] = quota
                        if retrieve:
                            record["rekv_topk"] = retrieve["topk"]
                        if sample.uid in asks:
                            when, steps = asks[sample.uid]
                            record["ask"] = {"tag": sample.extra["ask"]["tag"], "time": round(when, 3), "steps": steps,
                                             "gap": None if sample.target is None else round(when - sample.target[1], 3)}
                        if variant.name == "full":
                            record["token_ids"] = out.token_ids
                        stream.write(json.dumps(record) + "\n")
                        stream.flush()
                        done[(sample.uid, variant.name)] = record
                        written += 1
                    del memory, selection
                ctx = prompt = view = asked = None
                del tokens, video, seen, prompts, asked_prompts
                if (index + 1) % log_every == 0 or index + 1 == len(groups):
                    elapsed = time.perf_counter() - start
                    eta = elapsed / (index + 1) * (len(groups) - index - 1)
                    log(f"[sweep] video {index + 1}/{len(groups)}  records +{written}  "
                        f"elapsed {elapsed / 60:.1f} min  eta {eta / 60:.1f} min")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
