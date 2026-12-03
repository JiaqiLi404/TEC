"""Estimate scores and paired differences by resampling whole videos."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


_VARIANT = re.compile(r'"variant": "((?:[^"\\]|\\.)*)"')


def models_of(paths) -> set[str]:
    """The models named in the manifests of the run folders that hold ``paths``."""
    models = set()
    for folder in {Path(p).parent for p in paths}:
        for manifest in folder.glob("manifest*.json"):
            try:
                models.add(json.loads(manifest.read_text(encoding="utf-8"))["args"].get("model"))
            except (OSError, ValueError, KeyError, AttributeError):
                continue
    return models - {None}


def load_records(paths, variants=None) -> list[dict]:
    """Read the latest record per question and variant, optionally filtering before parsing."""
    paths = list(paths)
    models = models_of(paths)
    if len(models) > 1:
        raise ValueError(f"the runs hold records of different models {sorted(models)}: read them separately")
    wanted = None if variants is None else (variants if callable(variants) else set(variants).__contains__)
    records = {}
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                if wanted is not None:
                    name = _VARIANT.search(line)
                    if name is not None and not wanted(name.group(1)):
                        continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    break
                if wanted is None or wanted(record["variant"]):
                    records[(record["uid"], record["variant"])] = record
    return _fill_lengths(list(records.values()))


def _fill_lengths(records: list[dict]) -> list[dict]:
    """Recover sequence lengths for older records from the matching full-token rows."""
    text_tokens = {r["uid"]: r["full_len"] - r["total_tokens"] for r in records if "full_len" in r}
    for record in records:
        if "prefix_len" not in record and record["uid"] in text_tokens:
            record["full_len"] = text_tokens[record["uid"]] + record["total_tokens"]
            record["prefix_len"] = text_tokens[record["uid"]] + record["kept"]
    return records


def held_out(env, spec: str):
    """Exclude every video used in a specified tuning subset."""
    from ..data.samples import load_subset

    subset, _, count = spec.rpartition(":")
    if not subset or not count.isdigit():
        raise ValueError("held_out: <subset>:<count>, e.g. charades_sta/test:600")
    tuned = {sample.video_id for sample in load_subset(env, subset)[: int(count)]}
    return lambda record: record["video_id"] not in tuned


def run_files(run_dir: Path) -> list[Path]:
    return sorted(Path(run_dir).glob("records*.jsonl"))


def standalone_variant(variant: str) -> str | None:
    """Return the matching selector-only row for a TEC result."""
    if variant.startswith("kv:"):
        return variant.partition("+")[2]
    method, separator, budget = variant.partition("@")
    if method.endswith("+tec"):
        return method.removesuffix("+tec") + separator + budget
    return None


def by_variant(records: list[dict]) -> dict[str, dict[str, dict]]:
    table: dict[str, dict[str, dict]] = defaultdict(dict)
    for record in records:
        table[record["variant"]][record["uid"]] = record
    return table


def _cluster_bootstrap(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap distribution of the mean when whole clusters (videos) are resampled."""
    ids, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    return sums[draw].sum(1) / counts[draw].sum(1)


def mean_ci(values, clusters, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    boot = _cluster_bootstrap(values, np.asarray(clusters), n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def relative_ci(values, reference, clusters, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap the relative change in paired means by resampling videos together."""
    values, reference = np.asarray(values, dtype=float), np.asarray(reference, dtype=float)
    if reference.sum() <= 0:
        return float("nan"), float("nan"), float("nan")
    ids, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    num = np.bincount(inverse, weights=values, minlength=len(ids))
    den = np.bincount(inverse, weights=reference, minlength=len(ids))
    draw = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    lo, hi = np.percentile(100 * (num[draw].sum(1) / den[draw].sum(1) - 1), [2.5, 97.5])
    return float(100 * (values.sum() / reference.sum() - 1)), float(lo), float(hi)


def summarize(records: list[dict], reference: str | None = None, n_boot: int = 5000) -> list[dict]:
    """Per-variant metrics; with ``reference`` also the paired mIoU difference and its 95% interval."""
    table = by_variant(records)
    rows = []
    ref = table.get(reference) if reference else None
    for name, items in sorted(table.items()):
        uids = sorted(items)
        iou = np.array([items[u]["iou"] or 0.0 for u in uids])
        videos = np.array([items[u]["video_id"] for u in uids])
        mean, lo, hi = mean_ci(100 * iou, videos, n_boot)
        row = {
            "variant": name, "n": len(uids), "videos": len(set(videos)),
            "mIoU": mean, "ci": [lo, hi],
            "R@0.3": 100 * float((iou >= 0.3).mean()), "R@0.5": 100 * float((iou >= 0.5).mean()),
            "R@0.7": 100 * float((iou >= 0.7).mean()),
            "kept": float(np.mean([items[u]["kept"] for u in uids])),
            "keep_ratio": float(np.mean([items[u]["kept"] / items[u]["total_tokens"] for u in uids])),
            "seq_ratio": float(np.mean([items[u]["prefix_len"] / items[u]["full_len"] for u in uids]))
            if all("prefix_len" in items[u] for u in uids) else float("nan"),
            "unparsed": float(np.mean([items[u]["span"] is None and items[u].get("choice") is None for u in uids])),
            "select_ms": 1000 * float(np.mean([items[u]["select_s"] for u in uids])),
            "prefill_ms": 1000 * float(np.mean([items[u]["prefill_s"] for u in uids])),
            "decode_ms": 1000 * float(np.mean([items[u]["decode_s"] for u in uids])),
        }
        if all("choice" in items[u] or "ovo" in items[u] for u in uids):
            row["accuracy"] = mean
            for threshold in ("R@0.3", "R@0.5", "R@0.7"):
                del row[threshold]
        if ref is not None and name != reference:
            common = [u for u in uids if u in ref]
            if common:
                diff = 100 * np.array([(items[u]["iou"] or 0.0) - (ref[u]["iou"] or 0.0) for u in common])
                d, dlo, dhi = mean_ci(diff, np.array([items[u]["video_id"] for u in common]), n_boot)
                row.update({"delta": d, "delta_ci": [dlo, dhi], "paired_n": len(common)})
        rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    width = max([38] + [len(r["variant"]) for r in rows])
    qa = bool(rows) and all("accuracy" in row for row in rows)
    metric = "Acc." if qa else "mIoU"
    recalls = "" if qa else "   R@.3   R@.5   R@.7"
    header = (f"{'variant':{width}s} {'n':>5s} {'keep%':>6s} {'seq%':>6s} {metric:>6s} {'95% CI':>15s}{recalls} "
              f"{'Δ vs ref':>8s} {'95% CI':>15s} {'sel':>6s} {'pre':>6s} {'dec':>6s}")
    lines = [header, "-" * len(header)]
    for r in rows:
        delta = f"{r['delta']:+8.2f} [{r['delta_ci'][0]:+6.2f},{r['delta_ci'][1]:+6.2f}]" if "delta" in r else " " * 24
        recalls = "" if qa else "".join(f" {r.get(key, float('nan')):6.2f}" for key in ('R@0.3', 'R@0.5', 'R@0.7'))
        lines.append(
            f"{r['variant']:{width}s} {r['n']:5d} {100 * r['keep_ratio']:6.2f} {100 * r.get('seq_ratio', float('nan')):6.2f} {r['mIoU']:6.2f} "
            f"[{r['ci'][0]:6.2f},{r['ci'][1]:6.2f}] {recalls} "
            f"{delta} {r['select_ms']:6.0f} {r['prefill_ms']:6.0f} {r['decode_ms']:6.0f}")
    return "\n".join(lines)


def write_summary(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2)
