#!/usr/bin/env python
"""Summarize OVO-Bench records by task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.tec.config.env import load_env  # noqa: E402
from src.tec.eval import ovobench  # noqa: E402
from src.tec.eval.stats import by_variant, load_records, mean_ci, relative_ci, run_files, standalone_variant  # noqa: E402

TASKS = ovobench.BACKWARD + ovobench.REALTIME + ovobench.FORWARD


METHODS = {"coverfold": "CoverFold", "v1x": "CoverFold", "novacov": "NovaCov", "stcpruner": "STC-Pruner", "tome": "ToMe", "dtd": "DTD",
           "visionzip": "VisionZip"}


def label(variant: str) -> str:
    if variant == "full":
        return "every token"
    standalone = standalone_variant(variant)
    method, ratio = (standalone or variant).rsplit("@", 1)
    name = METHODS.get(method.split(":")[0], method)
    return f"{name}{' + TEC' if standalone else ''} @{ratio}"



def scores(records: dict[str, dict], field: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for record in records.values():
        out.setdefault(record["ovo"]["ovo"], []).append(float(record[field]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--experiment", default="final")
    parser.add_argument("--env", default=None)
    args = parser.parse_args()
    run = load_env(args.env).artifact_root / "runs" / args.experiment / args.run
    table = by_variant(load_records(run_files(run)))
    variants = sorted(table, key=lambda v: (v != "full", bool(standalone_variant(v)), v))
    header = f"{'':22s}" + "".join(f"{t:>7s}" for t in TASKS) + "".join(f"{c[:4] + ' avg':>10s}" for c in ovobench.CATEGORIES)
    print(header + f"{'overall':>9s}{'askings':>9s}")
    for variant in variants:
        ours, official = ovobench.summary(scores(table[variant], "iou")), ovobench.summary(scores(table[variant], "official"))
        cells = [f"{ours.get(t, float('nan')):7.2f}" for t in TASKS]
        cells += [f"{ours.get(c + ' avg', float('nan')):10.2f}" for c in ovobench.CATEGORIES]
        print(f"{label(variant):22s}" + "".join(cells) + f"{ours['overall']:9.2f}{len(table[variant]):9d}"
              + ("" if abs(ours["overall"] - official["overall"]) < 1e-9 else f"  (official {official['overall']:.2f})"))
    if "full" not in table:
        return
    print("\nagainst every token (overall average; the askings both rows hold, video-clustered 95% intervals)")
    for variant in variants[1:]:
        shared = sorted(set(table[variant]) & set(table["full"]))
        tasks = [table["full"][u]["ovo"]["ovo"] for u in shared]
        weight = len(shared) * np.array(ovobench.weights(tasks))  # the overall average as a plain mean of weighted scores
        mine = 100 * weight * np.array([table[variant][u]["iou"] for u in shared])
        ref = 100 * weight * np.array([table["full"][u]["iou"] for u in shared])
        videos = np.array([table["full"][u]["video_id"] for u in shared])
        d, lo, hi = mean_ci(mine - ref, videos)
        rd, rlo, rhi = relative_ci(mine, ref, videos)
        print(f"  {label(variant):22s} {mine.mean():6.2f} vs {ref.mean():6.2f} on {len(shared)}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] "
              f"points, {rd:+.2f}% [{rlo:+.2f}, {rhi:+.2f}]")


if __name__ == "__main__":
    main()
