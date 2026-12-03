#!/usr/bin/env python
"""Summarize grounding scores at the times questions arrive."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.tec.config.env import load_env  # noqa: E402
from src.tec.eval.stats import by_variant, load_records, mean_ci, relative_ci, run_files, standalone_variant  # noqa: E402

GAPS = ("g0", "g1", "g2", "g3", "g4")
NAMES = {"gap": {"g0": "0-1 min", "g1": "1-5 min", "g2": "5-15 min", "g3": "15-30 min", "g4": "30+ min"},
         "tag": {"rand": "random time", "end": "video end"}}


METHODS = {"dtd": "DTD", "visionzip": "VisionZip", "tome": "ToMe", "novacov": "NovaCov", "coverfold": "CoverFold", "v1x": "CoverFold"}


def label(variant: str) -> str:
    if variant == "full":
        return "every token"
    standalone = standalone_variant(variant)
    base = standalone or variant
    name = METHODS.get(base.split("@")[0].split(":")[0], base)
    return f"{name} + TEC" if standalone else name


def order(variant: str) -> tuple:
    """Show each selector beside the run that adds TEC."""
    base = (standalone_variant(variant) or variant).split("@")[0].split(":")[0]
    return (variant != "full", list(METHODS).index(base) if base in METHODS else len(METHODS), bool(standalone_variant(variant)))


def fmt(stat) -> str:
    mean, lo, hi = stat
    star = "*" if lo > 0 or hi < 0 else " "
    return f"{mean:+7.2f} [{lo:+.2f}, {hi:+.2f}]{star}"


def compare(table: dict, uids: list[str], title: str) -> None:
    """Compute paired changes on questions present for both methods."""
    videos = np.array([table["full"][u]["video_id"] for u in uids])
    iou = {v: np.array([100 * table[v][u]["iou"] for u in uids]) for v in table}
    print(f"-- {title}: {len(uids)} askings, {len(set(videos))} videos")
    for variant in sorted(table, key=order):
        mean, lo, hi = mean_ci(iou[variant], videos)
        line = f"   {label(variant):18s} {mean:6.2f} [{lo:6.2f}, {hi:6.2f}]"
        if variant != "full":
            line += f"   vs every token {fmt(relative_ci(iou[variant], iou['full'], videos))} %"
        standalone = standalone_variant(variant)
        if standalone in table:
            a, b = iou[variant], iou[standalone]
            line += f"   TEC - alone {fmt(mean_ci(a - b, videos))} IoU, {fmt(relative_ci(a, b, videos))} %"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--table1", default=None, help="Table 1's run of the same queries (their end askings compared)")
    parser.add_argument("--experiment", default="final")
    parser.add_argument("--env", default=None)
    args = parser.parse_args()
    runs = load_env(args.env).artifact_root / "runs" / args.experiment
    table = by_variant(load_records(run_files(runs / args.run)))
    if "full" not in table:
        raise SystemExit("the run holds no every-token row")
    common = sorted(set.intersection(*(set(rows) for rows in table.values())))
    tags = sorted({table["full"][u]["ask"]["tag"] for u in common}, key=lambda t: (t == "end", t))
    print(f"== {args.run}: {len(table)} rows, {len(common)} askings every row holds")
    compare(table, common, "all askings")
    for tag in tags:
        uids = [u for u in common if table["full"][u]["ask"]["tag"] == tag]
        gaps = [table["full"][u]["ask"]["gap"] for u in uids]
        compare(table, uids, f"{NAMES['gap'].get(tag) or NAMES['tag'].get(tag, tag)} (gap median {np.median(gaps):.0f} s)")
    if any(t in GAPS for t in tags):  # the same questions in every gap
        asked = {}
        for u in common:
            asked.setdefault(u.rsplit("@", 1)[0], set()).add(u.rsplit("@", 1)[1])
        every = sorted(q for q, got in asked.items() if set(GAPS) <= got)
        print(f"== the {len(every)} questions asked in every gap, gap by gap")
        for tag in GAPS + ("end",):
            compare(table, [f"{q}@{tag}" for q in every], NAMES["gap"].get(tag, "video end"))
    if args.table1:
        main_table = by_variant(load_records(run_files(runs / args.table1)))
        ends = [u for u in common if u.endswith("@end")]
        for variant in sorted(table, key=order):
            if variant not in main_table:
                print(f"   {label(variant)}: not in {args.table1}")
                continue
            pairs = [(u, u[: -len("@end")]) for u in ends if u[: -len("@end")] in main_table[variant]]
            here = np.array([100 * table[variant][u]["iou"] for u, _ in pairs])
            there = np.array([100 * main_table[variant][b]["iou"] for _, b in pairs])
            videos = np.array([table[variant][u]["video_id"] for u, _ in pairs])
            print(f"   end asking - Table 1, {label(variant):18s} ({len(pairs)} queries): {np.mean(there):6.2f} -> "
                  f"{np.mean(here):6.2f}, {fmt(mean_ci(here - there, videos))} IoU")


if __name__ == "__main__":
    main()
