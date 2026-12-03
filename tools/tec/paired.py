#!/usr/bin/env python
"""Compare methods on matched questions with video-clustered confidence intervals."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tec.config.env import load_env
from src.tec.eval.stats import by_variant, held_out, load_records, mean_ci, relative_ci, run_files


def paired_scores(method, reference):
    """Compare the same questions and resample the numerator and denominator together."""
    uids = sorted(method.keys() & reference.keys())
    if not uids:
        raise ValueError("the two methods have no matched questions")
    values = np.array([100 * (method[u]["iou"] or 0) for u in uids])
    base = np.array([100 * (reference[u]["iou"] or 0) for u in uids])
    videos = [method[u]["video_id"] for u in uids]
    return (len(uids), values.mean(), base.mean(), mean_ci(values - base, videos), relative_ci(values, base, videos))


def interval(estimate):
    mean, lo, hi = estimate
    return f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", help="comma-separated run names within the experiment")
    parser.add_argument("base", help="reference variant, with {r} for the budget")
    parser.add_argument("ratios", help="comma-separated budgets, reported separately")
    parser.add_argument("rows", nargs="+", help="label=variant, with {r} for the budget")
    parser.add_argument("--experiment", default="final")
    parser.add_argument("--env")
    parser.add_argument("--holdout", metavar="subset:count", help="exclude all videos in a tuning prefix")
    args = parser.parse_args()
    env = load_env(args.env)
    paths = [p for run in args.runs.split(",") for p in run_files(env.artifact_root / "runs" / args.experiment / run)]
    ratios = args.ratios.split(",")
    rows = [row.split("=", 1) for row in args.rows]
    names = {pattern.format(r=r) for pattern in [args.base, *(spec for _, spec in rows)] for r in ratios}
    records = load_records(paths, variants=names)
    if args.holdout:
        records = list(filter(held_out(env, args.holdout), records))
    table = by_variant(records)
    for ratio in ratios:
        reference = args.base.format(r=ratio)
        for label, pattern in rows:
            name = pattern.format(r=ratio)
            if reference not in table or name not in table:
                parser.error(f"missing records for {name!r} or {reference!r}")
            n, score, baseline, delta, relative = paired_scores(table[name], table[reference])
            print(f"{label} @{ratio}  n={n}  score {score:.2f}  reference {baseline:.2f}  "
                  f"difference {interval(delta)} points  relative {interval(relative)}%")


if __name__ == "__main__":
    main()
