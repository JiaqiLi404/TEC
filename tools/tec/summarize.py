#!/usr/bin/env python
"""Aggregate per-question records with video-clustered confidence intervals."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tec.config.env import load_env  # noqa: E402
from src.tec.eval.stats import (format_table, held_out, load_records, run_files,  # noqa: E402
                                    summarize, write_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="'<experiment>/<name>' under the artifact root, or a directory path")
    parser.add_argument("--env", default=None)
    parser.add_argument("--reference", default=None, help="variant used for paired differences")
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--save", default=None, help="write the aggregate JSON here")
    parser.add_argument("--only", nargs="*", default=None, help="keep the variants whose name contains one of these strings")
    parser.add_argument("--holdout", default=None, metavar="<subset>:<count>",
                        help="only the videos without any of the first <count> questions of <subset> (those that chose "
                             "settings), e.g. charades_sta/test:600")
    args = parser.parse_args()
    env = load_env(args.env)
    files = []
    for run in args.runs:
        path = Path(run) if Path(run).is_dir() else env.artifact_root / "runs" / run
        files.extend(run_files(path))
    if not files:
        parser.error("no records found in the requested runs")
    wanted = None
    if args.only:
        def wanted(name):
            return name == args.reference or any(part in name for part in args.only)
    records = load_records(files, variants=wanted)
    if args.holdout:
        records = list(filter(held_out(env, args.holdout), records))
    rows = summarize(records, reference=args.reference, n_boot=args.boot)
    print(format_table(rows))
    if args.save:
        write_summary(rows, Path(args.save))


if __name__ == "__main__":
    main()
