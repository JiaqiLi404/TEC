#!/usr/bin/env python
"""Measure temporal grounding on questions referring to small objects."""

from __future__ import annotations

import argparse
import json
import pickle
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.tec.config.env import load_env  # noqa: E402
from src.tec.data.samples import load_charades_sta  # noqa: E402
from src.tec.eval.stats import by_variant, load_records, mean_ci, relative_ci, run_files  # noqa: E402

CLASS_WORDS = {  # Action Genome's object classes and the words of Charades-STA queries that name them
    "bag": r"bags?", "bed": r"beds?", "blanket": r"blankets?", "book": r"books?", "box": r"box(es)?", "broom": r"brooms?",
    "chair": r"chairs?", "closet/cabinet": r"closets?|cabinets?|cupboards?|wardrobes?",
    "clothes": r"clothes|clothing|shirts?|jackets?|sweaters?|coats?", "cup/glass/bottle": r"cups?|glass|bottles?|mugs?",
    "dish": r"dish(es)?|plates?|bowls?", "door": r"doors?", "doorknob": r"doorknobs?", "doorway": r"doorways?",
    "floor": r"floors?", "food": r"food|snacks?", "groceries": r"groceries|grocery", "laptop": r"laptops?|computers?",
    "light": r"lights?|lamps?", "medicine": r"medicines?|pills?", "mirror": r"mirrors?",
    "paper/notebook": r"papers?|notebooks?|homework", "phone/camera": r"phones?|cellphones?|cameras?",
    "picture": r"pictures?|photos?|photographs?", "pillow": r"pillows?", "refrigerator": r"refrigerators?|fridges?",
    "sandwich": r"sandwich(es)?", "shelf": r"shelf|shelves", "shoe": r"shoes?", "sofa/couch": r"sofas?|couch(es)?",
    "table": r"tables?", "television": r"televisions?|tv", "towel": r"towels?", "vacuum": r"vacuums?", "window": r"windows?",
}
PATTERNS = {name: re.compile(rf"\b({words})\b") for name, words in CLASS_WORDS.items()}


def named_classes(query: str) -> list[str]:
    text = query.lower()
    return [name for name, pattern in PATTERNS.items() if pattern.search(text)]


def class_sizes(boxes_path: Path, frame_size) -> dict[str, dict[str, float]]:
    """Estimate object size from Charades bounding boxes."""
    with open(boxes_path, "rb") as stream:
        frames = pickle.load(stream)
    shares = defaultdict(lambda: defaultdict(list))
    for key, objects in frames.items():
        video = key.split("/")[0][:-len(".mp4")]
        for obj in objects:
            if obj["visible"] and obj["bbox"] is not None:
                shares[video][obj["class"]].append(obj["bbox"][2] * obj["bbox"][3])
    out = {}
    for video, by_class in shares.items():
        size = frame_size(video)
        if size:
            area = size[0] * size[1]
            out[video] = {name: statistics.median(values) / area for name, values in by_class.items()}
    return out


def sizes(env, out: Path) -> None:
    import av

    samples = load_charades_sta(env, "test")
    wanted = {s.video_id for s in samples}

    def frame_size(video):
        if video not in wanted:
            return None
        path = env.data_root / "Charades" / "rgb_videos_30fps_480" / f"{video}.mp4"
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            return stream.width, stream.height

    per_video = class_sizes(env.data_root / "Charades" / "action_genome" / "object_bbox_and_relationship.pkl", frame_size)
    table = {}
    for s in samples:
        named = named_classes(s.query)
        boxed = {c: per_video.get(s.video_id, {})[c] for c in named if c in per_video.get(s.video_id, {})}
        smallest = min(boxed, key=boxed.get) if boxed else None
        table[s.uid] = {"video_id": s.video_id, "query": s.query, "named": named, "class": smallest,
                        "share": boxed[smallest] if smallest else None}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=0), encoding="utf-8")
    count = sum(r["share"] is not None and r["share"] < 0.01 for r in table.values())
    print(f"{len(table)} questions, {count} refer to an object below 1% of the image")


def score(env, sizes_path, run, ratios, rows, experiment):
    """Report the small-object mIoU and its paired change relative to full tokens."""
    annotations = json.loads(sizes_path.read_text(encoding="utf-8"))
    small = {uid for uid, record in annotations.items() if record["share"] is not None and record["share"] < 0.01}
    names = {pattern.format(r=r) for _, pattern in rows for r in ratios} | {"full"}
    paths = run_files(env.artifact_root / "runs" / experiment / run)
    records = by_variant([r for r in load_records(paths, variants=names) if r["uid"] in small])
    if "full" not in records:
        raise ValueError("small-object scores require the full-token reference in the same run")
    for ratio in ratios:
        for label, pattern in rows:
            name = pattern.format(r=ratio)
            if name not in records:
                raise ValueError(f"no small-object records for {name!r}")
            uids = sorted(records[name].keys() & records["full"].keys())
            values = np.array([100 * (records[name][u]["iou"] or 0) for u in uids])
            full = np.array([100 * (records["full"][u]["iou"] or 0) for u in uids])
            videos = [records[name][u]["video_id"] for u in uids]
            mean, lo, hi = mean_ci(values, videos)
            change, clo, chi = relative_ci(values, full, videos)
            print(f"{label} @{ratio}  n={len(uids)}  mIoU {mean:.2f} [{lo:.2f}, {hi:.2f}]  "
                  f"relative to full {change:+.2f}% [{clo:+.2f}, {chi:+.2f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env")
    sub = parser.add_subparsers(dest="command", required=True)
    p_sizes = sub.add_parser("sizes")
    p_sizes.add_argument("--out", type=Path, required=True)
    p_score = sub.add_parser("score")
    p_score.add_argument("sizes", type=Path)
    p_score.add_argument("run")
    p_score.add_argument("ratios")
    p_score.add_argument("rows", nargs="+")
    p_score.add_argument("--experiment", default="final")
    args = parser.parse_args()
    env = load_env(args.env)
    if args.command == "sizes":
        sizes(env, args.out)
    else:
        rows = [tuple(r.split("=", 1)) for r in args.rows]
        score(env, args.sizes, args.run, args.ratios.split(","), rows, args.experiment)


if __name__ == "__main__":
    main()
