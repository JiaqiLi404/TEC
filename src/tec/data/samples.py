"""Read annotations and keep questions about the same video in the same subset."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable

from ..config.env import Env


@dataclass(frozen=True)
class Sample:
    uid: str  # "{dataset}:{split}:{annotation index}", stable across runs
    dataset: str
    split: str
    video_id: str
    video_path: str
    query: str
    target: tuple[float, float] | None = None
    duration: float | None = None
    task: str = "grounding"  # Task-specific options and labels live in extra.
    extra: dict = field(default_factory=dict, compare=False, hash=False)


def _normalize_query(text: str) -> str:
    """Same normalization as the v1 suite (lower-case, no trailing period)."""
    text = text.strip().lower()
    return text[:-1] if text.endswith(".") else text


def _hash(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def load_charades_sta(env: Env, split: str) -> list[Sample]:
    root = env.data_root / "Charades"
    path = root / "sta_annotation" / f"charades_sta_{split}.txt"
    samples = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        head, sentence = line.strip().split("##", 1)
        video_id, start, end = head.split(" ")
        samples.append(Sample(
            uid=f"charades_sta:{split}:{index}", dataset="charades_sta", split=split, video_id=video_id,
            video_path=str(root / "rgb_videos_30fps_480" / f"{video_id}.mp4"),
            query=_normalize_query(sentence), target=(float(start), float(end))))
    return samples


def load_activitynet(env: Env, split: str) -> list[Sample]:
    root = env.data_root / "ActivityNet"
    with open(root / "captions" / f"{split}.json", encoding="utf-8") as stream:
        data = json.load(stream)
    samples, index = [], 0
    for video_id, item in data.items():
        for sentence, (start, end) in zip(item["sentences"], item["timestamps"]):
            samples.append(Sample(
                uid=f"activitynet:{split}:{index}", dataset="activitynet", split=split, video_id=video_id,
                video_path=str(root / "rgb_videos_15fps_short256" / f"{video_id}.mp4"),
                query=_normalize_query(sentence), target=(float(start), float(end)),
                duration=float(item["duration"])))
            index += 1
    return samples


def load_longvideobench(env: Env, split: str) -> list[Sample]:
    """Read validation questions, answer choices and relative video paths."""
    if split != "val":
        raise KeyError("LongVideoBench: only val has the answers")
    root = env.data_root / "LongVideoBench"
    with open(root / "lvb_val.json", encoding="utf-8") as stream:
        data = json.load(stream)
    return [Sample(uid=f"longvideobench:val:{index}", dataset="longvideobench", split="val", video_id=item["video_id"],
                   video_path=str(root / "videos" / item["video_path"]), query=item["question"].strip(),
                   duration=float(item["duration"]), task="qa",
                   extra={"options": list(item["candidates"]), "answer": item.get("correct_choice"),
                          "category": item.get("question_category"), "level": item.get("level"),
                          "duration_group": item.get("duration_group"), "topic": item.get("topic_category")})
            for index, item in enumerate(data)]


def load_videomme(env: Env, split: str) -> list[Sample]:
    """Read video-only multiple-choice questions and their answer letters."""
    import pyarrow.parquet as pq

    if split != "test":
        raise KeyError("Video-MME has only the test split")
    root = env.data_root / "VideoMME"
    rows = pq.read_table(root / "test-00000-of-00001.parquet").to_pylist()
    return [Sample(uid=f"videomme:test:{index}", dataset="videomme", split="test", video_id=row["videoID"],
                   video_path=str(root / "data" / f"{row['videoID']}.mp4"), query=row["question"].strip(), task="qa",
                   extra={"options": [re.sub(r"^[A-D]\.\s*", "", option) for option in row["options"]],
                          "answer": "ABCD".index(row["answer"]), "category": row["task_type"],
                          "duration_group": row["duration"], "topic": row["domain"]})
            for index, row in enumerate(rows)]


ASK_GAPS = (("g0", 0.0, 60.0), ("g1", 60.0, 300.0), ("g2", 300.0, 900.0), ("g3", 900.0, 1800.0), ("g4", 1800.0, None))


def _unit(text: str) -> float:
    """A fixed pseudo-random number in [0, 1) for ``text``."""
    return (_hash(text) % 1_000_000_007) / 1_000_000_007


def asked(sample: Sample, tag: str, low: float = 0.0, high: float | None = None) -> Sample:
    """Create a question at a specified point in the stream."""
    ask = {"tag": tag} if tag == "end" else {"tag": tag, "low": float(low), "high": high,
                                             "u": _unit(f"ask:{sample.uid}:{tag}")}
    return replace(sample, uid=f"{sample.uid}@{tag}", extra={**sample.extra, "ask": ask})


def ask_time(ask: dict, target: tuple[float, float] | None, duration: float) -> float:
    """Return the latest video time visible to this question."""
    if "at" in ask:
        return min(float(ask["at"]), float(duration))
    if ask["tag"] == "end":
        return float(duration)
    room = float(duration) - float(target[1])
    high = room if ask["high"] is None else min(float(ask["high"]), room)
    if high <= ask["low"]:
        return float(duration)
    return float(target[1]) + ask["low"] + ask["u"] * (high - ask["low"])


def online(samples: list[Sample]) -> list[Sample]:
    """Create prefix queries while retaining each original target."""
    by_video: dict[str, list[Sample]] = {}
    for sample in samples:
        by_video.setdefault(sample.video_path, []).append(sample)
    return [asked(s, tag) for group in by_video.values() for tag in ("end", "rand") for s in group]


def load_extremewhen(env: Env, split: str) -> list[Sample]:
    """Read long-video temporal grounding questions and targets."""
    import pyarrow.parquet as pq

    corpus = {"videomme": "VideoMME"}
    if split not in corpus:
        raise KeyError("ExtremeWhenBench: only its Video-MME part ('videomme') is held locally")
    rows = pq.read_table(env.data_root / "ExtremeWhenBench" / "data" / "test-00000-of-00001.parquet").to_pylist()
    samples = []
    for row in rows:
        if row["source_corpus"] != corpus[split]:
            continue
        interval = row["correct_interval"]  # a list in the released parquet
        start, end = (float(x) for x in (json.loads(interval) if isinstance(interval, str) else interval))
        duration = float(row["video_duration_s"])
        base = Sample(uid=f"extremewhen:{split}:{row['qid']}", dataset="extremewhen", split=split, video_id=row["video_id"],
                      video_path=str(env.data_root / "VideoMME" / "data" / f"{row['video_id']}.mp4"),
                      query=row["question"].strip(), target=(start, end), duration=duration,
                      extra={"category": row["category"]})
        samples += [asked(base, tag, low, high) for tag, low, high in ASK_GAPS if duration - end > low]
        samples.append(asked(base, "end"))
    order = {video: index for index, video in enumerate(dict.fromkeys(s.video_path for s in samples))}
    return sorted(samples, key=lambda s: order[s.video_path])


def load_ovobench(env: Env, split: str) -> list[Sample]:
    """Create a question for each scored OVO-Bench observation."""
    import math

    from ..eval.ovobench import CATEGORY

    if split != "test":
        raise KeyError("OVO-Bench has one split, 'test'")
    root = env.data_root / "OVO-Bench"
    with open(root / "ovo_bench_new.json", encoding="utf-8") as stream:
        items = json.load(stream)
    samples = []
    for item in items:
        task = item["task"]
        base = Sample(uid=f"ovobench:test:{item['id']}", dataset="ovobench", split="test", video_id=item["video"],
                      video_path=str(root / "src_videos" / item["video"]), query="", task="ovo",
                      extra={"ovo": task, "category": CATEGORY[task], "item": item["id"]})
        if CATEGORY[task] != "forward":
            samples.append(replace(base, query=item["question"], extra={
                **base.extra, "options": list(item["options"]), "answer": int(item["gt"]),
                "ask": {"tag": "ovo", "at": float(math.ceil(item["realtime"]))}}))
            continue
        for point, test in enumerate(item["test_info"]):
            query = {"REC": lambda: "How many times did they " + item["activity"] + "?", "SSR": lambda: test["step"],
                     "CRR": lambda: item["question"]}[task]()
            samples.append(replace(base, uid=f"{base.uid}#{point}", query=query, extra={
                **base.extra, "point": point, "answer": int(test["count"] if task == "REC" else test["type"]),
                "ask": {"tag": "ovo", "at": float(math.ceil(test["realtime"]))}}))
    order = {video: index for index, video in enumerate(dict.fromkeys(s.video_path for s in samples))}
    return sorted(samples, key=lambda s: order[s.video_path])


LOADERS: dict[str, Callable[[Env, str], list[Sample]]] = {
    "charades_sta": load_charades_sta,
    "activitynet": load_activitynet,
    "longvideobench": load_longvideobench,
    "videomme": load_videomme,
    "extremewhen": load_extremewhen,
    "ovobench": load_ovobench,
}
TEST_SPLITS = {"charades_sta": "test", "activitynet": "val_2", "videomme": "test", "ovobench": "test"}


def video_rank(samples: Iterable[Sample], seed: str) -> list[str]:
    """Videos in a fixed pseudo-random order that only depends on (seed, video id)."""
    videos = sorted({s.video_id for s in samples})
    return sorted(videos, key=lambda v: _hash(f"{seed}:{v}"))


def by_videos(samples: list[Sample], videos: Iterable[str], per_video: int | None = None, seed: str = "q") -> list[Sample]:
    """Keep samples of the given videos; optionally cap queries per video deterministically."""
    wanted = set(videos)
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        if sample.video_id in wanted:
            grouped.setdefault(sample.video_id, []).append(sample)
    out = []
    for video_id in sorted(grouped):
        rows = grouped[video_id]
        if per_video is not None and len(rows) > per_video:
            rows = sorted(rows, key=lambda s: _hash(f"{seed}:{s.uid}"))[:per_video]
            rows = sorted(rows, key=lambda s: int(s.uid.rsplit(":", 1)[1]))
        out.extend(rows)
    return out


def shard(samples: list[Sample], index: int, count: int) -> list[Sample]:
    """Video-level shard for multi-GPU / Slurm-array execution."""
    if not 0 <= index < count:
        raise ValueError(f"shard index {index} outside [0, {count})")
    return [s for s in samples if _hash(f"shard:{s.video_id}") % count == index]


def valid_grounding(samples: list[Sample]) -> list[Sample]:
    """Keep grounding annotations whose target has positive duration."""
    return [s for s in samples if s.target is None or s.target[1] > s.target[0]]


_DEV_VIDEOS = {"charades_sta": 300, "activitynet": 300}
_CAL_VIDEOS = {"charades_sta": 300, "activitynet": 300}


def load_subset(env: Env, spec: str) -> list[Sample]:
    """Resolve a benchmark split or video-level subset."""
    if spec.endswith("@online"):
        samples = load_subset(env, spec[: -len("@online")])
        if any(s.task != "grounding" or "ask" in s.extra for s in samples):
            raise KeyError(f"'{spec}': the online protocol asks grounding queries not yet asked")
        return online(samples)
    dataset, name = spec.split("/", 1)
    loader = LOADERS[dataset]
    if dataset == "extremewhen":
        split, _, count = name.partition("_v")
        samples = loader(env, split)
        return by_videos(samples, video_rank(samples, seed=f"{dataset}-{split}-sample")[: int(count)]) if count else samples
    if dataset == "longvideobench":
        if name == "val":
            return loader(env, "val")
        if name.startswith("val_first"):
            return loader(env, "val")[: int(name[len("val_first"):])]
        raise KeyError(f"Unknown subset '{spec}'")
    if name == "test":
        return loader(env, TEST_SPLITS[dataset])
    if name.startswith("test_first"):
        return loader(env, TEST_SPLITS[dataset])[: int(name[len("test_first"):])]
    if name.startswith("test_v"):
        test = loader(env, TEST_SPLITS[dataset])
        return by_videos(test, video_rank(test, seed=f"{dataset}-test-sample")[: int(name[len("test_v"):])])
    train = [s for s in valid_grounding(loader(env, "train")) if Path(s.video_path).exists()]
    if name == "train":
        return train
    order = video_rank(train, seed=f"{dataset}-v2-split")
    n_dev, n_cal = _DEV_VIDEOS[dataset], _CAL_VIDEOS[dataset]
    pools = {"dev": order[:n_dev], "cal": order[n_dev:n_dev + n_cal], "fit": order[n_dev + n_cal:]}
    if name not in pools:
        raise KeyError(f"Unknown subset '{spec}'")
    return by_videos(train, pools[name], per_video=2)
