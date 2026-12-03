"""The multiple-choice datasets as samples (LongVideoBench, Video-MME): the fields of a question and the subsets."""

import json
from pathlib import Path

import pytest

from src.tec.config.env import Env
from src.tec.data.samples import load_subset


def test_longvideobench_val_questions_carry_their_options_and_answer(tmp_path):
    root = tmp_path / "LongVideoBench"
    root.mkdir()
    items = [{"video_id": f"v{i % 10}", "video_path": f"v{i % 10}.mp4", "question": f" q{i} ", "candidates": ["a", "b", "c", "d"],
              "correct_choice": i % 4, "question_category": "SSS" if i % 2 else "S2O",
              "level": "L2-Relation" if i % 2 else "L1-Perception", "duration_group": 600, "topic_category": "t",
              "duration": 100.0 + i} for i in range(30)]
    (root / "lvb_val.json").write_text(json.dumps(items), encoding="utf-8")
    env = Env(name="t", data_root=tmp_path, model_root=tmp_path, artifact_root=tmp_path)
    val = load_subset(env, "longvideobench/val")
    assert len(val) == 30 and val[3].task == "qa" and val[3].query == "q3" and val[3].extra["answer"] == 3
    assert val[3].extra["options"] == ["a", "b", "c", "d"] and val[3].target is None and val[3].duration == 103.0
    assert val[3].extra["level"] == "L2-Relation" and val[3].video_path.endswith(str(Path("videos") / "v3.mp4"))
    assert [s.uid for s in load_subset(env, "longvideobench/val_first5")] == [f"longvideobench:val:{i}" for i in range(5)]
    with pytest.raises(KeyError):
        load_subset(env, "longvideobench/test")


def test_videomme_questions_carry_their_options_without_letters(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    root = tmp_path / "VideoMME"
    root.mkdir()
    rows = [{"video_id": f"{i // 3:03d}", "duration": ["short", "medium", "long"][i // 6 % 3], "domain": "Knowledge",
             "sub_category": "s", "url": "u", "videoID": f"vid{i // 3}", "question_id": f"{i // 3:03d}-{i % 3 + 1}",
             "task_type": "Counting Problem", "question": f" Q{i}? ", "options": ["A. One.", "B. Two.", "C. Three.", "D. Four."],
             "answer": "ABCD"[i % 4]} for i in range(18)]
    pq.write_table(pa.Table.from_pylist(rows), root / "test-00000-of-00001.parquet")
    env = Env(name="t", data_root=tmp_path, model_root=tmp_path, artifact_root=tmp_path)
    test = load_subset(env, "videomme/test")
    assert len(test) == 18 and test[5].task == "qa" and test[5].query == "Q5?" and test[5].extra["answer"] == 1
    assert test[5].extra["options"] == ["One.", "Two.", "Three.", "Four."] and test[5].extra["duration_group"] == "short"
    assert test[7].extra["duration_group"] == "medium" and test[5].video_path.endswith(str(Path("data") / "vid1.mp4"))
    assert len(load_subset(env, "videomme/test_first4")) == 4
    chosen = load_subset(env, "videomme/test_v2")
    assert len(chosen) == 6 and len({s.video_id for s in chosen}) == 2
