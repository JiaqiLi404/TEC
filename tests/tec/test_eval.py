"""Answer parsing, IoU and video-clustered aggregation."""

import numpy as np
import pytest

from src.tec.eval.metrics import parse_span, temporal_iou
from src.tec.eval.stats import format_table, mean_ci, summarize


def test_parse_span_variants():
    assert parse_span("The given query 'x' happens in the 24.7 - 31.0 seconds.") == (24.7, 31.0)
    assert parse_span("from 3 seconds to 9.5 seconds") == (3.0, 9.5)
    assert parse_span("12s-18s, later 20 and 25") == (20.0, 25.0)
    assert parse_span("<answer>1.0 to 2.0</answer>") == (1.0, 2.0)
    assert parse_span("no timestamps here") is None
    assert parse_span("The interval is [5.0, 12.0] seconds.") == (5.0, 12.0)
    assert parse_span("first 1 - 2, then [3s, 4s]") == (3.0, 4.0) and parse_span("[3, 4], then 5 to 6") == (5.0, 6.0)
    assert parse_span("The interval is unknown.") is None
    assert parse_span("The interval is between [10.0] and [16.0] seconds.") == (10.0, 16.0)


def test_temporal_iou():
    assert temporal_iou((0, 10), (5, 15)) == 5 / 15
    assert temporal_iou((0, 10), (20, 30)) == 0.0
    assert temporal_iou(None, (0, 1)) == 0.0
    assert temporal_iou((2, 4), (2, 4)) == 1.0


def _record(uid, video, variant, iou):
    return {"uid": uid, "video_id": video, "variant": variant, "iou": iou, "kept": 10, "total_tokens": 100,
            "span": (0, 1), "select_s": 0.0, "prefill_s": 0.0, "decode_s": 0.0}


def test_cached_run_reports_only_the_requested_method_and_questions(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from types import SimpleNamespace

    from src.tec.config.env import Env
    from tools.tec import run_sweep

    env = Env("test", tmp_path, tmp_path, tmp_path)
    run_dir = env.run_dir("custom", "cached")
    records = [_record(uid, uid, method, iou)
               for uid, iou in (("first", 0.25), ("second", 1.0))
               for method in ("full", "coverfold@0.125", "novacov@0.125")]
    (run_dir / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    monkeypatch.setattr(run_sweep, "load_env", lambda _: env)
    monkeypatch.setattr(run_sweep, "load_subset", lambda *_: [SimpleNamespace(uid=q, video_id=q)
                                                               for q in ("first", "second")])
    monkeypatch.setattr(sys, "argv", ["tec", "--benchmark", "charades_sta", "--methods", "coverfold",
                                     "--ratios", "0.125", "--limit", "1", "--experiment", "custom", "--name", "cached"])
    run_sweep.main()
    output = capsys.readouterr().out
    _, table = output.split("All requested questions and methods have already been evaluated.")
    assert "full" not in table and "novacov" not in table
    row = next(line.split() for line in table.splitlines() if line.startswith("coverfold@"))
    assert row[1] == "1" and row[4] == "25.00"


def test_cluster_bootstrap_is_wider_than_iid_for_correlated_queries():
    rng = np.random.default_rng(0)
    video_effect = rng.normal(0, 1, 50)
    values = np.repeat(video_effect, 4) + rng.normal(0, 0.1, 200)
    clusters = np.repeat(np.arange(50), 4)
    _, lo, hi = mean_ci(values, clusters, n_boot=2000)
    _, lo_iid, hi_iid = mean_ci(values, np.arange(200), n_boot=2000)
    assert (hi - lo) > 1.5 * (hi_iid - lo_iid)


def test_relative_ci_is_the_change_of_the_means_with_one_draw_for_both():
    from src.tec.eval.stats import relative_ci

    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(30), 3)
    reference = rng.uniform(40, 60, 90)
    mean, lo, hi = relative_ci(0.8 * reference, reference, clusters, n_boot=500)
    assert max(abs(mean + 20), abs(lo + 20), abs(hi + 20)) < 1e-9  # numerator and denominator drawn together: exact
    values = reference + rng.normal(-5, 3, 90)
    mean, lo, hi = relative_ci(values, reference, clusters, n_boot=500)
    assert abs(mean - 100 * (values.mean() / reference.mean() - 1)) < 1e-9 and lo < mean < hi


def test_summarize_paired_difference():
    records = []
    for i in range(40):
        records.append(_record(f"u{i}", f"v{i // 2}", "full", 0.6))
        records.append(_record(f"u{i}", f"v{i // 2}", "a@0.5", 0.5))
    rows = {r["variant"]: r for r in summarize(records, reference="full", n_boot=200)}
    assert abs(rows["a@0.5"]["delta"] + 10.0) < 1e-6
    assert rows["a@0.5"]["paired_n"] == 40 and "delta" not in rows["full"]


def test_load_done_run_merges_other_record_files(tmp_path):
    import json

    from src.tec.eval.runner import load_done_run

    def write(name, rows, torn=False):
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (tmp_path / name).write_text(text + ('{"uid": "x"' if torn else ""), encoding="utf-8")

    write("records.jsonl", [{"uid": "a", "variant": "full"}, {"uid": "b", "variant": "full"}])
    write("records.shard001-of-002.jsonl", [{"uid": "c", "variant": "full"}], torn=True)
    done = load_done_run(tmp_path / "records.shard001-of-002.jsonl")
    assert set(done) == {("a", "full"), ("b", "full"), ("c", "full")}
    # only the own file is repaired (torn tail cut); the others are read, never modified
    assert (tmp_path / "records.shard001-of-002.jsonl").read_text(encoding="utf-8").endswith("\n")


def test_records_of_different_models_are_not_read_together(tmp_path):
    import json

    import pytest

    from src.tec.eval.stats import load_records

    paths = []
    for name, model in (("a", "Qwen3-VL-4B-Thinking"), ("b", "Qwen3-VL-8B-Thinking"), ("c", "Qwen3-VL-4B-Thinking")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({"args": {"model": model}}), encoding="utf-8")
        (folder / "records.jsonl").write_text(json.dumps(_record(f"{name}:0", "v", "full", 0.5)) + "\n", encoding="utf-8")
        paths.append(folder / "records.jsonl")
    assert len(load_records([paths[0], paths[2]])) == 2
    with pytest.raises(ValueError):
        load_records(paths[:2])


def test_format_table_handles_long_names_and_missing_sequence_ratio():
    name = "kv:window=2+coverfold@0.125"
    records = [_record("u0", "v0", "full", 0.5), _record("u0", "v0", name, 0.4)]
    text = format_table(summarize(records, reference="full", n_boot=50))
    assert name in text and "nan" in text


def test_held_out_drops_every_video_with_a_tuning_question(monkeypatch):
    from types import SimpleNamespace

    import src.tec.data.samples as samples
    from src.tec.eval.stats import held_out

    subset = [SimpleNamespace(video_id=v) for v in ["a", "b", "a", "c", "d", "c"]]  # annotation order
    monkeypatch.setattr(samples, "load_subset", lambda env, name: subset if name == "x/test" else [])
    keep = held_out(None, "x/test:3")  # the first three questions are on videos a and b
    assert [v for v in "abcde" if keep({"video_id": v})] == ["c", "d", "e"]
    with pytest.raises(ValueError):
        held_out(None, "x/test")


def test_paired_scores_need_only_the_two_compared_variants():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "tec"))
    from paired import paired_scores

    first = {"a": {"video_id": "v", "iou": 1}, "b": {"video_id": "v", "iou": 0}}
    baseline = {"a": {"video_id": "v", "iou": 0.25}, "b": {"video_id": "v", "iou": 0.25}}
    n, mean, ref, delta, change = paired_scores(first, baseline)
    assert (n, mean, ref) == (2, 50, 25)
    assert delta == (25, 25, 25) and change == (100, 100, 100)


def test_qa_summary_labels_the_accuracy():
    row = _record("q", "v", "full", 1.0)
    row.update(choice=0, span=None)
    result = summarize([row], n_boot=10)
    assert result[0]["accuracy"] == 100 and "R@0.5" not in result[0]
    assert "Acc." in format_table(result) and "mIoU" not in format_table(result)


def test_online_reports_pair_both_public_and_archived_tec_names_with_their_selector():
    from src.tec.eval.stats import standalone_variant
    from tools.tec import online, ovobench

    for name in ("coverfold+tec@0.125", "kv:window=4,fold=1,comp=0:18+coverfold@0.125"):
        assert standalone_variant(name) == "coverfold@0.125"
        assert online.label(name) == "CoverFold + TEC"
        assert ovobench.label(name) == "CoverFold + TEC @0.125"
    assert standalone_variant("coverfold@0.125") is None


def test_aggregation_ignores_a_partial_last_record_and_rejects_malformed_complete_records(tmp_path):
    import json
    from src.tec.eval.stats import load_records

    path = tmp_path / "records.jsonl"
    valid = json.dumps(_record("q", "v", "full", 1.0)) + "\n"
    path.write_text(valid + '{"uid":')
    assert [r["uid"] for r in load_records([path])] == ["q"]
    path.write_text(valid + '{"uid":\n')
    with pytest.raises(json.JSONDecodeError):
        load_records([path])
