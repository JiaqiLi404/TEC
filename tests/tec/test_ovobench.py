import hashlib
import json
import types

import pytest
import torch

from src.tec.data.samples import ask_time, load_ovobench
from src.tec.eval import ovobench, runner
from src.tec.eval.runner import Variant
from src.tec.models.base import Prompt, RunOutput, VisualTokens
from src.tec.video.loading import VideoFrames, rekv_frame_indices, rekv_until


def test_the_prompts_are_ovo_benchs_own():
    hashes = {"BR_PROMPT_TEMPLATE": "1376a5a1608a4dab94246357342becb62ac6a683",  # constant.py at c34093f
              "REC_PROMPT_TEMPLATE": "47360f6d912b9c8016e24b4ac01947998b5743d1",
              "SSR_PROMPT_TEMPLATE": "51abc1b877ad04f74aeab8be7c0d38d9d4e77b56",
              "CRR_PROMPT_TEMPLATE": "8fbb32f1259b93580475ea54424dc112c55ac9c3"}
    for name, digest in hashes.items():
        assert hashlib.sha1(getattr(ovobench, name).encode("utf-8")).hexdigest() == digest
    assert ovobench.prompt("EPM", "Who? ", ["a", "b", "c"]) == (
        "\nQuestion: Who? \nOptions:\nA. a; B. b; C. c;\n\nRespond only with the letter corresponding to your chosen option "
        "(e.g., A, B, C). \nDo not include any additional text or explanation in your response.\n")
    assert "Now, answer the following question: How many times did they jump?\n" in ovobench.prompt(
        "REC", "How many times did they jump?")
    assert "procedures: \ncut the bread\nYour task" in ovobench.prompt("SSR", "cut the bread")
    assert "end of the video.\nWhat next?\nDecide" in ovobench.prompt("CRR", "What next?")
    with pytest.raises(KeyError):
        ovobench.prompt("XYZ", "q")


def test_the_scores_follow_ovo_benchs_scorer():
    assert ovobench.final_line(" A\n\nB. dog \n") == "B. dog" and ovobench.final_line("") == "" and ovobench.final_line(None) == ""
    official = ovobench.official_score
    assert official("OCR", "B", 1) == 1 and official("OCR", "C", 1) == 0 and official("OCR", None, 0) == 0
    assert official("EPM", "Answer: C", 0) == 1  # the right letter anywhere in the line: the "A" of "Answer"
    assert official("REC", "3", 3) == 1 and official("REC", "1 and 2", 12) == 1 and official("REC", "three", 3) == 0
    assert official("SSR", "N", 0) == 1 and official("SSR", "Yes.", 1) == 1 and official("SSR", "No", 1) == 0
    assert official("CRR", "Y", 1) == 1 and official("CRR", "Yes", 0) == 0 and official("CRR", "No, not yet", 0) == 1
    assert [ovobench.choice(text, 4) for text in ("B", "Answer: B", "(C) a cup", "I think D.", "None", "", None)] ==         [1, 1, 2, 3, None, None, None]
    assert ovobench.score("EPM", "Answer: C", 0, 3) == 0 and ovobench.score("EPM", "Answer: C", 2, 3) == 1  # the letter named
    assert ovobench.score("OCR", "B", 1, 3) == ovobench.official_score("OCR", "B", 1) == 1  # a bare letter: the same score
    assert ovobench.score("SSR", "No", 0) == 1 and ovobench.score("REC", "4", 4) == 1  # the others: the official rules


def test_the_averages_are_the_mean_of_the_category_means_of_the_task_means():
    scores = {"EPM": [1, 0], "ASI": [1], "OCR": [0, 0, 1, 1], "REC": [1, 1, 0, 0]}
    out = ovobench.summary(scores)
    assert out["EPM"] == 50 and out["backward avg"] == 75 and out["realtime avg"] == 50 and out["forward avg"] == 50
    assert out["overall"] == pytest.approx((75 + 50 + 50) / 3)
    tasks = [task for task, values in scores.items() for _ in values]
    flat = [value for values in scores.values() for value in values]
    weights = ovobench.weights(tasks)  # the overall score as one weighted mean over the askings
    assert sum(weights) == pytest.approx(1) and 100 * sum(w * s for w, s in zip(weights, flat)) == pytest.approx(out["overall"])


def test_every_question_and_test_point_is_a_sample_asked_at_the_end_of_its_clip(tmp_path):
    items = [{"id": 0, "task": "EPM", "video": "Ego4D/a.mp4", "realtime": 3.2, "question": "Who? ", "options": ["x", "y"],
              "gt": 1, "answer": "y"},
             {"id": 1, "task": "REC", "video": "p/b.mp4", "activity": "jump",
              "test_info": [{"realtime": 5, "count": 1}, {"realtime": 9.5, "count": 2}]},
             {"id": 2, "task": "SSR", "video": "Ego4D/a.mp4", "test_info": [{"realtime": 4, "step": "cut", "type": 0}]},
             {"id": 3, "task": "CRR", "video": "p/b.mp4", "question": "What next?", "test_info": [{"realtime": 2.1, "type": 1}]}]
    (tmp_path / "OVO-Bench").mkdir()
    (tmp_path / "OVO-Bench" / "ovo_bench_new.json").write_text(json.dumps(items), encoding="utf-8")
    samples = load_ovobench(types.SimpleNamespace(data_root=tmp_path), "test")
    assert [s.uid for s in samples] == ["ovobench:test:0", "ovobench:test:2#0", "ovobench:test:1#0", "ovobench:test:1#1",
                                        "ovobench:test:3#0"]  # a video's questions together
    by = {s.uid: s for s in samples}
    mc = by["ovobench:test:0"]
    assert mc.task == "ovo" and mc.query == "Who? " and mc.extra["options"] == ["x", "y"] and mc.extra["answer"] == 1
    assert mc.extra["ask"] == {"tag": "ovo", "at": 4.0} and mc.extra["category"] == "backward"  # ceil(realtime)
    assert mc.video_path == str(tmp_path / "OVO-Bench" / "src_videos" / "Ego4D" / "a.mp4")
    rec = by["ovobench:test:1#1"]
    assert rec.query == "How many times did they jump?" and rec.extra["answer"] == 2 and rec.extra["ask"]["at"] == 10.0
    assert by["ovobench:test:2#0"].query == "cut" and by["ovobench:test:2#0"].extra["answer"] == 0
    assert by["ovobench:test:3#0"].query == "What next?" and by["ovobench:test:3#0"].extra["ask"]["at"] == 3.0
    assert ask_time(mc.extra["ask"], None, 60.0) == 4.0 and ask_time(mc.extra["ask"], None, 3.5) == 3.5  # capped as the clip
    with pytest.raises(KeyError):
        load_ovobench(types.SimpleNamespace(data_root=tmp_path), "val")


def test_a_stream_read_as_far_as_its_last_question_has_the_whole_videos_steps():
    indices = rekv_frame_indices(300, 30.0)  # a frame every 2 s
    assert indices == [0, 60, 120, 180, 240]
    assert rekv_until(indices, 30.0, 4.5) == [0, 60, 120, 180] and rekv_until(indices, 30.0, 3.0) == [0, 60]
    assert rekv_until(indices, 30.0, 0.0) == [0, 60] and rekv_until(indices, 30.0, 100.0) == indices
    whole = VideoFrames(frames=torch.zeros(5, 3, 2, 2), frame_indices=indices, fps=30.0, total_frames=300, backend="test")
    cut = VideoFrames(frames=torch.zeros(4, 3, 2, 2), frame_indices=rekv_until(indices, 30.0, 4.5), fps=30.0,
                      total_frames=300, backend="test")
    assert cut.step_ends().tolist() == whole.step_ends().tolist()[:2] and cut.duration == whole.duration


def test_the_runner_asks_ovo_questions_on_the_memory_cut_where_they_come_and_scores_them(tmp_path, monkeypatch):
    def prompt_of(tokens, text):
        return Prompt(input_ids=torch.zeros(1, dtype=torch.long), video_pos=torch.zeros(1, dtype=torch.long),
                      position_ids=torch.zeros(3, 1, dtype=torch.long), next_position=1, query=text,
                      query_embeds=torch.randn(3, 8), step_of_pos=torch.full((1,), -1))

    class Ovo:
        def __init__(self):
            self.cuts, self.encoded, self.topks = [], 0, []

        def _sync(self):
            pass

        def encode_video(self, video):
            return VisualTokens(feats=torch.randn(video.steps, 6, 8), grid=(2, 3), times=video.step_times(),
                                duration=video.duration)

        def answer_ids(self, text, eos=True):
            return [1, 2]

        def rekv_text_prompt(self, tokens, text):
            prompt = prompt_of(tokens, text)
            prompt.steps = tokens.T
            return prompt

        def rekv_memory(self, tokens, prompt, keep, **options):
            self.encoded += 1
            return {"keep": keep.clone(), "steps": tokens.T}

        def rekv_cut(self, memory, prompt):
            self.cuts.append((memory["steps"], prompt.steps))
            return memory

        def rekv_answer(self, memory, prompt, max_new_tokens=16, topk=64):
            self.topks.append(topk)
            text = "Sure.\nB" if "Question:" in prompt.query else "2" if "How many" in prompt.query else "No"
            return RunOutput(text=text, token_ids=[1], kept_tokens=int(memory["keep"].shape[-1]), prefix_len=3,
                             timing={"prefill_s": 0.01}, logprob=0.0)

    frames = [0, 60, 120, 180, 240, 300, 360, 420]  # a frame every 2 s, steps ending at 2, 6, 10, 14 s
    loaded = []

    def load(path, **kwargs):
        loaded.append(kwargs.get("until"))
        indices = rekv_until(frames, 30.0, kwargs["until"]) if "until" in kwargs else frames
        return VideoFrames(frames=torch.zeros(len(indices), 3, 2, 2), frame_indices=indices, fps=30.0, total_frames=450,
                           backend="test")

    monkeypatch.setattr(runner, "load_video", load)
    items = [{"id": 0, "task": "EPM", "video": "a.mp4", "realtime": 6.5, "question": "Who?", "options": ["x", "y"], "gt": 1},
             {"id": 1, "task": "REC", "video": "a.mp4", "activity": "jump",
              "test_info": [{"realtime": 1.2, "count": 2}, {"realtime": 9.6, "count": 3}]}]
    (tmp_path / "OVO-Bench").mkdir()
    (tmp_path / "OVO-Bench" / "ovo_bench_new.json").write_text(json.dumps(items), encoding="utf-8")
    samples = load_ovobench(types.SimpleNamespace(data_root=tmp_path), "test")
    engine = Ovo()
    runner.run_sweep(engine, samples, [Variant.parse("full")], tmp_path / "records.jsonl", prefetch=1,
                     log=lambda message: None, protocol="rekv", count_text=True, quota="step", max_new_tokens=128,
                     rekv_topk=32)
    records = {r["uid"]: r for r in map(json.loads, (tmp_path / "records.jsonl").read_text().splitlines())}
    assert loaded == [10.0] and engine.encoded == 1  # read as far as the last question (ceil 9.6), encoded once
    assert engine.cuts == [(3, 2), (3, 1), (3, 3)]  # by 7 s two steps have arrived (ending at 2 and 6 s), by 2 s one, by 10 s three
    mc, early, late = records["ovobench:test:0"], records["ovobench:test:1#0"], records["ovobench:test:1#1"]
    assert mc["response"] == "B" and mc["iou"] == 1.0 and mc["official"] == 1
    assert mc["ovo"] == {"ovo": "EPM", "category": "backward", "item": 0, "point": None}
    assert early["iou"] == 1.0 and late["iou"] == 0.0 and late["answer"] == 3 and late["ask"]["time"] == 10.0
    assert mc["ask"] == {"tag": "ovo", "time": 7.0, "steps": 2, "gap": None}
    assert engine.topks == [32] * 3 and all(r["rekv_topk"] == 32 for r in records.values())  # two ReKV frames a block
    with pytest.raises(ValueError, match="protocol=rekv"):
        runner.run_sweep(engine, samples, [Variant.parse("full")], tmp_path / "other.jsonl", prefetch=1,
                         log=lambda message: None, count_text=True, quota="step")
    with pytest.raises(ValueError, match="rekv_topk"):  # the retrieval's blocks are ReKV's
        runner.run_sweep(engine, samples, [Variant.parse("full")], tmp_path / "other.jsonl", prefetch=1,
                         log=lambda message: None, count_text=True, quota="step", rekv_topk=0, protocol="rekv")
