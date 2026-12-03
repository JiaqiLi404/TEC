import json
import types

import pytest
import torch

from src.tec.data.samples import ASK_GAPS, Sample, ask_time, asked, load_extremewhen, online
from src.tec.eval.runner import kept_budget
from src.tec.models.base import Prompt
from src.tec.selection import SelectionContext, build_selector
from src.tec.utils.allocation import even_counts, step_counts
from src.tec.video.loading import VideoFrames

from _helpers import make_ctx

COVERFOLD = "coverfold"


def test_step_quotas_never_look_ahead_and_add_up_to_the_budget_of_the_steps_so_far():
    gen = torch.Generator().manual_seed(0)
    text = (8 + torch.randint(0, 4, (40,), generator=gen)).tolist()  # the timestamps grow
    for per_step, ratio in ((180, 0.125), (180, 0.25), (88, 0.125), (6, 0.5)):
        counts = step_counts(per_step, text, ratio)
        assert int(counts.min()) >= 0 and int(counts.max()) <= per_step
        for steps in (1, 7, 23, len(text)):
            assert torch.equal(step_counts(per_step, text[:steps], ratio), counts[:steps])
            assert int(counts[:steps].sum()) == kept_budget(per_step * steps, sum(text[:steps]), ratio)


def test_coverfold_with_step_quotas_keeps_on_a_cut_video_what_it_keeps_of_the_whole():
    ctx = make_ctx(t=8, correlated=True)
    selector = build_selector(COVERFOLD)
    assert selector.step_quotas and not build_selector("divprune").step_quotas
    counts = step_counts(ctx.tokens.P, [3] * 8, 0.25)
    whole = selector.select(SelectionContext(ctx.tokens, ctx.prompt, counts=counts), int(counts.sum()))
    assert torch.equal(torch.bincount(whole.keep // ctx.tokens.P, minlength=8), counts)
    for steps in (1, 3, 6):
        cut = ctx.tokens.prefix(steps, float(steps))
        part = selector.select(SelectionContext(cut, ctx.prompt, counts=counts[:steps]), int(counts[:steps].sum()))
        inside = whole.keep < steps * ctx.tokens.P
        assert torch.equal(part.keep, whole.keep[inside])
        assert torch.equal(part.feats, whole.feats[inside])
        assert all(torch.equal(a, b[inside]) for a, b in zip(part.deepstack, whole.deepstack))
    with pytest.raises(ValueError):  # quotas that do not add up to the budget
        selector.select(SelectionContext(ctx.tokens, ctx.prompt, counts=counts), int(counts.sum()) + 1)


def test_a_question_sees_the_steps_whose_last_frame_has_arrived():
    video = VideoFrames(frames=torch.zeros(5, 3, 2, 2), frame_indices=[0, 15, 30, 45, 60], fps=7.5, total_frames=61,
                        backend="test")
    assert video.step_ends().tolist() == [2.0, 6.0, 8.0]  # the last step repeats its frame, as step_times
    assert video.step_times().tolist() == [1.0, 5.0, 8.0]


def test_ask_times_fall_after_the_event_inside_their_gap_and_the_video():
    sample = Sample(uid="x:test:0", dataset="x", split="test", video_id="v", video_path="v.mp4", query="q",
                    target=(100.0, 110.0))
    target, duration = sample.target, 3000.0
    assert ask_time(asked(sample, "end").extra["ask"], target, duration) == duration
    assert 110.0 <= ask_time(asked(sample, "rand").extra["ask"], target, duration) <= duration
    for tag, low, high in ASK_GAPS:
        when = ask_time(asked(sample, tag, low, high).extra["ask"], target, duration)
        assert 110.0 + low <= when <= (duration if high is None else min(duration, 110.0 + high))
    assert ask_time(asked(sample, "g4", 1800.0, None).extra["ask"], target, 1500.0) == 1500.0  # beyond the video: its end
    draws = {asked(sample, "rand").extra["ask"]["u"], asked(sample, "g0").extra["ask"]["u"],
             asked(Sample(**{**sample.__dict__, "uid": "x:test:1"}), "rand").extra["ask"]["u"]}
    assert len(draws) == 3 and asked(sample, "rand").uid == "x:test:0@rand"


def test_online_asks_every_query_once_at_the_end_and_once_at_random_each_videos_end_askings_first():
    samples = [Sample(uid=f"x:test:{i}", dataset="x", split="test", video_id=f"v{i // 2}", video_path=f"v{i // 2}.mp4",
                      query="q", target=(1.0 + i, 2.0 + i)) for i in range(4)]
    assert [s.uid for s in online(samples)] == ["x:test:0@end", "x:test:1@end", "x:test:0@rand", "x:test:1@rand",
                                                "x:test:2@end", "x:test:3@end", "x:test:2@rand", "x:test:3@rand"]


def test_extremewhen_asks_each_question_in_every_gap_its_video_reaches_and_at_the_end(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    rows = [{"qid": "a_q1", "video_id": "a", "source_corpus": "VideoMME", "question": "When does it rain? ",  # the release's types
             "correct_interval": [100.0, 110.0], "duration_s": 10.0, "video_duration_s": 1000.0, "category": "scene"},
            {"qid": "b_q1", "video_id": "b", "source_corpus": "LVBench", "question": "When?",
             "correct_interval": [1.0, 2.0], "duration_s": 1.0, "video_duration_s": 4000.0, "category": "action"}]
    (tmp_path / "ExtremeWhenBench" / "data").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "ExtremeWhenBench" / "data" / "test-00000-of-00001.parquet")
    samples = load_extremewhen(types.SimpleNamespace(data_root=tmp_path), "videomme")
    assert [s.uid for s in samples] == [f"extremewhen:videomme:a_q1@{tag}" for tag in ("g0", "g1", "g2", "end")]
    assert all(s.target == (100.0, 110.0) and s.query == "When does it rain?" and s.duration == 1000.0 for s in samples)
    assert samples[0].video_path.replace("\\", "/").endswith("VideoMME/data/a.mp4")
    assert json.dumps(samples[1].extra["ask"]).startswith('{"tag": "g1", "low": 60.0, "high": 300.0')


modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from test_flashvid import P, T, VID, setup, with_saliency  # noqa: E402,F401  (setup is a fixture)


@pytest.mark.parametrize("spec", ["dtd", "novacov", "visionzip", "tome", "stcpruner"])
def test_the_streaming_baselines_with_step_quotas_keep_on_a_cut_video_what_they_keep_of_the_whole(spec):
    ctx = with_saliency(make_ctx(t=8, correlated=True))
    selector = build_selector(spec)
    assert selector.step_quotas
    counts = step_counts(ctx.tokens.P, [3] * 8, 0.25)
    whole = selector.select(SelectionContext(ctx.tokens, ctx.prompt, counts=counts), int(counts.sum()))
    assert torch.equal(torch.bincount(whole.keep // ctx.tokens.P, minlength=8), counts)
    for steps in (1, 3, 6):
        cut = ctx.tokens.prefix(steps, float(steps))
        part = selector.select(SelectionContext(cut, ctx.prompt, counts=counts[:steps]), int(counts[:steps].sum()))
        inside = whole.keep < steps * ctx.tokens.P
        assert torch.equal(part.keep, whole.keep[inside])
        if whole.feats is not None:
            assert torch.allclose(part.feats, whole.feats[inside], atol=1e-6)
            assert all(torch.allclose(a, b[inside], atol=1e-6) for a, b in zip(part.deepstack, whole.deepstack))
    plain = selector.select(ctx, int(counts.sum()))  # without quotas: the budget split as before (DTD: the first frame whole)
    first = int((plain.keep < ctx.tokens.P).sum())
    assert first == (ctx.tokens.P if spec.startswith("dtd") else int(even_counts(8, int(counts.sum()))[0]))


def asked_after(prompt, steps):
    """The fixture's prompt asked after ``steps`` steps: its opening and those steps, then the same question."""
    end = 4 + steps * (P + 5)
    ids = torch.cat([prompt.input_ids[:end], prompt.input_ids[-3:]])
    return Prompt(input_ids=ids, video_pos=(ids == VID).nonzero(as_tuple=True)[0],
                  position_ids=torch.arange(len(ids)).expand(3, -1).clone(), next_position=len(ids), query=prompt.query,
                  query_embeds=prompt.query_embeds, step_of_pos=torch.cat([prompt.step_of_pos[:end], prompt.step_of_pos[-3:]]))


def test_rekv_visual_readers_only_update_kept_visual_positions_in_the_first_layer(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    visual = engine.rekv_memory(tokens, prompt, keep, comp=(0, 1), readers="visual", reach=1, offload=False)
    text = engine.rekv_memory(tokens, prompt, keep, comp=(0, 1), readers="text", reach=1, offload=False)
    all_positions = engine.rekv_memory(tokens, prompt, keep, comp=(0, 1), readers="all", reach=1, offload=False)
    assert torch.equal(visual["keep"], keep)
    # Layer one's stored keys reflect the reader mask used in layer zero.
    for step, (a, b, both) in enumerate(zip(visual["blocks_k"][1], text["blocks_k"][1], all_positions["blocks_k"][1])):
        step_ids = prompt.input_ids[prompt.step_of_pos == step]
        stayed = (step_ids != VID) | torch.isin((step_ids == VID).cumsum(0) - 1 + step * P, keep)
        is_visual = step_ids[stayed] == VID
        torch.testing.assert_close(a[:, :, is_visual], both[:, :, is_visual])
        torch.testing.assert_close(b[:, :, ~is_visual], both[:, :, ~is_visual])
    assert any(not torch.equal(a, b) for a, b in zip(visual["blocks_k"][1], text["blocks_k"][1]))


def test_rekv_memory_with_reach_zero_lends_a_blocks_pruned_tokens_to_that_block_only(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    with torch.inference_mode():
        none = engine.rekv_memory(tokens, prompt, keep, offload=False, comp=(0, 2), readers="all", reach=0)
        two = engine.rekv_memory(tokens, prompt, keep, offload=False, comp=(0, 2), readers="all", reach=2)
    assert none["bounds"] == two["bounds"]
    layers = sorted(none["blocks_k"])[1:]  # a layer's keys show what the layers below read (layer 0's only the inputs)
    assert all(torch.equal(none["blocks_k"][layer][0], two["blocks_k"][layer][0]) for layer in layers)
    assert not all(torch.equal(a, b) for layer in layers for a, b in zip(none["blocks_k"][layer][1:], two["blocks_k"][layer][1:]))


@pytest.mark.parametrize("comp", [None, (0, 2)])
def test_rekv_memory_cut_where_a_question_comes_is_the_memory_of_the_steps_so_far(setup, comp):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    extra = {} if comp is None else {"comp": comp, "readers": "all", "reach": 2}
    with torch.inference_mode():
        whole = engine.rekv_memory(tokens, prompt, keep, offload=False, **extra)
        for steps in (1, 3, T):
            question = asked_after(prompt, steps)
            alone = engine.rekv_memory(tokens.prefix(steps, float(steps)), question, keep[keep < steps * P], offload=False,
                                       **extra)
            view = engine.rekv_cut(whole, question)
            assert view["bounds"] == alone["bounds"] and view["end"] == alone["end"] and view["positions"] == alone["positions"]
            assert torch.equal(view["keep"], alone["keep"])
            for layer in range(len(alone["reps"])):
                assert torch.equal(view["reps"][layer], alone["reps"][layer])
                assert len(view["blocks_k"][layer]) == steps
                assert all(torch.equal(a, b) for a, b in zip(view["blocks_k"][layer], alone["blocks_k"][layer]))
                assert all(torch.equal(a, b) for a, b in zip(view["blocks_v"][layer], alone["blocks_v"][layer]))
            mine = engine.rekv_answer(view, question, topk=2, max_new_tokens=3)
            theirs = engine.rekv_answer(alone, question, topk=2, max_new_tokens=3)
            assert mine.token_ids == theirs.token_ids and mine.token_logprobs == theirs.token_logprobs
        assert len(whole["bounds"]) == T and all(len(blocks) == T for blocks in whole["blocks_k"].values())
        other = asked_after(prompt, 2)
        other.input_ids[5] += 1  # a video that is not the memory's
        with pytest.raises(ValueError):
            engine.rekv_cut(whole, other)
