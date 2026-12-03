import types

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

from src.tec.models.base import Prompt, VisualTokens  # noqa: E402
from src.tec.models.qwen3 import Qwen3Engine  # noqa: E402

VS, VE, VID, VOCAB, D, T, P, LAYERS = 997, 998, 999, 1000, 64, 6, 6, 4


@pytest.fixture(scope="module")
def setup():
    config = Qwen3VLTextConfig(vocab_size=VOCAB, hidden_size=D, intermediate_size=128, num_hidden_layers=LAYERS,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                               rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True})
    for attr in ("rope_scaling", "rope_parameters"):  # the rotary half is 8 wide here
        value = getattr(config, attr, None)
        if isinstance(value, dict):
            value.update(mrope_section=[2, 3, 3], mrope_interleaved=True)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    lm = modeling.Qwen3VLTextModel(config).eval()
    engine = Qwen3Engine.__new__(Qwen3Engine)
    engine.model = types.SimpleNamespace(config=types.SimpleNamespace(vision_start_token_id=VS, vision_end_token_id=VE,
                                                                      video_token_id=VID))
    engine.lm, engine.embed, engine.device = lm, lm.embed_tokens, torch.device("cpu")
    ids, owner = [1, 2, 3, 4], [-1] * 4
    for t in range(T):  # the stamp text, the markers, the visual tokens of every step
        ids += [10 + t, 20, 30 + t % 2, VS] + [VID] * P + [VE]
        owner += [t] * (P + 5)
    ids += [40, 41]
    owner += [-1] * 2
    input_ids = torch.tensor(ids)
    prompt = Prompt(input_ids=input_ids, video_pos=(input_ids == VID).nonzero(as_tuple=True)[0],
                    position_ids=torch.arange(len(ids)).expand(3, -1).clone(), next_position=len(ids), query="q",
                    query_embeds=torch.zeros(1, D), step_of_pos=torch.tensor(owner))
    gen = torch.Generator().manual_seed(1)
    tokens = VisualTokens(feats=0.5 * torch.randn(T, P, D, generator=gen), grid=(2, 3),
                          times=torch.arange(T, dtype=torch.float64) + 0.5, duration=float(T))
    keep = torch.cat([torch.randperm(P, generator=gen)[:2].sort().values + t * P for t in range(T)])
    return engine, tokens, prompt, keep


def test_the_readers_start_delay_steps_after_the_pruned_tokens_step(setup):
    engine, tokens, prompt, keep = setup
    pruned = torch.ones(tokens.N, dtype=torch.bool)
    pruned[keep] = False
    pruned[P:] = False  # only the first step's pruned tokens change
    changed = VisualTokens(feats=(tokens.feats.reshape(tokens.N, -1) + 3.0 * pruned[:, None]).reshape(tokens.feats.shape),
                           grid=tokens.grid, times=tokens.times, duration=tokens.duration)
    owner, is_video = prompt.step_of_pos, prompt.input_ids == VID
    with torch.inference_mode():
        for delay in (0, 2):
            a = engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, LAYERS), delay=delay)
            b = engine.stream_memory(changed, prompt, keep, window=2, comp=(0, LAYERS), delay=delay)
            assert torch.equal(a["rows"], b["rows"])
            rows = a["rows"]
            early = torch.isin(rows, ((owner >= 0) & (owner < delay)).nonzero(as_tuple=True)[0])  # the steps before the readers
            reader = torch.isin(rows, ((owner == delay) & ~is_video).nonzero(as_tuple=True)[0])  # the first step that reads
            for layer in range(1, LAYERS):
                ka, kb = a["cache"].layers[layer].keys, b["cache"].layers[layer].keys  # one column per memory row
                assert torch.equal(ka[:, :, early], kb[:, :, early]), (delay, layer)
                assert not torch.allclose(ka[:, :, reader], kb[:, :, reader]), (delay, layer)


def test_a_delay_needs_the_compensation_and_a_window(setup):
    engine, tokens, prompt, keep = setup
    for options in (dict(window=2, delay=1), dict(window=None, comp=(0, 2), delay=1), dict(window=2, comp=(0, 2), delay=-1)):
        with pytest.raises(ValueError):
            engine.stream_memory(tokens, prompt, keep, **options)


def test_flush_lets_the_last_step_read_what_the_delay_left_unread(setup):
    engine, tokens, prompt, keep = setup
    pruned = torch.ones(tokens.N, dtype=torch.bool)
    pruned[keep] = False
    pruned[: (T - 1) * P] = False  # only the last step's pruned tokens change: with a delay nobody reads them, unless flushed
    changed = VisualTokens(feats=(tokens.feats.reshape(tokens.N, -1) + 3.0 * pruned[:, None]).reshape(tokens.feats.shape),
                           grid=tokens.grid, times=tokens.times, duration=tokens.duration)
    owner, is_video = prompt.step_of_pos, prompt.input_ids == VID
    with torch.inference_mode():
        for flush in (False, True):
            a = engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, LAYERS), delay=2, flush=flush)
            b = engine.stream_memory(changed, prompt, keep, window=2, comp=(0, LAYERS), delay=2, flush=flush)
            last_text = torch.isin(a["rows"], ((owner == T - 1) & ~is_video).nonzero(as_tuple=True)[0])
            same = torch.equal(a["cache"].layers[1].keys[:, :, last_text], b["cache"].layers[1].keys[:, :, last_text])
            assert same != flush, flush  # unread without flush, read by the last step's text with it
    with pytest.raises(ValueError):
        engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, 2), flush=True)  # flush needs a delay


def test_blind_keeps_the_text_from_reading_any_visual_token(setup):
    engine, tokens, prompt, keep = setup
    every = torch.arange(tokens.N)
    changed = VisualTokens(feats=tokens.feats + 3.0, grid=tokens.grid, times=tokens.times, duration=tokens.duration)
    is_video = prompt.input_ids == VID
    with torch.inference_mode():
        for blind in (None, (0, LAYERS)):
            a = engine.stream_memory(tokens, prompt, every, window=None, blind=blind)
            b = engine.stream_memory(changed, prompt, every, window=None, blind=blind)
            text = ~is_video[a["rows"]]
            same = all(torch.equal(a["cache"].layers[i].keys[:, :, text], b["cache"].layers[i].keys[:, :, text])
                       for i in range(LAYERS))
            assert same == (blind is not None), blind
    with pytest.raises(ValueError):
        engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, 2), blind=(0, 2))


def test_visual_readers_reach_the_kept_tokens_and_not_the_text(setup):
    engine, tokens, prompt, keep = setup
    pruned = torch.ones(tokens.N, dtype=torch.bool)
    pruned[keep] = False
    changed = VisualTokens(feats=(tokens.feats.reshape(tokens.N, -1) + 3.0 * pruned[:, None]).reshape(tokens.feats.shape),
                           grid=tokens.grid, times=tokens.times, duration=tokens.duration)
    is_video = prompt.input_ids == VID
    with torch.inference_mode():
        out = {}
        for readers in ("text", "visual"):
            a = engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, LAYERS), readers=readers)
            b = engine.stream_memory(changed, prompt, keep, window=2, comp=(0, LAYERS), readers=readers)
            visual = is_video[a["rows"]]
            out[readers] = (torch.equal(a["cache"].layers[1].keys[:, :, ~visual], b["cache"].layers[1].keys[:, :, ~visual]),
                            torch.equal(a["cache"].layers[1].keys[:, :, visual], b["cache"].layers[1].keys[:, :, visual]))
    assert out["text"] == (False, True)  # the text reads them, the kept visual tokens do not
    assert out["visual"][1] is False  # the kept visual tokens read them


def test_a_fast_start_builds_the_cache_the_steps_build_and_reports_once_per_block(setup, monkeypatch):
    import src.tec.models.qwen3 as qwen3

    engine, tokens, prompt, keep = setup
    monkeypatch.setattr(qwen3, "FAST_STEPS", 2)
    every, steps, blocks = torch.arange(tokens.N), [], []
    with torch.inference_mode():
        a = engine.stream_memory(tokens, prompt, every, on_step=lambda step, seconds, n: steps.append((step, n)))
        b = engine.stream_memory(tokens, prompt, every, fast=5, on_step=lambda step, seconds, n: blocks.append((step, n)))
        c = engine.stream_memory(tokens, prompt, keep, feed="kept", fast=T)  # the pruned stream, every step by blocks
        d = engine.stream_memory(tokens, prompt, keep, feed="kept")
        for bad in ({"window": 2, "fast": 2}, {"window": 2, "comp": (0, 2), "offload": True}, {"fast": -1}):
            with pytest.raises(ValueError):
                engine.stream_memory(tokens, prompt, keep, **bad)
    # steps 0-1 and 2-3 by blocks of two, step 4 alone (fast stops at 5), then step 5 by itself
    assert blocks == [steps[i] for i in (1, 3, 4, 5)]
    for x, y in ((a, b), (d, c)):
        assert torch.equal(x["rows"], y["rows"])
        for i in range(LAYERS):
            assert torch.allclose(x["cache"].layers[i].keys, y["cache"].layers[i].keys, atol=1e-5)
            assert torch.allclose(x["cache"].layers[i].values, y["cache"].layers[i].values, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="transformers' offloaded cache needs a GPU")
def test_an_offloaded_cache_waits_in_host_memory_and_computes_what_the_gpu_cache_does(setup):
    import copy
    import dataclasses

    engine, tokens, prompt, keep = setup
    gpu = Qwen3Engine.__new__(Qwen3Engine)
    gpu.model, gpu.lm, gpu.device = engine.model, copy.deepcopy(engine.lm).cuda(), torch.device("cuda")
    gpu.embed = gpu.lm.embed_tokens
    moved = dataclasses.replace(prompt, input_ids=prompt.input_ids.cuda(), video_pos=prompt.video_pos.cuda(),
                                position_ids=prompt.position_ids.cuda(), step_of_pos=prompt.step_of_pos.cuda())
    on_gpu = VisualTokens(feats=tokens.feats.cuda(), grid=tokens.grid, times=tokens.times, duration=tokens.duration)
    every = torch.arange(tokens.N)
    with torch.inference_mode():
        a = gpu.stream_memory(on_gpu, moved, every)
        b = gpu.stream_memory(on_gpu, moved, every, offload=True, fast=2)
        torch.cuda.synchronize()
    assert torch.equal(a["rows"], b["rows"])
    assert all(layer.keys.device.type == "cpu" and layer.keys.is_pinned() for layer in b["cache"].layers)  # host memory
    for x, y in zip(a["cache"].layers, b["cache"].layers):
        assert torch.allclose(x.keys.cpu(), y.keys.cpu(), atol=1e-4) and torch.allclose(x.values.cpu(), y.values.cpu(), atol=1e-4)
