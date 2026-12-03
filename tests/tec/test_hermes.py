import types

import pytest
import torch
import torch.nn.functional as F

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

import src.tec.models.qwen3 as qwen3  # noqa: E402
from src.tec.eval.runner import Variant  # noqa: E402
from src.tec.models import hermes  # noqa: E402
from src.tec.models.base import Prompt, VisualTokens  # noqa: E402
from src.tec.models.rekv import ReadCache  # noqa: E402

VS, VE, VID, EOS, VOCAB, D, T, P, LAYERS, KV = 997, 998, 999, 996, 1000, 64, 6, 6, 10, 2


def released(attentions: list[torch.Tensor]) -> list[torch.Tensor]:
    layers = len(attentions)
    short, long = int(layers * 0.1), int(layers * (1 - 0.3))
    raw, kinds = [], []
    for layer, weights in enumerate(attentions):
        if layer < short:
            kind, alpha, k = "short-term", 1, 20
        elif layer >= long:
            kind, alpha, k = "long-term", 0, 0.0
        else:
            progress = (layer - short) / (long - short)
            kind, alpha, k = "mid-term", 0.75 - 0.6 * progress, 20 - 12 * progress
        n = weights.shape[0]
        positions = torch.arange(n, dtype=torch.float32)
        recency = torch.exp(-k * ((n - 1 - positions) / max(n - 1, 1)))
        attn_norm = (weights - weights.min()) / (weights.max() - weights.min() + 1e-6)
        recency_norm = (recency - recency.min()) / (recency.max() - recency.min() + 1e-6)
        raw.append(attn_norm * (1 - alpha) + recency_norm * alpha)
        kinds.append(kind)
    refined = [s.clone() for s in raw]
    for i in range(len(refined) - 2, -1, -1):
        gamma = 0.4 if kinds[i] == "long-term" else 0.3 if kinds[i] == "mid-term" else 0.1
        nxt = refined[i + 1]
        if refined[i].shape[0] != nxt.shape[0]:
            nxt = F.interpolate(nxt.view(1, 1, -1), size=refined[i].shape[0], mode="linear", align_corners=False).view(-1)
        refined[i] = (1 - gamma) * refined[i] + gamma * nxt
    return refined


def test_the_layer_kinds_and_mixes_are_the_released_ones():
    assert [hermes.layer_kind(i, 36) for i in range(36)] == ["short"] * 3 + ["mid"] * 22 + ["long"] * 11
    assert [hermes.layer_kind(i, 28) for i in range(28)] == ["short"] * 2 + ["mid"] * 17 + ["long"] * 9  # Qwen2.5-VL-7B
    assert hermes.recency_mix(0, 36) == (1.0, 20.0) and hermes.recency_mix(30, 36) == (0.0, 0.0)
    assert hermes.recency_mix(3, 36) == pytest.approx((0.75, 20.0))
    assert hermes.recency_mix(24, 36) == pytest.approx((0.75 - 0.6 * 21 / 22, 20 - 12 * 21 / 22))
    assert hermes.MIXED_QUESTION == hermes.LOCAL_QUESTION + "; " + hermes.GLOBAL_QUESTION


@pytest.mark.parametrize("lengths", [[9] * 36, [7, 7, 9, 9, 8, 8, 8, 9, 9, 9]])
def test_the_scores_and_their_smoothing_are_the_released_ones(lengths):
    gen = torch.Generator().manual_seed(len(lengths))
    attentions = [torch.rand(n, generator=gen) for n in lengths]
    mine = hermes.smooth([hermes.layer_score(a, i, len(lengths)) for i, a in enumerate(attentions)])
    for a, b in zip(mine, released(attentions)):
        assert torch.allclose(a, b, atol=1e-6)


def test_a_long_term_layer_keeps_one_fewer_and_one_time_adds_no_recency():
    score = torch.tensor([0.1, 0.9, 0.5, 0.7, 0.3])
    assert hermes.kept_entries(score, 3, 0, 10).tolist() == [1, 2, 3]
    assert hermes.kept_entries(score, 3, 9, 10).tolist() == [1, 3]  # long-term: the summary takes the third place
    assert hermes.kept_entries(score, 9, 4, 10).tolist() == [0, 1, 2, 3, 4]  # at most all of them
    weights = torch.tensor([0.2, 0.6, 0.4])
    alpha = hermes.recency_mix(3, 10)[0]
    assert torch.allclose(hermes.layer_score(weights, 3, 10, recency=False), torch.tensor([0.0, 1.0, 0.5]) * (1 - alpha),
                          atol=1e-5)
    assert torch.equal(hermes.layer_score(weights, 0, 10, recency=False), torch.zeros(3))  # short-term: recency alone


class TinyTokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):  # ReKV's question alone; a pseudo-question
        size = 3 if text not in hermes.QUESTION.values() else 4 + list(hermes.QUESTION.values()).index(text)
        return types.SimpleNamespace(input_ids=torch.arange(50, 50 + size)[None])

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


@pytest.fixture(scope="module")
def setup():
    config = Qwen3VLTextConfig(vocab_size=VOCAB, hidden_size=D, intermediate_size=128, num_hidden_layers=LAYERS,
                               num_attention_heads=4, num_key_value_heads=KV, head_dim=16, max_position_embeddings=4096,
                               rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True})
    for attr in ("rope_scaling", "rope_parameters"):  # the rotary half is 8 wide here
        value = getattr(config, attr, None)
        if isinstance(value, dict):
            value.update(mrope_section=[2, 3, 3], mrope_interleaved=True)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    lm = modeling.Qwen3VLTextModel(config).eval()
    engine = qwen3.Qwen3Engine.__new__(qwen3.Qwen3Engine)
    engine.model = types.SimpleNamespace(config=types.SimpleNamespace(vision_start_token_id=VS, vision_end_token_id=VE,
                                                                      video_token_id=VID),
                                         lm_head=torch.nn.Linear(D, VOCAB, bias=False))
    engine.lm, engine.embed, engine.device = lm, lm.embed_tokens, torch.device("cpu")
    engine.tokenizer = TinyTokenizer()
    engine.eos_ids = {EOS}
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
                          times=torch.arange(T, dtype=torch.float64) + 0.5, duration=float(T),
                          deepstack=[0.1 * torch.randn(T * P, D, generator=gen) for _ in range(2)])
    return engine, tokens, prompt


def text_positions(prompt):
    end = int(prompt.input_ids.shape[0]) - 2  # the two question tokens follow the video part
    return [i for i in range(end) if int(prompt.input_ids[i]) != VID]


def test_every_layer_keeps_the_budget_in_every_head_and_the_long_term_ones_a_summary(setup):
    engine, tokens, prompt = setup
    text = text_positions(prompt)
    with torch.inference_mode():
        memory = engine.hermes_memory(tokens, prompt, 9)
        shapes = [tuple(layer.keys.shape) for layer in memory["cache"].layers]  # before the question adds to the cache
        out = engine.run(tokens, prompt, memory["keep"], memory=memory, max_new_tokens=2)
    rows, keep = memory["rows"], memory["keep"]
    assert rows.shape == (LAYERS, KV, len(text) + 9) and keep.shape == (LAYERS, KV, 9)
    assert memory["info"]["compressions"] == T - 1  # 6 visual tokens a step: over 9 from the second step on
    for i in range(LAYERS):
        assert shapes[i] == (1, KV, len(text) + 9, 16)
        assert torch.equal(rows[i, 0], rows[i, 1]) and set(text) <= set(rows[i, 0].tolist())
        long = hermes.layer_kind(i, LAYERS) == "long"
        assert bool(memory["summary"][i].any()) == long  # an earlier summary may stay beside the newest
        if long:
            assert bool(memory["summary"][i, -1])  # the newest at the end of the cache, as released
    assert any(not torch.equal(keep[0], keep[i]) for i in range(1, LAYERS))  # every layer its own
    assert out.prefix_len == len(text) + 9 + 2 and out.kept_tokens == 9


def test_a_long_term_layers_summary_is_the_mean_of_what_it_evicted(setup):
    engine, tokens, prompt = setup
    every = torch.arange(tokens.N)
    with torch.inference_mode():
        full = engine.stream_memory(tokens, prompt, every, window=None)  # what the cache holds before the one cut
        memory = engine.hermes_memory(tokens, prompt, tokens.N - 3)  # 30 visual tokens, then 36: cut once, at the end
    assert memory["info"]["compressions"] == 1
    held = full["rows"].tolist()
    for i in range(LAYERS):
        order, summary = memory["order"][i], memory["summary"][i]
        layer, whole = memory["cache"].layers[i], full["cache"].layers[i]
        real = order[~summary].tolist()
        at = [held.index(p) for p in real]
        assert torch.equal(layer.keys[0, :, :len(real)], whole.keys[0, :, at])  # what stays, as computed
        gone = [held.index(p) for p in held if p not in real]
        long = hermes.layer_kind(i, LAYERS) == "long"
        assert len(gone) == 3 + long and int(summary.sum()) == long
        if long:  # the mean of the evicted values; of their keys each rotated from its own position to the summary's
            assert torch.allclose(layer.values[0, :, -1], whole.values[0, :, gone].mean(1), atol=1e-6)
            place = int(prompt.position_ids[:, real].max()) + 1
            shift = torch.tensor([place - held[g] for g in gone])
            cos, sin = engine.lm.rotary_emb(whole.keys, shift.expand(3, 1, -1))
            moved = modeling.apply_rotary_pos_emb(whole.keys[:, :, gone], whole.keys[:, :, gone], cos, sin)[1]
            assert torch.allclose(layer.keys[0, :, -1], moved[0].mean(1), atol=1e-5)


def test_nothing_is_cut_while_the_cache_holds_no_more_than_the_budget(setup):
    engine, tokens, prompt = setup
    every = torch.arange(tokens.N)
    seen = []
    with torch.inference_mode():
        whole = engine.hermes_memory(tokens, prompt, tokens.N, on_step=lambda step, s, n: seen.append((step, n)))
        full = engine.stream_memory(tokens, prompt, every, window=None)
        assert whole["info"]["compressions"] == 0 and torch.equal(whole["rows"], full["rows"].expand(LAYERS, KV, -1))
        for mine, theirs in zip(whole["cache"].layers, full["cache"].layers):
            assert torch.equal(mine.keys, theirs.keys) and torch.equal(mine.values, theirs.values)
        a = engine.run(tokens, prompt, whole["keep"], memory=whole, max_new_tokens=3)
        b = engine.run(tokens, prompt, every, memory=full, max_new_tokens=3)
    assert seen == [(t, 4 + 11 * (t + 1)) for t in range(T)]  # the template, then 11 positions a step
    assert a.token_ids == b.token_ids and a.token_logprobs == b.token_logprobs and a.prefix_len == b.prefix_len


def test_a_step_never_reads_later_steps(setup):
    engine, tokens, prompt = setup
    feats = tokens.feats.clone()
    feats[-1] += 3.0  # the last step only
    changed = VisualTokens(feats=feats, grid=tokens.grid, times=tokens.times, duration=tokens.duration,
                           deepstack=tokens.deepstack)
    with torch.inference_mode():
        a = engine.hermes_memory(tokens, prompt, 9)
        b = engine.hermes_memory(changed, prompt, 9)
    for i in range(LAYERS):  # the text before the last step, computed before it, is held in both
        rows_a, rows_b = a["order"][i].tolist(), b["order"][i].tolist()
        for position in text_positions(prompt):
            if int(prompt.step_of_pos[position]) < T - 1:
                ia, ib = rows_a.index(position), rows_b.index(position)
                assert torch.equal(a["cache"].layers[i].keys[0, :, ia], b["cache"].layers[i].keys[0, :, ib])
                assert torch.equal(a["cache"].layers[i].values[0, :, ia], b["cache"].layers[i].values[0, :, ib])


def test_the_pseudo_questions_attention_is_the_layers_own_without_a_mask(setup):
    engine, tokens, prompt = setup
    with torch.inference_mode():
        memory = engine.stream_memory(tokens, prompt, torch.arange(tokens.N), window=None)
        question = engine._hermes_questions()["mid"]
        config = engine.lm.config
        for i in (0, LAYERS - 1):  # every layer reads the question's layer-0 embeddings, as released
            layer, cached = engine.lm.layers[i], memory["cache"].layers[i]
            start = int(prompt.position_ids[:, memory["rows"]].max()) + 1
            mine = engine._hermes_attention(i, cached.keys, start, question)
            hidden = layer.input_layernorm(question[None])
            rotary = engine.lm.rotary_emb(hidden, torch.arange(start, start + len(question)).expand(3, 1, -1))
            before, config._attn_implementation = config._attn_implementation, "eager"
            try:
                _, weights = layer.self_attn(hidden_states=hidden, position_embeddings=rotary, attention_mask=None,
                                             past_key_values=ReadCache({i: cached.keys}, {i: cached.values}, store=False))
            finally:
                config._attn_implementation = before
            theirs = weights[0].mean(0)[:, :cached.keys.shape[2]].mean(0)
            assert mine.shape == (cached.keys.shape[2],) and torch.allclose(mine, theirs.float(), atol=1e-6)


@pytest.mark.parametrize("n_local", [15000, 30])
def test_at_the_whole_budget_under_rekv_it_is_rekv_memory_of_every_token(setup, n_local):
    engine, tokens, prompt = setup
    with torch.inference_mode():
        mine = engine.hermes_rekv_memory(tokens, prompt, tokens.N, n_local=n_local, offload=False)
        theirs = engine.rekv_memory(tokens, prompt, torch.arange(tokens.N), n_local=n_local, offload=False)
        for i in range(LAYERS):
            assert torch.equal(mine["opening_k"][i], theirs["opening_k"][i])
            for a, b in zip(mine["blocks_k"][i] + mine["blocks_v"][i], theirs["blocks_k"][i] + theirs["blocks_v"][i]):
                assert torch.equal(a, b)
            assert torch.allclose(mine["reps"][i].float(), theirs["reps"][i].float(), atol=1e-6)
        assert mine["bounds"] == theirs["bounds"] and mine["positions"] == theirs["positions"]
        a = engine.rekv_answer(mine, prompt, topk=3, max_new_tokens=3)
        b = engine.rekv_answer(theirs, prompt, topk=3, max_new_tokens=3)
    assert a.token_ids == b.token_ids and a.prefix_len == b.prefix_len


def test_under_rekv_each_step_keeps_its_share_in_every_head_and_a_summary_in_the_long_term_layers(setup):
    engine, tokens, prompt = setup
    with torch.inference_mode():
        memory = engine.hermes_rekv_memory(tokens, prompt, 12, offload=False)  # 2 of a step's 6 visual tokens
        whole = engine.hermes_rekv_memory(tokens, prompt, tokens.N, offload=False)  # the first step as encoded
        out = engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=2)
    n_init, kept = 4, 5 + 2
    assert memory["bounds"] == [(n_init + s * kept, n_init + (s + 1) * kept) for s in range(T)]
    assert memory["keep"].shape == (LAYERS, KV, 12) and torch.equal(memory["keep"][:, 0], memory["keep"][:, 1])
    for i in range(LAYERS):
        assert all(block.shape == (1, KV, kept, 16) for block in memory["blocks_k"][i])
    first = memory["keep"][:, 0, :2]  # the first step's: kept tokens, or a summary standing as the newest it took in
    for i in range(LAYERS):
        stored, encoded = memory["blocks_v"][i][0], whole["blocks_v"][i][0]  # the first step sees only the opening
        long = hermes.layer_kind(i, LAYERS) == "long"
        real = kept - long  # a long-term layer: one kept visual token, then the summary of the other five at the end
        matched = (stored[0, 0, :real, None] == encoded[0, 0, None]).all(-1).nonzero()[:, 1].tolist()
        visual = [j for j in matched if 4 <= j < 10]
        assert len(matched) == real and len(visual) == 2 - long
        if long:
            gone = [j for j in range(4, 10) if j not in visual]
            assert torch.allclose(stored[0, :, -1], encoded[0, :, gone].mean(1), atol=1e-6)
            assert sorted(first[i].tolist()) == sorted([visual[0] - 4, max(gone) - 4])
    assert out.kept_tokens == 12 and out.timing["blocks"] == T


def test_a_step_never_reads_later_steps_under_rekv(setup):
    engine, tokens, prompt = setup
    feats = tokens.feats.clone()
    feats[-1] += 3.0  # the last step only
    changed = VisualTokens(feats=feats, grid=tokens.grid, times=tokens.times, duration=tokens.duration,
                           deepstack=tokens.deepstack)
    with torch.inference_mode():
        a = engine.hermes_rekv_memory(tokens, prompt, 12, offload=False)
        b = engine.hermes_rekv_memory(changed, prompt, 12, offload=False)
    for i in range(LAYERS):
        for s in range(T - 1):  # each step cut as soon as it is encoded: nothing later reaches it
            assert torch.equal(a["blocks_k"][i][s], b["blocks_k"][i][s]) and torch.equal(a["blocks_v"][i][s], b["blocks_v"][i][s])
    assert any(not torch.equal(a["blocks_k"][i][T - 1], b["blocks_k"][i][T - 1]) for i in range(LAYERS))


def test_the_variants_and_their_protocols():
    stream, rekv = Variant.parse("hermes@0.125"), Variant.parse("hermes_rekv@0.25")
    assert stream.hermes == "stream" and rekv.hermes == "rekv" and stream.selector is None and not stream.infinipot
    assert stream.ratio == 0.125 and not stream.oracle and not Variant.parse("dtd@0.125").hermes
    for bad in ("kv:window=2+hermes@0.125", "hermes@3t"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    with torch.inference_mode(), pytest.raises(ValueError):
        qwen3.Qwen3Engine.hermes_memory(types.SimpleNamespace(device="cpu", lm=None), types.SimpleNamespace(N=4), None, 0)
