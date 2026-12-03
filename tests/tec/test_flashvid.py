import dataclasses
import types

import pytest
import torch
import torch.nn.functional as F

from src.tec.models.base import Prompt, VisualTokens
from src.tec.selection import SelectionContext, build_selector
from src.tec.selection.base import check_selection
from src.tec.selection.flashvid import dyseg
from src.tec.selection.streaming import density_peaks

from _helpers import make_ctx

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

from src.tec.models.qwen3 import Qwen3Engine, _causal  # noqa: E402

VS, VE, VID, VOCAB, D, T, P, LAYERS = 997, 998, 999, 1000, 64, 6, 6, 4


def with_saliency(ctx, seed=5):
    gen = torch.Generator().manual_seed(seed)
    tokens = dataclasses.replace(ctx.tokens, saliency=torch.rand(ctx.tokens.T, ctx.tokens.P, generator=gen))
    return dataclasses.replace(ctx, tokens=tokens)


def test_dyseg_cuts_at_scene_changes_and_at_the_lowest_other_transitions_up_to_the_minimum():
    gen = torch.Generator().manual_seed(2)
    scenes = torch.randn(3, 16, generator=gen)
    frames = torch.cat([scenes[0].repeat(4, 1), scenes[1].repeat(3, 1), scenes[2].repeat(5, 1)])
    frames = frames + 0.01 * torch.randn(12, 16, generator=gen)
    assert dyseg(frames, 0.9, 1) == [(0, 4), (4, 7), (7, 12)]  # the two scene changes
    units = F.normalize(frames, dim=-1)
    others = (units[1:] * units[:-1]).sum(-1)
    others[[3, 6]] = 1.0
    extra = int(others.argmin()) + 1
    assert [start for start, _ in dyseg(frames, 0.9, 4)] == sorted([0, 4, 7, extra])  # one more cut, the lowest other
    assert dyseg(frames[:2], 0.9, 4) == [(0, 1), (1, 2)]  # at most one cut per transition


def test_flashvid_keeps_its_expanded_budget_exactly_with_merged_features_and_deterministically():
    ctx = with_saliency(make_ctx(t=8, correlated=True))
    tokens = ctx.tokens
    flat = tokens.feats.reshape(tokens.N, -1)
    for budget in (12, 30, 77, 160):
        selector = build_selector("flashvid")
        a, b = selector.select(ctx, budget), selector.select(ctx, budget)
        total = min(tokens.N, round(1.25 * budget))  # the vision side keeps 1.25 x the budget
        check_selection(a, tokens.N, total)
        assert torch.equal(a.keep, b.keep) and torch.equal(a.feats, b.feats)
        assert a.feats.shape == (total, tokens.feats.shape[-1])
        assert torch.equal(a.deepstack[0], tokens.deepstack[0][a.keep])  # DeepStack's features follow, unmerged
        assert a.late == (28, 0.1) and a.info["llm_kept"] == max(1, round(0.1 * total))
        if budget == 30:
            assert not torch.allclose(a.feats, flat[a.keep])  # trees and clusters are merged
        if budget == 160:
            assert torch.equal(a.feats, flat[a.keep])  # every token kept: nothing to merge
    with pytest.raises(ValueError):
        build_selector("flashvid").select(make_ctx(t=2), 10)  # it needs the vision tower's attention


def test_flashvid_selection_alone_is_the_attention_calibrated_max_min():
    ctx = with_saliency(make_ctx(t=1, rows=4, cols=5))
    units = F.normalize(ctx.tokens.feats[0].float(), dim=-1)
    distance = (1.0 - units @ units.t()) * ctx.tokens.saliency[0][None, :]  # every column scaled by its attention
    picked = [int(torch.topk(distance, 2, dim=0, largest=False).values[-1].argmax())]
    for _ in range(4):
        score = distance[picked].min(dim=0).values
        score[picked] = -1.0
        picked.append(int(score.argmax()))
    selection = build_selector("flashvid:alpha=1").select(ctx, 4)  # round(1.25 x 4) = 5 tokens, all by ADTS
    assert selection.keep.tolist() == sorted(picked)
    assert torch.equal(selection.feats, ctx.tokens.feats[0][selection.keep])  # ADTS keeps the tokens as they are


def test_flashvid_trees_are_the_means_of_their_tokens_and_centres_the_means_of_their_clusters():
    gen = torch.Generator().manual_seed(21)
    base = torch.randn(20, 16, generator=gen)
    feats = torch.stack([base, base + 0.01 * torch.randn(20, 16, generator=gen), base + 0.02 * torch.randn(20, 16, generator=gen)])
    tokens = VisualTokens(feats=feats, grid=(4, 5), times=torch.arange(3, dtype=torch.float64) + 0.5, duration=3.0,
                          saliency=torch.rand(3, 20, generator=gen))
    ctx = SelectionContext(tokens=tokens, prompt=None)  # the vision side never reads the question
    selection = build_selector("flashvid:alpha=0,segments=1,segment=-1").select(ctx, 8)  # merging only: 10 tokens
    trees = feats.mean(0)  # a still scene: every token linked to its own place, three steps per tree (not their sum / 2)
    centres, nearest = density_peaks(trees, 10, 7)  # the roots, all in the first step, clustered with k = min(10, 7)
    assert selection.keep.tolist() == centres.tolist()
    for c in range(10):
        assert torch.allclose(selection.feats[c], trees[nearest == c].mean(0), atol=1e-5)


class TinyTokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):  # ReKV's question alone
        return types.SimpleNamespace(input_ids=torch.tensor([[50, 51, 52]]))

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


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
                                                                      video_token_id=VID),
                                         lm_head=torch.nn.Linear(D, VOCAB, bias=False).eval())
    engine.lm, engine.embed, engine.device = lm, lm.embed_tokens, torch.device("cpu")
    engine.tokenizer = TinyTokenizer()
    engine.eos_ids = {VOCAB - 1}
    ids, owner = [1, 2, 3, 4], [-1] * 4
    for t in range(T):  # the stamp text, the markers, the visual tokens of every step
        ids += [10 + t, 20, 30 + t % 2, VS] + [VID] * P + [VE]
        owner += [t] * (P + 5)
    ids += [40, 41, 42]
    owner += [-1] * 3
    input_ids = torch.tensor(ids)
    prompt = Prompt(input_ids=input_ids, video_pos=(input_ids == VID).nonzero(as_tuple=True)[0],
                    position_ids=torch.arange(len(ids)).expand(3, -1).clone(), next_position=len(ids), query="q",
                    query_embeds=torch.zeros(1, D), step_of_pos=torch.tensor(owner))
    gen = torch.Generator().manual_seed(1)
    tokens = VisualTokens(feats=0.5 * torch.randn(T, P, D, generator=gen), grid=(2, 3),
                          times=torch.arange(T, dtype=torch.float64) + 0.5, duration=float(T))
    keep = torch.cat([torch.randperm(P, generator=gen)[:4].sort().values + t * P for t in range(T)])  # the vision side's 24
    return engine, tokens, prompt, keep, config


def pruned_input(engine, tokens, prompt, keep):
    """The pruned prompt as ``_prefill`` builds it: embeddings, positions, and which of its rows are visual."""
    is_video = torch.zeros(len(prompt.input_ids), dtype=torch.bool)
    is_video[prompt.video_pos] = True
    held = ~is_video
    held[prompt.video_pos[keep]] = True
    embeds = engine.embed(prompt.input_ids).clone()
    embeds[prompt.video_pos[keep]] = tokens.feats.reshape(tokens.N, -1)[keep]
    return embeds[held][None], prompt.position_ids[:, held][:, None], is_video[held]


def no_hooks(engine):
    return all(not block._forward_pre_hooks and not block.self_attn._forward_hooks for block in engine.lm.layers)


def test_run_without_late_computes_what_it_did(setup):
    """No ``late``: run() is the prefill (or the memory's continuation) and the greedy decoding, nothing else."""
    engine, tokens, prompt, keep, _ = setup
    with torch.inference_mode():
        out = engine.run(tokens, prompt, keep, max_new_tokens=4, draft=[5, 6])
        cache, first, length = engine._prefill(tokens, prompt, keep, None, None)
        assert (out.token_ids, out.logprob) == (lambda g: (g[0], float(sum(g[1]))))(
            engine._greedy(first, cache, length, prompt.next_position, 4, [5, 6]))
        memory = engine.stream_memory(tokens, prompt, keep, None, feed="kept")
        out = engine.run(tokens, prompt, keep, max_new_tokens=4, memory=memory)
        cache, first, length = engine._continue(memory, prompt, keep)
        assert (out.token_ids, out.logprob) == (lambda g: (g[0], float(sum(g[1]))))(
            engine._greedy(first, cache, length, prompt.next_position, 4, None))
        late = engine.run(tokens, prompt, keep, max_new_tokens=4, late=(2, 1.0))  # every kept token chosen: the same
        plain = engine.run(tokens, prompt, keep, max_new_tokens=4)
    assert late.token_ids == plain.token_ids and late.logprob == pytest.approx(plain.logprob, abs=1e-4)
    assert no_hooks(engine)


def test_late_pruning_keeps_what_the_last_position_attends_to_and_equals_cutting_the_rest_out(setup):
    engine, tokens, prompt, keep, config = setup
    lm, layer, share = engine.lm, 2, 0.25
    embeds, positions, visual_rows = pruned_input(engine, tokens, prompt, keep)
    visual = visual_rows.nonzero(as_tuple=True)[0]
    count = round(share * len(visual))
    captured = []  # the reference choice: the eager attention weights of the last position in the layer before
    hook = lm.layers[layer - 1].self_attn.register_forward_hook(lambda module, args, output: captured.append(output[1]))
    config._attn_implementation = "eager"
    try:  # with a cache, as the engine runs it (without one the positions' gaps would read as packed sequences)
        with torch.inference_mode():
            lm(inputs_embeds=embeds, position_ids=positions, use_cache=True)
    finally:
        config._attn_implementation = "sdpa"
        hook.remove()
    weights = captured[0][0, :, -1].float().mean(0)
    expected = visual[weights[visual].topk(count).indices].sort().values
    with torch.inference_mode(), engine._late_pruning(prompt, keep, None, (layer, share)) as chosen:
        _, first, _ = engine._prefill(tokens, prompt, keep, None, None)
    assert torch.equal(chosen["kept"], expected) and len(chosen["hidden"]) == len(visual) - count
    stay = ~visual_rows  # FlashVID's fastv_prune: the other visual rows cut out of the hidden states before the layer
    stay[expected] = True
    hidden, rotary = embeds, lm.rotary_emb(embeds, positions)
    with torch.inference_mode():
        for index, block in enumerate(lm.layers):
            if index == layer:
                hidden, positions = hidden[:, stay], positions[:, :, stay]
                rotary = (rotary[0][:, stay], rotary[1][:, stay])
            n = hidden.shape[1]
            hidden = block(hidden, attention_mask=_causal(0, n, hidden.dtype, "cpu"), position_ids=positions[0],
                           past_key_values=None, cache_position=torch.arange(n), position_embeddings=rotary)
        reference = torch.log_softmax(engine.model.lm_head(lm.norm(hidden[:, -1])).float(), dim=-1)[0]
    assert torch.allclose(first, reference, atol=1e-4)


def test_late_pruning_reads_only_the_kept_count_from_its_layer_on_and_leaves_the_layers_below(setup):
    engine, tokens, prompt, keep, _ = setup
    layer, share = 2, 0.25
    masks = {}
    spies = [block.self_attn.register_forward_pre_hook(
        lambda module, args, kwargs, i=i: masks.setdefault(i, []).append(kwargs["attention_mask"]), with_kwargs=True)
        for i, block in enumerate(engine.lm.layers)]
    try:
        with torch.inference_mode():
            plain, _, length = engine._prefill(tokens, prompt, keep, None, None)
            masks.clear()
            with engine._late_pruning(prompt, keep, None, (layer, share)) as chosen:
                cache, first, length = engine._prefill(tokens, prompt, keep, None, None)
                engine._greedy(first, cache, length, prompt.next_position, 3, [5, 6, 7])  # decoding, in draft blocks
    finally:
        for spy in spies:
            spy.remove()
    visual = pruned_input(engine, tokens, prompt, keep)[2].nonzero(as_tuple=True)[0]
    count = round(share * len(visual))
    passes = len(masks[0])
    assert passes >= 2  # the prefill and at least one decoding pass
    for i in range(LAYERS):
        assert len(masks[i]) == passes
        for mask in masks[i]:
            if i < layer:  # the model's own mask (or none)
                assert mask is None or mask.dtype == torch.bool
            else:  # every query reads exactly the kept count of visual tokens, the text all of it
                seen = mask[0, 0][:, visual] == 0
                assert torch.equal(seen.sum(1)[-1:], torch.tensor([count])) and bool((seen[-1] == torch.isin(visual, chosen["kept"])).all())
    for i in range(layer + 1):  # the layers below are untouched (the layer's own keys come from what enters it)
        assert torch.equal(cache.layers[i].keys[:, :, :length], plain.layers[i].keys[:, :, :length])
        assert torch.equal(cache.layers[i].values[:, :, :length], plain.layers[i].values[:, :, :length])
    assert not torch.equal(cache.layers[layer + 1].keys[:, :, :length], plain.layers[layer + 1].keys[:, :, :length])
    assert no_hooks(engine)
    with pytest.raises(ValueError):
        with engine._late_pruning(prompt, keep, None, (0, share)):
            pass


def reads(engine, call):
    seen = []

    def spy(block, args, kwargs, i):
        cache = kwargs["past_key_values"]
        seen.append((i, cache.length(i), cache.keys[i].clone()))

    spies = [block.register_forward_pre_hook(lambda module, args, kwargs, i=i: spy(module, args, kwargs, i), with_kwargs=True)
             for i, block in enumerate(engine.lm.layers)]
    try:
        with torch.inference_mode():
            return call(), seen
    finally:
        for hook in spies:
            hook.remove()


def test_rekv_answer_without_late_computes_what_it_did(setup):
    engine, tokens, prompt, keep, _ = setup
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep)
    plain, seen = reads(engine, lambda: engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3))
    every, seen_every = reads(engine, lambda: engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3, late=(2, 1.0)))
    assert plain.token_ids == every.token_ids and plain.logprob == every.logprob  # every retrieved token chosen: the same
    assert [(i, n) for i, n, _ in seen] == [(i, n) for i, n, _ in seen_every]
    block = 5 + 4  # a block: the stamp text and the two markers, then the step's four kept visual tokens
    assert [n for _, n, _ in seen[:2 * LAYERS]] == [4 + 3 * block] * (2 * LAYERS)  # ReKV's: the opening and 3 blocks


def test_rekv_answer_with_late_reads_the_kept_share_of_its_retrieved_visual_tokens_from_its_layer_on(setup):
    engine, tokens, prompt, keep, _ = setup
    layer, share = 2, 0.5
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep)
    _, seen = reads(engine, lambda: engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3))
    _, seen_late = reads(engine, lambda: engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3, late=(layer, share)))
    assert len(seen) == len(seen_late) == 4 * LAYERS  # the question alone, the rest of the prompt, two answer tokens
    visual = 3 * 4  # the three retrieved blocks' visual tokens
    for call, ((i, n, keys), (j, m, keys_late)) in enumerate(zip(seen, seen_late)):
        assert i == j
        if call < LAYERS or i < layer:  # the retrieval pass, and the layers below: as without the step
            assert n == m and torch.equal(keys[:, :, :n], keys_late[:, :, :m])
        else:  # the opening and the blocks' text all read, of the visual tokens only the kept share
            assert m == n - (visual - round(share * visual))
