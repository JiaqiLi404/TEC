import itertools

import pytest
import torch
import torch.nn.functional as F

from src.tec.models.base import VisualTokens
from src.tec.selection import SelectionContext, build_selector
from src.tec.selection.base import check_selection
from src.tec.selection.flashvid import apportion
from src.tec.selection.holitom import static_windows
from src.tec.selection.streaming import density_peaks

from _helpers import make_ctx
from test_flashvid import LAYERS, T, no_hooks, pruned_input, setup, with_saliency  # noqa: F401  (setup is a fixture)

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from src.tec.models.qwen3 import _causal  # noqa: E402


def holitom_code(feature_sim, tau, max_window_size=1024):
    """holitom/llava_arch.py ``select_static_windows`` (with ``get_pruned_static_count_vectorized``), line by line."""
    batch_size = feature_sim.shape[0] + 1
    similarity_matrix = torch.ones((batch_size, batch_size, feature_sim.shape[1]))
    for start in range(batch_size - 1):
        cum_similarity = torch.cumprod(feature_sim[start:] > tau, dim=0)
        similarity_matrix[start, start + 1:start + 1 + len(cum_similarity)] = cum_similarity
    window_lengths = (torch.arange(batch_size).unsqueeze(0) - torch.arange(batch_size).unsqueeze(1)).clamp(min=0)
    pruned_static_count = (similarity_matrix.sum(dim=-1) * window_lengths).float()
    dp = torch.zeros(batch_size)
    prev = torch.zeros(batch_size, dtype=torch.long)
    for i in range(batch_size):
        max_val = dp[i - 1] if i > 0 else 0
        best_j = i
        for window_size in range(2, min(i + 1, max_window_size) + 1):
            j = i - window_size
            current_val = (dp[j] if j >= 0 else 0) + pruned_static_count[j + 1, i]
            if current_val > max_val:
                max_val = current_val
                best_j = j + 1
        dp[i] = max_val
        prev[i] = best_j
    selected_frames = []
    i = batch_size - 1
    while i >= 0:
        selected_frames.append((prev[i].item(), i))
        i = prev[i].item() - 1
    return selected_frames[::-1], dp[-1].item()


def removed_by(segments, sims, tau):
    return sum(int((sims[s:e] > tau).all(0).sum()) * (e - s) for s, e in segments if e > s)


def test_static_windows_is_holitoms_code_and_removes_most():
    gen = torch.Generator().manual_seed(4)
    for trial in range(12):
        steps, places = 2 + trial % 6, 5
        sims = torch.rand(steps - 1, places, generator=gen)
        for tau in (0.2, 0.5, 0.8):
            for longest in (1024, 3):
                segments, removed = static_windows(sims, tau, longest)
                code, code_removed = holitom_code(sims, tau, longest)
                assert segments == code and removed == int(code_removed)
                assert removed == removed_by(segments, sims, tau)
                best = 0  # every segmentation into runs of at most ``longest`` steps
                for cuts in itertools.product((0, 1), repeat=steps - 1):
                    edges = [0] + [i + 1 for i, c in enumerate(cuts) if c] + [steps]
                    runs = [(a, b - 1) for a, b in zip(edges[:-1], edges[1:])]
                    if all(b - a + 1 <= longest for a, b in runs):
                        best = max(best, removed_by(runs, sims, tau))
                assert removed == best
    assert static_windows(torch.zeros(0, 4), 0.5) == ([(0, 0)], 0)  # one step


def still_and_moving(steps=3, still=3, moving=3, d=8, seed=7):
    """``still`` places that barely change over the steps, then ``moving`` places that change every step."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(still, d, generator=gen)
    feats = torch.cat([base[None] + 0.01 * torch.randn(steps, still, d, generator=gen),
                       torch.randn(steps, moving, d, generator=gen)], dim=1)
    places = still + moving
    tokens = VisualTokens(feats=feats, grid=(1, places), times=torch.arange(steps, dtype=torch.float64) + 0.5,
                          duration=float(steps), deepstack=[torch.randn(steps * places, d, generator=gen)],
                          saliency=torch.rand(steps, places, generator=gen))
    return SelectionContext(tokens=tokens, prompt=None)  # the vision side never reads the question


def test_holitom_static_tokens_are_beta_merged_segment_means_and_dynamic_ones_the_most_attended():
    ctx = still_and_moving()
    tokens = ctx.tokens
    feats, deep, saliency = tokens.feats, tokens.deepstack[0].reshape(3, 6, -1), tokens.saliency
    selection = build_selector("holitom:tau=0.9,layer=0").select(ctx, 6)  # without the inner step: the budget itself
    assert selection.late is None and selection.info["segments"] == 1 and selection.info["removed"] == 3 * 2
    assert apportion([3, 3, 3, 3], 6) == [2, 2, 1, 1]
    means, deep_means = feats[:, :3].mean(0), deep[:, :3].mean(0)
    centres, nearest = density_peaks(means, 2, 2)
    expected, features, deep_features = [], {}, {}
    for c, centre in enumerate(centres.tolist()):
        others = [i for i in range(3) if int(nearest[i]) == c and i != centre]
        mix = (lambda x: 0.6 * x[centre] + 0.4 * x[others].mean(0)) if others else (lambda x: x[centre])
        expected.append(centre)
        features[centre], deep_features[centre] = mix(means), mix(deep_means)
    for t, count in ((0, 2), (1, 1), (2, 1)):  # the dynamic places 3..5, the most attended of each step
        picked = (saliency[t, 3:].topk(count).indices + 3 + 6 * t).tolist()
        expected += picked
        for index in picked:
            features[index], deep_features[index] = feats.reshape(18, -1)[index], tokens.deepstack[0][index]
    assert selection.keep.tolist() == sorted(expected)
    for slot, index in enumerate(selection.keep.tolist()):
        assert torch.allclose(selection.feats[slot], features[index], atol=1e-6)
        assert torch.allclose(selection.deepstack[0][slot], deep_features[index], atol=1e-6)


def test_holitom_keeps_its_expanded_budget_exactly_and_deterministically():
    ctx = with_saliency(make_ctx(t=8, correlated=True))
    tokens = ctx.tokens
    expansion = 36 / (23 + 13 * 0.5)  # the layers read the budget on average
    for tau in (0.5, 0.9):
        for budget in (12, 30, 77, 130):
            selector = build_selector(f"holitom:tau={tau}")
            a, b = selector.select(ctx, budget), selector.select(ctx, budget)
            total = min(tokens.N, round(expansion * budget))
            left = tokens.N - a.info["removed"]  # what the segmentation leaves; all of it when it is less
            check_selection(a, tokens.N, min(total, left))
            assert torch.equal(a.keep, b.keep) and torch.equal(a.feats, b.feats)
            assert a.feats.shape == (len(a.keep), tokens.feats.shape[-1]) and len(a.deepstack[0]) == len(a.keep)
            assert a.late == (23, 0.5, "merge") and a.info["llm_kept"] == max(1, round(0.5 * len(a.keep)))
    with pytest.raises(ValueError):
        build_selector("holitom").select(make_ctx(t=2), 10)  # it needs the vision tower's attention


def test_holitom_a_still_video_is_one_segment_whose_tokens_all_stay_when_they_are_fewer_than_the_budget():
    ctx = still_and_moving(steps=5, still=4, moving=0)
    selection = build_selector("holitom:tau=0.9,layer=0").select(ctx, 10)
    assert selection.info["removed"] == 4 * 4 and selection.keep.tolist() == [0, 1, 2, 3]  # 4 left of 10 allowed
    assert torch.allclose(selection.feats, ctx.tokens.feats.mean(0), atol=1e-6)  # each its mean over the steps


def test_late_merge_folds_the_others_into_the_chosen_and_equals_holitoms_loop_then_cutting_them_out(setup):  # noqa: F811
    engine, tokens, prompt, keep, config = setup
    lm, layer, share = engine.lm, 2, 0.25
    embeds, positions, visual_rows = pruned_input(engine, tokens, prompt, keep)
    visual = visual_rows.nonzero(as_tuple=True)[0]
    count = round(share * len(visual))
    captured = []  # the choice: the eager attention weights of the last position in the layer before
    hook = lm.layers[layer - 1].self_attn.register_forward_hook(lambda module, args, output: captured.append(output[1]))
    config._attn_implementation = "eager"
    try:
        with torch.inference_mode():
            lm(inputs_embeds=embeds, position_ids=positions, use_cache=True)
    finally:
        config._attn_implementation = "sdpa"
        hook.remove()
    weights = captured[0][0, :, -1].float().mean(0)
    rows = visual[weights[visual].topk(count).indices].sort().values
    others = visual[~torch.isin(visual, rows)]
    with torch.inference_mode(), engine._late_pruning(prompt, keep, None, (layer, share, "merge")) as chosen:
        _, first, _ = engine._prefill(tokens, prompt, keep, None, None)
    assert torch.equal(chosen["kept"], rows) and torch.equal(chosen["hidden"], others)
    stay = ~visual_rows
    stay[rows] = True
    hidden, rotary = embeds, lm.rotary_emb(embeds, positions)
    with torch.inference_mode():
        for index, block in enumerate(lm.layers):
            if index == layer:  # holitom/modeling_qwen2.py: the loop over the others, then only the chosen go on
                states = hidden[0].clone()
                units = F.normalize(states, dim=-1)
                best = (units[others] @ units[rows].t()).argmax(1)
                for i, j in enumerate(others.tolist()):
                    target = int(rows[best[i]])
                    states[target] = (states[target] + states[j]) / 2
                hidden, positions = states[None][:, stay], positions[:, :, stay]
                rotary = (rotary[0][:, stay], rotary[1][:, stay])
            n = hidden.shape[1]
            hidden = block(hidden, attention_mask=_causal(0, n, hidden.dtype, "cpu"), position_ids=positions[0],
                           past_key_values=None, cache_position=torch.arange(n), position_embeddings=rotary)
        reference = torch.log_softmax(engine.model.lm_head(lm.norm(hidden[:, -1])).float(), dim=-1)[0]
    assert torch.allclose(first, reference, atol=1e-4)
    with torch.inference_mode(), engine._late_pruning(prompt, keep, None, (layer, share)):  # FlashVID's: no merging
        _, pruned, _ = engine._prefill(tokens, prompt, keep, None, None)
    assert not torch.allclose(first, pruned, atol=1e-4)
    assert no_hooks(engine)


def test_late_merge_of_every_token_kept_is_the_plain_run_and_needs_one_prefill_or_a_captured_rekv_memory(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    with torch.inference_mode():
        merged = engine.run(tokens, prompt, keep, max_new_tokens=4, late=(2, 1.0, "merge"))  # nothing to merge
        plain = engine.run(tokens, prompt, keep, max_new_tokens=4)
        assert merged.token_ids == plain.token_ids and merged.logprob == pytest.approx(plain.logprob, abs=1e-4)
        memory = engine.stream_memory(tokens, prompt, keep, None, feed="kept")
        with pytest.raises(NotImplementedError):
            engine.run(tokens, prompt, keep, max_new_tokens=4, memory=memory, late=(2, 0.5, "merge"))
        memory = engine.rekv_memory(tokens, prompt, keep)  # without the states the merge starts from
        with pytest.raises(ValueError):
            engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3, late=(2, 0.5, "merge"))
        with pytest.raises(ValueError):
            engine.rekv_answer(engine.rekv_memory(tokens, prompt, keep, capture=1), prompt, late=(2, 0.5, "merge"))
        with pytest.raises(ValueError):
            engine.run(tokens, prompt, keep, max_new_tokens=4, late=(2, 0.5, "fold"))
    assert no_hooks(engine) and LAYERS > 2


def test_rekv_memory_capture_keeps_the_hidden_states_entering_its_layer_and_nothing_else_changes(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    lm, layer = engine.lm, 2
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep, offload=False, capture=layer)
        plain = engine.rekv_memory(tokens, prompt, keep, offload=False)
        embeds, positions, _ = pruned_input(engine, tokens, prompt, keep)
        hidden, rotary, n = embeds, lm.rotary_emb(embeds, positions), embeds.shape[1]
        for block in lm.layers[:layer]:  # the opening, the stream and the question in one causal prefill
            hidden = block(hidden, attention_mask=_causal(0, n, hidden.dtype, "cpu"), position_ids=positions[0],
                           past_key_values=None, cache_position=torch.arange(n), position_embeddings=rotary)
    question = len(prompt.input_ids) - memory["end"]
    assert [len(h) for h in memory["hidden"]] == [b - a for a, b in memory["bounds"]]
    assert torch.allclose(torch.cat(memory["hidden"]), hidden[0, memory["n_init"]:n - question], atol=1e-5)
    assert plain["capture"] is None and plain["hidden"] == [] and memory["capture"] == layer
    for i in range(LAYERS):
        assert torch.equal(memory["reps"][i], plain["reps"][i])
        assert all(torch.equal(a, b) for a, b in zip(memory["blocks_k"][i], plain["blocks_k"][i]))
    for bad in ({"capture": 0}, {"capture": LAYERS}, {"capture": layer, "comp": (0, 2)}):
        with pytest.raises(ValueError):
            engine.rekv_memory(tokens, prompt, keep, **bad)


def test_rekv_merge_retrieving_every_block_is_the_merge_in_one_prefill(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    late = (2, 0.25, "merge")
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep, capture=late[0])
        theirs = engine.run(tokens, prompt, keep, max_new_tokens=3, late=late)
        mine = engine.rekv_answer(memory, prompt, topk=T, max_new_tokens=3, late=late)
        hiding = engine.rekv_answer(memory, prompt, topk=T, max_new_tokens=3, late=late[:2])  # FlashVID's step
        plain = engine.rekv_answer(memory, prompt, topk=T, max_new_tokens=3)
        alone = engine.run(tokens, prompt, keep, max_new_tokens=3)
    assert plain.token_ids == alone.token_ids and plain.token_logprobs == pytest.approx(alone.token_logprobs, abs=1e-4)
    assert mine.token_ids == theirs.token_ids and mine.token_logprobs == pytest.approx(theirs.token_logprobs, abs=1e-4)
    assert mine.token_logprobs != pytest.approx(hiding.token_logprobs, abs=1e-4)
    assert no_hooks(engine)


def test_rekv_merge_with_nothing_to_merge_encodes_the_upper_layers_as_they_were(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep, capture=2)
        every = engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3, late=(2, 1.0, "merge"))
        plain = engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=3)
    assert every.token_ids == plain.token_ids and every.token_logprobs == pytest.approx(plain.token_logprobs, abs=1e-4)


def test_rekv_refold_keeps_every_blocks_text_and_its_chosen_tokens_from_its_layer_on(setup):  # noqa: F811
    engine, tokens, prompt, keep, _ = setup
    layer, share, per_block = 2, 0.25, 5 + 4  # a block: the stamp text and two markers, the step's four kept tokens
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep, capture=layer, offload=False)
        ranks = torch.rand(memory["positions"] + 3, generator=torch.Generator().manual_seed(3))
        view = engine._rekv_refold(memory, prompt, ranks, layer, share)
        reference = engine.rekv_memory(tokens, prompt, keep, offload=False)
    visual = torch.tensor([b * per_block + 4 + j for b in range(T) for j in range(4)])  # the stream's visual rows
    count = round(share * len(visual))
    picked = visual[ranks[memory["n_init"] + visual].topk(count).indices]
    sizes = [5 + int(((picked >= b * per_block) & (picked < (b + 1) * per_block)).sum()) for b in range(T)]
    for i in range(LAYERS):
        if i < layer:  # the layers below as stored
            assert view["blocks_k"][i] is memory["blocks_k"][i] and view["reps"][i] is memory["reps"][i]
        else:
            assert [k.shape[-2] for k in view["blocks_k"][i]] == sizes == [v.shape[-2] for v in view["blocks_v"][i]]
            assert view["reps"][i].shape == memory["reps"][i].shape
            assert not torch.allclose(view["reps"][i], reference["reps"][i])
    assert memory["blocks_k"][layer][0].shape[-2] == per_block  # the memory itself unchanged
