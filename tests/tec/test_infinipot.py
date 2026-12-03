import types

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

import src.tec.models.qwen3 as qwen3  # noqa: E402
from src.tec.models.base import Prompt, VisualTokens  # noqa: E402
from src.tec.models.infinipot import block_steps, compress, compress_step, tar_scores  # noqa: E402
from src.tec.models.rekv import WindowCache  # noqa: E402

VS, VE, VID, EOS, VOCAB, D, T, P, LAYERS, KV = 997, 998, 999, 996, 1000, 64, 6, 6, 4, 2


def released(key_states, value_states, token_per_frame, compress_frame_num, tar_ratio=0.5, query_ratio=0.25):
    num_heads, total_length = key_states.shape[1], key_states.shape[2]
    current_frame_num = total_length // token_per_frame
    attn_budget = round((1 - tar_ratio) * compress_frame_num * token_per_frame)
    tar_budget = compress_frame_num * token_per_frame - attn_budget
    query_frame = int(current_frame_num * query_ratio)
    query_length = int(query_frame * token_per_frame)
    query_frame_emb = key_states[:, :, -query_length:, :]
    query_emb_norm = query_frame_emb / (query_frame_emb.norm(dim=-1, keepdim=True) + 1e-9)
    key_frame_emb = key_states[:, :, :-query_length, :]
    key_emb_norm = key_frame_emb / (key_frame_emb.norm(dim=-1, keepdim=True) + 1e-9)
    query_reshaped = query_emb_norm.reshape(1, num_heads, query_frame, token_per_frame, query_emb_norm.shape[-1])
    key_reshaped = key_emb_norm.reshape(1, num_heads, -1, token_per_frame, key_emb_norm.shape[-1])
    key_score = -(query_reshaped.unsqueeze(3) * key_reshaped.unsqueeze(2)).sum(dim=-1).mean(dim=2).reshape(1, num_heads, -1)
    recent_indices = torch.arange(total_length - query_length, total_length).unsqueeze(0).expand(num_heads, -1)
    selected_indices = key_score.topk(tar_budget - query_length, dim=-1).indices.squeeze(0)
    tar_indices, _ = torch.cat([selected_indices, recent_indices], dim=-1).sort(dim=-1)
    val_norm_score = value_states.norm(dim=-1)[0, :, :]
    head_indices = torch.arange(num_heads).unsqueeze(1).expand(-1, tar_indices.size(1))
    val_norm_score[head_indices, tar_indices] = val_norm_score.max() + 1
    all_indices, _ = val_norm_score.topk(compress_frame_num * token_per_frame, dim=-1).indices.sort(dim=-1)
    return all_indices


def test_a_block_is_a_third_of_the_budget_in_whole_steps():
    assert block_steps(24 * 140, 140) == 8  # the released 24 frames kept, 8 added per block
    assert block_steps(237, 120) == 1 and block_steps(752, 120) == 2 and block_steps(2282, 112) == 7
    assert block_steps(10, 120) == 1  # at least one step


@pytest.mark.parametrize("frames, per_frame, kept", [(8, 6, 6), (12, 4, 9)])
def test_compress_keeps_what_the_released_code_keeps_on_whole_frames(frames, per_frame, kept):
    gen = torch.Generator().manual_seed(frames)
    n = frames * per_frame
    keys, values = torch.randn(1, 2, n, 16, generator=gen), torch.randn(1, 2, n, 16, generator=gen)
    index = torch.arange(n).expand(2, -1)
    chosen, case = compress(keys[0], values[0], index, per_frame, kept * per_frame)
    assert case == 0 and torch.equal(chosen, released(keys, values, per_frame, kept))


def test_the_recent_steps_come_first_where_the_release_breaks():
    gen = torch.Generator().manual_seed(3)
    keys, values = torch.randn(2, 18, 16, generator=gen), torch.randn(2, 18, 16, generator=gen)  # 3 steps of 6 tokens
    index = torch.arange(18).expand(2, -1)
    van = values.norm(dim=-1)
    chosen, case = compress(keys, values, index, 6, 8)
    expected = torch.cat([van[:, :12].topk(2, dim=1).indices, torch.arange(12, 18).expand(2, -1)], dim=1).sort(dim=1).values
    assert case == 1 and torch.equal(chosen, expected)
    # the newest step above the budget itself: its tokens with the largest value norm
    chosen, case = compress(keys, values, index, 6, 4)
    assert case == 2 and torch.equal(chosen, (van[:, 12:].topk(4, dim=1).indices + 12).sort(dim=1).values)


def test_tar_averages_over_the_recent_tokens_left_at_each_place():
    places = [list(range(14)) + [14, 16, 17], [i for i in range(14) if i != 6] + [14, 15, 16, 17]]
    index = torch.tensor(places)
    gen = torch.Generator().manual_seed(4)
    keys, values = torch.randn(2, 17, 16, generator=gen), torch.randn(2, 17, 16, generator=gen)
    recent = index // 2 >= 7
    scores = tar_scores(keys, index % 2, recent, 2)
    units = torch.nn.functional.normalize(keys, dim=-1)
    for h in range(2):
        for i in (~recent[h]).nonzero().flatten().tolist():
            peers = (recent[h] & (index[h] % 2 == index[h, i] % 2)).nonzero().flatten()
            assert torch.allclose(scores[h, i], -(units[h, peers] @ units[h, i]).mean(), atol=1e-6)
    chosen, case = compress(keys, values, index, 2, 8)  # TaR's share 4: head 0 holds 3 recent tokens and adds 1, head 1 holds 4
    best = scores[0].masked_fill(recent[0], -float("inf")).argmax()
    assert case == 0 and all(set(recent[h].nonzero().flatten().tolist()) <= set(chosen[h].tolist()) for h in range(2))
    assert int(best) in chosen[0].tolist()


class TinyTokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):  # ReKV's question alone
        return types.SimpleNamespace(input_ids=torch.tensor([[50, 51, 52]]))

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


def video_end(prompt):
    return int(prompt.input_ids.shape[0]) - 2  # the two question tokens follow the video part


def test_the_question_reads_every_text_position_and_the_budget_in_every_layer_and_head(setup):
    engine, tokens, prompt = setup
    end = video_end(prompt)
    text = [i for i in range(end) if int(prompt.input_ids[i]) != VID]
    with torch.inference_mode():
        memory = engine.infinipot_memory(tokens, prompt, 9)
        rows, keep, info = memory["rows"], memory["keep"], memory["info"]
        assert rows.shape == (LAYERS, KV, len(text) + 9) and keep.shape == (LAYERS, KV, 9)
        assert info["block"] == 1 and info["compressions"] == T - 1 and info["recent_over_tar"] == T - 1
        assert info["recent_over_budget"] == 0
        for i in range(LAYERS):
            assert memory["cache"].layers[i].keys.shape == (1, KV, len(text) + 9, 16)
            for h in range(KV):
                held = rows[i, h].tolist()
                assert held == sorted(held) and set(text) <= set(held) and len(held) - len(text) == 9
                assert torch.equal(prompt.video_pos[keep[i, h]], rows[i, h][prompt.input_ids[rows[i, h]] == VID])
        out = engine.run(tokens, prompt, keep, memory=memory, max_new_tokens=2)
        assert out.prefix_len == len(text) + 9 + 2 and out.kept_tokens == 9
        with pytest.raises(ValueError):  # a memory of infinipot_memory is read with its own per-head keep
            engine.run(tokens, prompt, keep[0, 0], memory=memory, max_new_tokens=2)


def test_a_step_never_reads_later_steps(setup):
    engine, tokens, prompt = setup
    feats, deep = tokens.feats.clone(), [layer.clone() for layer in tokens.deepstack]
    feats[-1] += 3.0  # the last step only; blocks of 2 steps, so step 4 shares its block with it
    deep[0][-P:] += 3.0
    changed = VisualTokens(feats=feats, grid=tokens.grid, times=tokens.times, duration=tokens.duration, deepstack=deep)
    owner = prompt.step_of_pos
    with torch.inference_mode():
        a = engine.infinipot_memory(tokens, prompt, 9, block=2)
        b = engine.infinipot_memory(changed, prompt, 9, block=2)
    differs = False
    for i in range(LAYERS):
        for h in range(KV):
            ra, rb = a["rows"][i, h], b["rows"][i, h]
            for kind in ("keys", "values"):
                ca, cb = getattr(a["cache"].layers[i], kind)[0, h], getattr(b["cache"].layers[i], kind)[0, h]
                for position in set(ra.tolist()) & set(rb.tolist()):
                    same = torch.equal(ca[ra.tolist().index(position)], cb[rb.tolist().index(position)])
                    if int(owner[position]) < T - 1:
                        assert same, (i, h, kind, position)
                    differs |= not same
    assert differs  # the last step's own positions did change


def test_every_layer_and_key_value_head_keeps_its_own_visual_tokens(setup):
    engine, tokens, prompt = setup
    with torch.inference_mode():
        keep = engine.infinipot_memory(tokens, prompt, 9)["keep"]
    assert any(not torch.equal(keep[i, 0], keep[i, 1]) for i in range(LAYERS))
    assert any(not torch.equal(keep[0], keep[i]) for i in range(1, LAYERS))


def test_nothing_is_cut_while_the_cache_holds_no_more_than_the_budget(setup):
    engine, tokens, prompt = setup
    seen = []
    with torch.inference_mode():
        memory = engine.infinipot_memory(tokens, prompt, 20, block=1, on_step=lambda step, s, n: seen.append((step, n)))
    assert seen == [(0, 15), (1, 26), (2, 37), (3, 48), (4, 55), (5, 60)] and memory["info"]["compressions"] == 3
    assert memory["info"]["recent_over_tar"] == 0  # the newest step (6) within TaR's share (10)
    every = torch.arange(tokens.N)
    with torch.inference_mode():
        whole = engine.infinipot_memory(tokens, prompt, tokens.N, block=1)
        full = engine.stream_memory(tokens, prompt, every, window=None)  # every token, nothing ever leaves
        assert whole["info"]["compressions"] == 0 and torch.equal(whole["rows"], full["rows"].expand(LAYERS, KV, -1))
        for mine, theirs in zip(whole["cache"].layers, full["cache"].layers):
            assert torch.equal(mine.keys, theirs.keys) and torch.equal(mine.values, theirs.values)
        a = engine.run(tokens, prompt, whole["keep"], memory=whole, max_new_tokens=3)
        b = engine.run(tokens, prompt, every, memory=full, max_new_tokens=3)
    assert a.token_ids == b.token_ids and a.token_logprobs == b.token_logprobs and a.prefix_len == b.prefix_len


def test_a_one_dimensional_keep_with_a_one_dimensional_memory_computes_what_it_did(setup):
    engine, tokens, prompt = setup
    keep = torch.cat([torch.tensor([1, 4]) + t * P for t in range(T)])
    end = video_end(prompt)
    with torch.inference_mode():
        out = engine.run(tokens, prompt, keep, memory=engine.stream_memory(tokens, prompt, keep, window=0), max_new_tokens=3)
        memory = engine.stream_memory(tokens, prompt, keep, window=0)
        held = len(memory["rows"])
        cache = memory["cache"]
        cache.crop(held)
        prefix_len = held + int(prompt.input_ids.shape[0]) - end
        state = engine.lm(inputs_embeds=engine.embed(prompt.input_ids[end:])[None],
                          position_ids=prompt.position_ids[:, None, end:], past_key_values=cache, use_cache=True,
                          cache_position=torch.arange(held, prefix_len))
        logp = torch.log_softmax(engine.model.lm_head(state.last_hidden_state[:, -1]).float(), dim=-1)[0]
        generated, values = [], []
        while len(generated) < 3:
            token = int(logp.argmax())
            generated.append(token)
            values.append(float(logp[token]))
            if token == EOS:
                break
            step = len(generated) - 1
            state = engine.lm(inputs_embeds=engine.embed(torch.tensor([[token]])),
                              position_ids=torch.full((3, 1, 1), prompt.next_position + step), past_key_values=cache,
                              use_cache=True, cache_position=torch.arange(prefix_len + step, prefix_len + step + 1))
            logp = torch.log_softmax(engine.model.lm_head(state.last_hidden_state[0]).float(), dim=-1)[0]
    assert out.token_ids == generated and out.token_logprobs == values
    assert out.prefix_len == prefix_len and out.kept_tokens == len(keep)


def test_tar_scores_the_keys_before_the_rotary_embedding(setup, monkeypatch):
    engine, tokens, prompt = setup
    calls = []

    def recorded(keys, values, index, per_step, budget):
        chosen, case = compress(keys, values, index, per_step, budget)
        calls.append((keys, index, chosen))
        return chosen, case

    monkeypatch.setattr(qwen3, "compress", recorded)
    with torch.inference_mode():
        memory = engine.infinipot_memory(tokens, prompt, 9, block=1)
        for i, (keys, index, chosen) in enumerate(calls[-LAYERS:]):  # the last compression, layer by layer
            for h in range(KV):
                positions = prompt.video_pos[index[h, chosen[h]]]
                cos, sin = engine.lm.rotary_emb(keys, prompt.position_ids[:, None, positions])
                plain = keys[h, chosen[h]][None, None]
                rotated = modeling.apply_rotary_pos_emb(plain, plain, cos, sin)[1][0, 0]
                rows = memory["rows"][i, h].tolist()
                cached = memory["cache"].layers[i].keys[0, h, [rows.index(int(p)) for p in positions]]
                assert torch.allclose(rotated, cached, atol=1e-5) and not torch.allclose(plain[0, 0], cached, atol=1e-3)


def test_a_step_keeps_tars_share_least_like_the_next_step_and_fills_by_value_norm():
    gen = torch.Generator().manual_seed(5)
    keys, values, later = (torch.randn(2, 6, 16, generator=gen) for _ in range(3))
    places = torch.arange(6)
    order = torch.tensor([3, 0, 5, 1, 4, 2])  # the next step's tokens in another order: matched by place, not by index
    chosen = compress_step(keys, values, places, 4, 6, later[:, order], places[order])
    tar = -(torch.nn.functional.normalize(keys, dim=-1) * torch.nn.functional.normalize(later, dim=-1)).sum(-1)
    van = values.norm(dim=-1)
    for h in range(2):
        share = tar[h].topk(2).indices  # TaR's share of 4: 4 - round(2.0)
        rest = van[h].clone()
        rest[share] = -1.0
        assert torch.equal(chosen[h], torch.cat([share, rest.topk(2).indices]).sort().values)
    assert torch.equal(compress_step(keys, values, places, 4, 6), van.topk(4, dim=1).indices.sort(dim=1).values)  # the last
    assert torch.equal(compress_step(keys, values, places, 6, 6, later, places), torch.arange(6).expand(2, -1))
    assert compress_step(keys, values, places, 0, 6, later, places).shape == (2, 0)
    with pytest.raises(ValueError):
        compress_step(keys, values, places, 7, 6)


@pytest.mark.parametrize("n_local", [15000, 30])
def test_at_the_whole_budget_it_is_rekv_memory_of_every_token(setup, n_local):
    engine, tokens, prompt = setup
    with torch.inference_mode():
        mine = engine.infinipot_rekv_memory(tokens, prompt, tokens.N, n_local=n_local, offload=False)
        theirs = engine.rekv_memory(tokens, prompt, torch.arange(tokens.N), n_local=n_local, offload=False)
        for i in range(LAYERS):
            assert torch.equal(mine["opening_k"][i], theirs["opening_k"][i])
            assert torch.equal(mine["opening_v"][i], theirs["opening_v"][i])
            assert len(mine["blocks_k"][i]) == len(mine["blocks_v"][i]) == T
            for a, b in zip(mine["blocks_k"][i] + mine["blocks_v"][i], theirs["blocks_k"][i] + theirs["blocks_v"][i]):
                assert torch.equal(a, b)
            assert torch.equal(mine["reps"][i], theirs["reps"][i])
        assert mine["bounds"] == theirs["bounds"] and mine["positions"] == theirs["positions"]
        assert torch.equal(mine["keep"], torch.arange(tokens.N).expand(LAYERS, KV, -1))
        a = engine.rekv_answer(mine, prompt, topk=3, max_new_tokens=3)
        b = engine.rekv_answer(theirs, prompt, topk=3, max_new_tokens=3)
    assert a.token_ids == b.token_ids and a.token_logprobs == b.token_logprobs and a.prefix_len == b.prefix_len
    assert a.kept_tokens == b.kept_tokens == tokens.N


@pytest.mark.parametrize("n_local", [15000, 30])
def test_each_step_is_read_whole_by_the_next_then_stored_cut_back_in_every_head(setup, monkeypatch, n_local):
    engine, tokens, prompt = setup
    begun, wholes = [], {}

    class Recording(WindowCache):
        def begin(self, past, stay=None):
            super().begin(past, stay)
            begun.append(int(past))

        def update(self, key, value, layer_idx, cache_kwargs=None):
            keys, values = super().update(key, value, layer_idx, cache_kwargs)
            if self.past >= self.n_init:  # a step: its keys and values whole, and how many keys it read
                wholes.setdefault(len(begun) - 2, {})[layer_idx] = (key, value, int(keys.shape[-2]))
            return keys, values

    monkeypatch.setattr(qwen3, "WindowCache", Recording)
    with torch.inference_mode():
        memory = engine.infinipot_rekv_memory(tokens, prompt, 12, n_local=n_local, offload=False)
    n_init, whole, kept = 4, P + 5, 5 + 2  # a step: 5 text positions and 6 visual tokens, cut back to 2 (12 over 6 steps)
    # before step s the stream holds the opening, the steps before s-1 cut back, and step s-1 whole
    assert begun == [0] + [n_init + max(s - 1, 0) * kept + (whole if s else 0) for s in range(T)]
    text, seen = torch.tensor([0, 1, 2, 3, 10]), torch.arange(4, 10)  # a step's rows: stamp, start marker, visual, end marker
    for i in range(LAYERS):
        assert len(memory["blocks_k"][i]) == T and memory["reps"][i].shape == (T, KV, 16)
        for s in range(T):
            key, value, read = wholes[s][i]
            past = begun[s + 1]
            assert read == n_init + past - max(n_init, past - n_local + 1) + whole  # ReKV's window over what is held
            chosen = memory["keep"][i][:, 2 * s: 2 * s + 2] - s * P  # each head's two visual tokens of step s
            rows = torch.cat([text.expand(KV, -1), seen[chosen]], dim=1).sort(dim=1).values
            for h in range(KV):
                assert torch.equal(memory["blocks_k"][i][s][0, h], key[0, h, rows[h]])
                assert torch.equal(memory["blocks_v"][i][s][0, h], value[0, h, rows[h]])
    assert memory["bounds"] == [(n_init + s * kept, n_init + (s + 1) * kept) for s in range(T)]
    assert memory["positions"] == n_init + T * kept and memory["keep"].shape == (LAYERS, KV, 12)
    assert any(not torch.equal(memory["keep"][i, 0], memory["keep"][i, 1]) for i in range(LAYERS))  # each head its own


def test_tar_and_the_block_representatives_read_the_keys_before_the_rotary_embedding(setup, monkeypatch):
    engine, tokens, prompt = setup
    calls, plain = [], []

    def recorded(keys, values, places, quota, per_step, following=None, following_places=None):
        chosen = compress_step(keys, values, places, quota, per_step, following, following_places)
        calls.append((keys, following, chosen))
        return chosen

    monkeypatch.setattr(qwen3, "compress_step", recorded)
    hooks = [layer.self_attn.k_norm.register_forward_hook(lambda module, args, output: plain.append(output[0].clone()))
             for layer in engine.lm.layers]
    try:
        with torch.inference_mode():
            memory = engine.infinipot_rekv_memory(tokens, prompt, 12, offload=False)
    finally:
        for hook in hooks:
            hook.remove()
    plain = [plain[b * LAYERS:(b + 1) * LAYERS] for b in range(T + 1)]  # per block (the opening first), per layer
    for s in range(T):
        for i in range(LAYERS):
            keys, following, chosen = calls[s * LAYERS + i]
            assert torch.equal(keys, plain[s + 1][i][4:10].transpose(0, 1))  # the step's visual tokens
            if s + 1 < T:  # against the next step's; the last step by the value norm alone
                assert torch.equal(following, plain[s + 2][i][4:10].transpose(0, 1))
            else:
                assert following is None
            rows = torch.cat([torch.tensor([0, 1, 2, 3, 10]).expand(KV, -1), chosen + 4], dim=1).sort(dim=1).values
            mean = torch.stack([plain[s + 1][i][rows[h], h].float().mean(0) for h in range(KV)])
            assert torch.allclose(memory["reps"][i][s].float(), mean, atol=1e-6)


def test_a_step_never_reads_later_steps_under_rekv(setup):
    engine, tokens, prompt = setup
    feats, deep = tokens.feats.clone(), [layer.clone() for layer in tokens.deepstack]
    feats[-1] += 3.0  # the last step only
    deep[0][-P:] += 3.0
    changed = VisualTokens(feats=feats, grid=tokens.grid, times=tokens.times, duration=tokens.duration, deepstack=deep)
    with torch.inference_mode():
        a = engine.infinipot_rekv_memory(tokens, prompt, 12, offload=False)
        b = engine.infinipot_rekv_memory(changed, prompt, 12, offload=False)
    text = [0, 1, 2, 3, 6]  # in a stored block: the stamp text and the start marker, two visual tokens, the end marker
    for i in range(LAYERS):
        for s in range(T - 2):  # cut back against steps the change did not touch
            assert torch.equal(a["blocks_k"][i][s], b["blocks_k"][i][s]) and torch.equal(a["blocks_v"][i][s], b["blocks_v"][i][s])
        # step T-2 was cut back against the changed step (its visual tokens may differ), but computed before it
        assert torch.equal(a["blocks_k"][i][T - 2][:, :, text], b["blocks_k"][i][T - 2][:, :, text])
    assert any(not torch.equal(a["blocks_k"][i][T - 1], b["blocks_k"][i][T - 1]) for i in range(LAYERS))


def test_the_question_retrieves_blocks_cut_back_to_the_steps_share(setup):
    engine, tokens, prompt = setup
    with torch.inference_mode():
        memory = engine.infinipot_rekv_memory(tokens, prompt, 12)
        out = engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=2)
        again = engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=2)  # the memory is left as it was
        with pytest.raises(ValueError):  # FlashVID's late step ranks visual rows every head shares
            engine.rekv_answer(memory, prompt, topk=3, max_new_tokens=2, late=(2, 0.5))
        for bad in ({"budget": 0}, {"budget": tokens.N + 1}, {"budget": 12, "n_local": P + 5}):
            with pytest.raises(ValueError):
                engine.infinipot_rekv_memory(tokens, prompt, **bad)
    assert out.prefix_len - (len(out.token_ids) - 1) == 4 + 3 * 7 + 2 and out.kept_tokens == 12
    assert out.timing["blocks"] == T and out.timing["read_blocks"] >= 3
    assert out.token_ids == again.token_ids and out.token_logprobs == again.token_logprobs
