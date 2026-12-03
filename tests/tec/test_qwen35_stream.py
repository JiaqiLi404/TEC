import json
import types
from unittest.mock import patch

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402

from src.tec.models.base import Prompt, VisualTokens, readers_mask  # noqa: E402
from src.tec.models.qwen3 import Qwen3Engine, engine_class  # noqa: E402
from src.tec.models.qwen35 import Qwen35Engine  # noqa: E402

VS, VE, VID, VOCAB, D, T, P = 997, 998, 999, 1000, 64, 5, 6
KINDS = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]


@pytest.fixture(scope="module")
def setup():
    config = Qwen3_5TextConfig(vocab_size=VOCAB, hidden_size=D, intermediate_size=128, num_hidden_layers=len(KINDS),
                               num_attention_heads=4, num_key_value_heads=2, head_dim=32, layer_types=KINDS,
                               linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2,
                               linear_num_value_heads=4, linear_value_head_dim=16, max_position_embeddings=4096,
                               rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                                "mrope_section": [2, 1, 1], "mrope_interleaved": True})
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    with patch.object(modeling, "FusedRMSNormGated", None):
        lm = modeling.Qwen3_5TextModel(config).eval()
    for layer in lm.layers:  # the linear-attention kernels' CPU path
        if layer.layer_type == "linear_attention":
            layer.linear_attn.chunk_gated_delta_rule = modeling.torch_chunk_gated_delta_rule
            layer.linear_attn.recurrent_gated_delta_rule = modeling.torch_recurrent_gated_delta_rule
            layer.linear_attn.causal_conv1d_fn = None
            layer.linear_attn.causal_conv1d_update = modeling.torch_causal_conv1d_update
    engine = Qwen35Engine.__new__(Qwen35Engine)
    engine.model = types.SimpleNamespace(lm_head=torch.nn.Linear(D, VOCAB, bias=False), config=types.SimpleNamespace(
        vision_start_token_id=VS, vision_end_token_id=VE, video_token_id=VID))
    engine.lm, engine.embed, engine.device, engine.eos_ids = lm, lm.embed_tokens, torch.device("cpu"), {VOCAB - 1}
    engine.linear = [kind == "linear_attention" for kind in KINDS]
    ids, owner = [1, 2, 3, 4], [-1] * 4
    for t in range(T):  # the stamp text, the markers, the visual tokens of every step
        ids += [10 + t, 20, 30 + t % 2, VS] + [VID] * P + [VE]
        owner += [t] * (P + 5)
    ids += [40, 41, 42, 43, 44]
    owner += [-1] * 5
    input_ids = torch.tensor(ids)
    prompt = Prompt(input_ids=input_ids, video_pos=(input_ids == VID).nonzero(as_tuple=True)[0],
                    position_ids=torch.arange(len(ids)).expand(3, -1).clone(), next_position=len(ids), query="q",
                    query_embeds=torch.zeros(1, D), step_of_pos=torch.tensor(owner))
    gen = torch.Generator().manual_seed(1)
    tokens = VisualTokens(feats=0.5 * torch.randn(T, P, D, generator=gen), grid=(2, 3),
                          times=torch.arange(T, dtype=torch.float64) + 0.5, duration=float(T))
    keep = torch.cat([torch.randperm(P, generator=gen)[:2].sort().values + t * P for t in range(T)])
    return engine, tokens, prompt, keep


def first_answer(engine, tokens, prompt, keep, **options):
    memory = engine.stream_memory(tokens, prompt, keep, **options)
    return memory, engine._continue(memory, prompt, keep)[1]


def test_the_pruned_stream_is_the_pruned_prefill(setup):
    engine, tokens, prompt, keep = setup
    with torch.inference_mode():
        _, streamed = first_answer(engine, tokens, prompt, keep, feed="kept")
        prefilled = engine._prefill(tokens, prompt, keep, None, None)[1]
    assert torch.allclose(streamed, prefilled, atol=1e-4)


def test_the_compensation_with_nothing_pruned_is_the_full_prefill(setup):
    engine, tokens, prompt, _ = setup
    every = torch.arange(tokens.N)
    with torch.inference_mode():
        full = engine._prefill(tokens, prompt, every, None, None)[1]
        for comp, readers, window in (((0, 8), "text", 2), ((2, 6), "all", None), ((1, 4), "text", 0), ((0, 8), "stamps", 2)):
            _, streamed = first_answer(engine, tokens, prompt, every, window=window, comp=comp, readers=readers)
            assert torch.allclose(streamed, full, atol=1e-4), (comp, readers, window)


def test_the_kept_tokens_never_read_the_pruned_ones_the_timestamps_do(setup):
    engine, tokens, prompt, keep = setup
    pruned = torch.ones(tokens.N, dtype=torch.bool)
    pruned[keep] = False
    pruned[P:] = False  # only the first step's pruned tokens change
    changed = VisualTokens(feats=(tokens.feats.reshape(tokens.N, -1) + 3.0 * pruned[:, None]).reshape(tokens.feats.shape),
                           grid=tokens.grid, times=tokens.times, duration=tokens.duration)
    kept_first = prompt.video_pos[keep[keep < P]]
    marker_first = (prompt.input_ids == VE).nonzero(as_tuple=True)[0][:1]
    text = (prompt.input_ids != VS) & (prompt.input_ids != VE) & (prompt.input_ids != VID)
    stamps_next = (text & (prompt.step_of_pos == 1)).nonzero(as_tuple=True)[0]  # the next step's timestamp tokens
    full_layers = [i for i, kind in enumerate(KINDS) if kind == "full_attention"]
    with torch.inference_mode():
        for readers, kept_same, marker_same in (("text", True, False), ("stamps", True, True), ("all", False, False)):
            a = engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, 8), readers=readers)
            b = engine.stream_memory(changed, prompt, keep, window=2, comp=(0, 8), readers=readers)
            at = lambda memory, places: torch.searchsorted(memory["rows"], places)  # noqa: E731
            for i in full_layers:
                ka, kb = a["cache"].layers[i].keys, b["cache"].layers[i].keys
                same = torch.equal(ka[:, :, at(a, kept_first)], kb[:, :, at(b, kept_first)])
                assert same == kept_same, (readers, i)
                same = torch.equal(ka[:, :, at(a, marker_first)], kb[:, :, at(b, marker_first)])
                assert same == marker_same, (readers, i)
                assert not torch.allclose(ka[:, :, at(a, stamps_next)], kb[:, :, at(b, stamps_next)]), (readers, i)


def test_the_readers_are_the_text_the_timestamps_alone_or_every_staying_position():
    ids = torch.tensor([10, 20, VS, VID, VID, VID, VE])  # a step: its timestamp, the start marker, three visual tokens, the end
    is_video = ids == VID
    staying = torch.tensor([True, True, True, True, False, True, True])  # the second visual token is pruned
    reads = lambda readers: readers_mask(readers, ids, is_video, staying, (VS, VE)).tolist()  # noqa: E731
    assert reads("text") == [True, True, True, False, False, False, True]
    assert reads("stamps") == [True, True, False, False, False, False, False]
    assert reads("all") == staying.tolist()


def test_the_main_state_takes_in_the_pruned_tokens(setup):
    engine, tokens, prompt, keep = setup
    with torch.inference_mode():
        full = engine.stream_memory(tokens, prompt, torch.arange(tokens.N))
        # every token through every layer and read by every staying position: with state="main" the linear-attention
        options = dict(window=None, comp=(0, len(KINDS)), readers="all")
        main = engine.stream_memory(tokens, prompt, keep, state="main", **options)
        aux = engine.stream_memory(tokens, prompt, keep, **options)
    for i, (conv, recurrent) in full["linear"].items():
        assert torch.allclose(main["linear"][i][0], conv, atol=1e-4) and torch.allclose(main["linear"][i][1], recurrent, atol=1e-4)
    assert not all(torch.allclose(aux["linear"][i][1], recurrent, atol=1e-4) for i, (_, recurrent) in full["linear"].items())
    assert torch.equal(main["rows"], aux["rows"])  # the full-attention caches hold the same positions (pruning's)
    with pytest.raises(ValueError):
        engine.stream_memory(tokens, prompt, keep, feed="kept", state="main")


def test_every_question_starts_from_the_memory(setup):
    engine, tokens, prompt, keep = setup
    with torch.inference_mode():
        memory = engine.stream_memory(tokens, prompt, keep, window=2, comp=(0, 4))
        cache, first, prefix = engine._continue(memory, prompt, keep)
        engine._greedy(first, cache, prefix, prompt.next_position, 4, None)  # the answer moves every state
        assert torch.equal(engine._continue(memory, prompt, keep)[1], first)


def test_the_engine_follows_the_checkpoints_model_type(tmp_path):
    for kind, engine in (("qwen3_5", Qwen35Engine), ("qwen3_vl", Qwen3Engine)):
        (tmp_path / kind).mkdir()
        (tmp_path / kind / "config.json").write_text(json.dumps({"model_type": kind}), encoding="utf-8")
        assert engine_class(tmp_path / kind) is engine
