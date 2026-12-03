import types
from unittest.mock import patch

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402

from src.tec.models.base import Prompt, VisualTokens  # noqa: E402
from src.tec.models.qwen35 import Qwen35Engine  # noqa: E402

VS, VE, VID, VOCAB, D, T, P = 997, 998, 999, 1000, 64, 5, 6
KINDS = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
FULL = [i for i, kind in enumerate(KINDS) if kind == "full_attention"]
OPENING, TAIL = 4, 5


class TinyTokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):  # ReKV's question alone
        return types.SimpleNamespace(input_ids=torch.tensor([[50, 51, 52]]))

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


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
    engine.tokenizer = TinyTokenizer()
    ids, owner = [1, 2, 3, 4], [-1] * OPENING
    for t in range(T):  # the stamp text, the markers, the visual tokens of every step
        ids += [10 + t, 20, 30 + t % 2, VS] + [VID] * P + [VE]
        owner += [t] * (P + 5)
    ids += [40, 41, 42, 43, 44]
    owner += [-1] * TAIL
    input_ids = torch.tensor(ids)
    prompt = Prompt(input_ids=input_ids, video_pos=(input_ids == VID).nonzero(as_tuple=True)[0],
                    position_ids=torch.arange(len(ids)).expand(3, -1).clone(), next_position=len(ids), query="q",
                    query_embeds=torch.zeros(1, D), step_of_pos=torch.tensor(owner))
    gen = torch.Generator().manual_seed(1)
    tokens = VisualTokens(feats=0.5 * torch.randn(T, P, D, generator=gen), grid=(2, 3),
                          times=torch.arange(T, dtype=torch.float64) + 0.5, duration=float(T))
    keep = torch.cat([torch.randperm(P, generator=gen)[:2].sort().values + t * P for t in range(T)])
    return engine, tokens, prompt, keep


def answer(engine, tokens, prompt, keep, topk=99, **options):
    with torch.inference_mode():
        memory = engine.rekv_memory(tokens, prompt, keep, **options)
        return memory, engine.rekv_answer(memory, prompt, topk=topk, max_new_tokens=1)


@pytest.mark.parametrize("pruned", [False, True])
def test_with_every_block_retrieved_the_answer_is_the_prompts_prefill(setup, pruned):
    engine, tokens, prompt, keep = setup
    keep = keep if pruned else torch.arange(tokens.N)
    memory, out = answer(engine, tokens, prompt, keep)
    with torch.inference_mode():
        prefilled = engine._prefill(tokens, prompt, keep, None, None)[1]
    token = out.token_ids[0]
    assert abs(out.token_logprobs[0] - float(prefilled[token])) < 1e-4
    if int(prefilled.argmax()) not in engine.eos_ids:  # ReKV's first token is never the end token
        assert token == int(prefilled.argmax())
    assert out.timing["read_blocks"] == out.timing["blocks"] == T
    assert set(memory["reps"]) == set(FULL) and set(memory["linear"]) == {i for i in range(len(KINDS)) if i not in FULL}
    assert [b - a for a, b in memory["bounds"]] == [5 + (2 if pruned else P)] * T


def test_a_question_reads_the_opening_and_its_retrieved_blocks_and_leaves_the_memory(setup):
    engine, tokens, prompt, keep = setup
    memory, first = answer(engine, tokens, prompt, keep, topk=2)
    with torch.inference_mode():
        again = engine.rekv_answer(memory, prompt, topk=2, max_new_tokens=1)
    assert first.token_ids == again.token_ids and first.token_logprobs == again.token_logprobs
    assert first.prefix_len == OPENING + 2 * (5 + 2) + TAIL  # the first attention layer: the opening, 2 blocks, the tail
    assert first.timing["blocks"] == T and 2 <= first.timing["read_blocks"] <= 2 * len(FULL)


@pytest.mark.parametrize("state", ["aux", "main"])
@pytest.mark.parametrize("readers", ["text", "stamps", "all"])
def test_the_compensation_with_nothing_pruned_changes_nothing(setup, state, readers):
    engine, tokens, prompt, _ = setup
    every = torch.arange(tokens.N)
    _, plain = answer(engine, tokens, prompt, every, topk=2)
    _, comp = answer(engine, tokens, prompt, every, topk=2, comp=(0, 6), reach=2, state=state, readers=readers)
    assert plain.token_ids == comp.token_ids and abs(plain.token_logprobs[0] - comp.token_logprobs[0]) < 1e-4


def test_when_only_the_timestamps_read_the_markers_store_what_pruning_stores(setup):
    engine, tokens, prompt, keep = setup
    pruned, _ = answer(engine, tokens, prompt, keep)
    stamps, _ = answer(engine, tokens, prompt, keep, comp=(0, 6), reach=2, readers="stamps")
    text, _ = answer(engine, tokens, prompt, keep, comp=(0, 6), reach=2, readers="text")
    first, end_marker = FULL[0], 6
    assert torch.allclose(stamps["blocks_k"][first][0][:, :, end_marker], pruned["blocks_k"][first][0][:, :, end_marker], atol=1e-5)
    assert not torch.allclose(text["blocks_k"][first][0][:, :, end_marker], pruned["blocks_k"][first][0][:, :, end_marker], atol=1e-3)


def test_with_pruned_tokens_the_compensation_stores_what_pruning_stores(setup):
    engine, tokens, prompt, keep = setup
    pruned, _ = answer(engine, tokens, prompt, keep)
    aux, _ = answer(engine, tokens, prompt, keep, comp=(0, 6), reach=2)
    main, _ = answer(engine, tokens, prompt, keep, comp=(0, 6), reach=2, state="main")
    for memory in (aux, main):  # the blocks and representative keys hold what stays, as pruning's
        assert memory["bounds"] == pruned["bounds"] and memory["positions"] == pruned["positions"]
        for i in FULL:
            assert [b.shape for b in memory["blocks_k"][i]] == [b.shape for b in pruned["blocks_k"][i]]
            assert memory["reps"][i].shape == pruned["reps"][i].shape
    for part in (0, 1):  # the convolution's and the recurrent state
        assert torch.allclose(aux["linear"][0][part], pruned["linear"][0][part], atol=1e-6)
    assert not torch.allclose(main["linear"][0][1], pruned["linear"][0][1], atol=1e-4)
    last = max(aux["linear"])
    assert not torch.allclose(aux["linear"][last][1], pruned["linear"][last][1], atol=1e-4)


def test_what_qwen35s_protocol_does_not_take_is_refused(setup):
    engine, tokens, prompt, keep = setup
    with torch.inference_mode():
        for bad in ({"comp": (0, 99)}, {"comp": (0, 6), "readers": "visual"}, {"comp": (0, 6), "reach": 0}, {"state": "x"}):
            with pytest.raises(ValueError):
                engine.rekv_memory(tokens, prompt, keep, **bad)
        memory = engine.rekv_memory(tokens, prompt, keep)
        with pytest.raises(NotImplementedError):
            engine.rekv_answer(memory, prompt, late=(2, 0.5))
