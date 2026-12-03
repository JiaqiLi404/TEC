import types

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

from src.tec.eval.latency import stream_options  # noqa: E402
from src.tec.eval.runner import Variant  # noqa: E402
from src.tec.models.base import Prompt, VisualTokens  # noqa: E402
from src.tec.models.qwen3 import Qwen3Engine  # noqa: E402

VS, VE, VID, VOCAB, D, T, P, LAYERS, B = 997, 998, 999, 1000, 64, 6, 6, 4, 2


class TinyTokenizer:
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
    keep = torch.cat([torch.randperm(P, generator=gen)[:2].sort().values + t * P for t in range(T)])
    return engine, tokens, prompt, keep


def stream(engine, tokens, prompt, keep, **options):
    """Limit discarded evidence to its own step and the first B layers."""
    return engine.stream_memory(tokens, prompt, keep, window=0, comp=(0, B), readers="all", **options)


def no_hooks(engine):
    return all(not block._forward_pre_hooks for block in engine.lm.layers)


def test_withdraw_changes_nothing_below_b_and_holds_only_the_text_from_b_on(setup):
    engine, tokens, prompt, keep = setup
    is_video = prompt.input_ids == VID
    with torch.inference_mode():
        plain, gone = stream(engine, tokens, prompt, keep), stream(engine, tokens, prompt, keep, withdraw=True)
    assert torch.equal(plain["rows"], gone["rows"]) and plain["withdrawn"] is None and gone["withdrawn"] == B
    visual = is_video[gone["rows"]]
    for i in range(LAYERS):
        a, b = plain["cache"].layers[i], gone["cache"].layers[i]
        assert a.keys.shape == b.keys.shape, i  # every layer holds the memory's rows, in order
        if i < B:  # the same stream below b
            assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values), i
            continue
        assert not bool(b.keys[:, :, visual].any()) and not bool(b.values[:, :, visual].any()), i  # never computed
        text_a, text_b = a.keys[:, :, ~visual], b.keys[:, :, ~visual]
        if i == B:  # what enters layer b is the same (fewer rows computed); from there on the text reads no visual token
            torch.testing.assert_close(text_b, text_a, rtol=1e-5, atol=1e-6)
        else:
            assert not torch.allclose(text_a, text_b), i


def test_with_every_token_kept_the_text_is_the_blocking_controls(setup):
    engine, tokens, prompt, _ = setup
    every = torch.arange(tokens.N)
    is_video = prompt.input_ids == VID
    with torch.inference_mode():
        gone = stream(engine, tokens, prompt, every, withdraw=True)
        blind = engine.stream_memory(tokens, prompt, every, window=None, blind=(B, LAYERS))
    assert torch.equal(gone["rows"], blind["rows"])
    visual = is_video[gone["rows"]]
    for i in range(LAYERS):
        a, b = blind["cache"].layers[i], gone["cache"].layers[i]
        columns = torch.ones_like(visual) if i < B else ~visual
        torch.testing.assert_close(b.keys[:, :, columns], a.keys[:, :, columns], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b.values[:, :, columns], a.values[:, :, columns], rtol=1e-4, atol=1e-5)


def test_window_0_read_by_the_timestamps_only_is_the_pruned_stream(setup):
    engine, tokens, prompt, keep = setup
    with torch.inference_mode():
        pruned = engine.stream_memory(tokens, prompt, keep, feed="kept")
        unread = engine.stream_memory(tokens, prompt, keep, window=0, comp=(0, B), readers="stamps")
        read = stream(engine, tokens, prompt, keep)
    assert torch.equal(pruned["rows"], unread["rows"]) and torch.equal(pruned["rows"], read["rows"])
    for i in range(LAYERS):  # before any question: a question's positions stay in the cache until the next one
        a, b, c = pruned["cache"].layers[i], unread["cache"].layers[i], read["cache"].layers[i]
        torch.testing.assert_close(b.keys, a.keys, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b.values, a.values, rtol=1e-4, atol=1e-5)
        if i > 0:  # layer 0's keys and values come from the embeddings, before any token reads another
            assert not torch.allclose(c.values, a.values, rtol=1e-4, atol=1e-5), i
    with torch.inference_mode():
        answers = [engine.run(tokens, prompt, keep, max_new_tokens=4, memory=m) for m in (pruned, unread)]
    assert answers[1].token_ids == answers[0].token_ids
    assert answers[1].logprob == pytest.approx(answers[0].logprob, abs=1e-4)


def test_the_question_reads_the_visual_tokens_below_b_only(setup):
    engine, tokens, prompt, keep = setup
    is_video = prompt.input_ids == VID
    with torch.inference_mode():
        memory = stream(engine, tokens, prompt, keep, withdraw=True)
        columns = is_video[memory["rows"]].nonzero(as_tuple=True)[0]
        first = engine.run(tokens, prompt, keep, max_new_tokens=4, memory=memory)
        assert no_hooks(engine)
        gen = torch.Generator().manual_seed(7)
        for layer in memory["cache"].layers[B:]:  # anything in the withdrawn columns: the same answer
            layer.keys[:, :, columns] = torch.randn(layer.keys[:, :, columns].shape, generator=gen)
            layer.values[:, :, columns] = torch.randn(layer.values[:, :, columns].shape, generator=gen)
        again = engine.run(tokens, prompt, keep, max_new_tokens=4, memory=memory)
        memory["cache"].layers[B - 1].values[:, :, columns] += 3.0  # below b the question reads them
        other = engine.run(tokens, prompt, keep, max_new_tokens=4, memory=memory)
    assert again.token_ids == first.token_ids and again.logprob == pytest.approx(first.logprob, abs=1e-5)
    assert other.logprob != pytest.approx(first.logprob, abs=1e-3)
    assert no_hooks(engine)


def test_withdraw_takes_the_compensation_below_the_last_layer_and_parses_as_a_kv_option(setup):
    engine, tokens, prompt, keep = setup
    for options in (dict(window=0, withdraw=True), dict(window=0, comp=(0, LAYERS), withdraw=True),
                    dict(window=0, comp=(0, B), readers="all", withdraw=True, kv_quant=8)):
        with pytest.raises(ValueError):
            engine.stream_memory(tokens, prompt, keep, **options)
    cf = "coverfold@0.125"
    variant = Variant.parse(f"kv:window=0,fold=1,comp=0:18,readers=all,withdraw=1+{cf}")
    assert variant.kv_withdraw and variant.kv_comp == (0, 18) and variant.kv_window == 0
    assert not Variant.parse(f"kv:window=0,fold=1,comp=0:18,readers=all+{cf}").kv_withdraw
    for bad in (f"kv:window=0,withdraw=1+{cf}", f"kv:window=0,comp=0:18,withdraw=2+{cf}"):
        with pytest.raises(ValueError):
            Variant.parse(bad)
    assert stream_options("comp", 0, (0, 18), readers="all", withdraw=True) == {
        "window": 0, "comp": (0, 18), "readers": "all", "withdraw": True}
    with pytest.raises(ValueError):
        stream_options("evict", 0, (0, 18), withdraw=True)
