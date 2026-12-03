import types

import pytest
import torch

modeling = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

from src.tec.eval.latency import time_stream  # noqa: E402
from src.tec.eval.runner import Variant  # noqa: E402
from src.tec.models.base import Prompt, VisualTokens  # noqa: E402
from src.tec.models.qattn import QuantKV, dequantize, fake_quantize, quantize  # noqa: E402
from src.tec.models.qwen3 import Qwen3Engine  # noqa: E402

VS, VE, VID, VOCAB, D, T, P, LAYERS = 997, 998, 999, 1000, 64, 6, 6, 4
SELECTION = "coverfold"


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


@pytest.mark.parametrize("width", [16, 128])
def test_quantisation_round_trips_within_half_a_step(width):
    x = 3 * torch.randn(1, 2, 7, width, generator=torch.Generator().manual_seed(0))
    eight = quantize(x, 8)
    assert eight.codes.dtype == torch.int8 and eight.scale.shape == (1, 2, 7) and eight.low is None
    assert ((dequantize(eight) - x).abs() <= 0.5 * eight.scale.float()[..., None] * 1.01 + 1e-4).all()
    four = quantize(x, 4)
    groups = four.scale.shape[-1]
    assert four.codes.shape == (1, 2, 7, width // 2) and four.codes.dtype == torch.uint8 and groups == width // min(32, width // 2)
    step = four.scale.float().repeat_interleave(width // groups, dim=-1)
    assert ((dequantize(four) - x).abs() <= 0.5 * step * 1.01 + 2e-3).all()
    assert QuantKV(*four).shape == x.shape and fake_quantize(x.bfloat16(), 8).dtype == torch.bfloat16


def test_four_bit_codes_pack_a_channel_with_the_one_half_a_head_later():
    x = torch.randn(1, 1, 3, 128, generator=torch.Generator().manual_seed(2))
    q = quantize(x, 4)
    low_only = dequantize(q._replace(codes=q.codes & 0x0F))  # the high nibbles zeroed: channels 64.. drop to their minima
    assert torch.allclose(low_only[..., :64], dequantize(q)[..., :64])
    assert torch.allclose(low_only[..., 64:], q.low.float().repeat_interleave(32, dim=-1)[..., 64:])


def test_kv_quant_options_are_checked(setup):
    engine, tokens, prompt, keep = setup
    for bad in ({"kv_quant": 16}, {"kv_quant": 3}, {"kv_quant": 8, "offload": True}):
        with pytest.raises(ValueError):
            engine.stream_memory(tokens, prompt, keep, **bad)
    with pytest.raises(ValueError):
        time_stream(None, None, None, None, "pruned", kv_quant=8)  # timing a low-bit cache needs its kernel
    variant = Variant.parse(f"kv:window=4,fold=1,comp=0:18,readers=all,kvq=4+{SELECTION}@0.125")
    assert variant.kv_quant == 4 and variant.kv_comp == (0, 18)
    assert Variant.parse(f"kv:window=4,fold=1,comp=0:18,readers=all+{SELECTION}@0.125").kv_quant is None
    for bad in ("kvq=3", "kvq=8,q8=1"):
        with pytest.raises(ValueError):
            Variant.parse(f"kv:window=none,fold=1,feed=kept,{bad}+{SELECTION}@0.25")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel runs on a GPU")
def test_the_kernel_matches_a_reference_on_the_dequantised_cache():
    from src.tec.models.qattn import attention

    gen = torch.Generator(device="cuda").manual_seed(0)
    for n, m in ((300, 1), (300, 12), (2000, 99)):
        q = torch.randn(1, m, 32, 128, device="cuda", dtype=torch.bfloat16, generator=gen).transpose(1, 2)
        k = 3 * torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
        v = torch.randn(1, 8, n, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
        for bits in (16, 8, 4):
            kk, vv = (k, v) if bits == 16 else (quantize(k, bits), quantize(v, bits))
            kr, vr = (k.float(), v.float()) if bits == 16 else (dequantize(kk), dequantize(vv))
            kr, vr = kr.repeat_interleave(4, dim=1), vr.repeat_interleave(4, dim=1)
            s = (q.float() @ kr.transpose(-1, -2)) / 128 ** 0.5
            allowed = torch.arange(n, device="cuda")[None, :] <= (n - m + torch.arange(m, device="cuda"))[:, None]
            ref = (s.masked_fill(~allowed, float("-inf")).softmax(-1) @ vr).transpose(1, 2)
            out = attention(q, kk, vv, 128 ** -0.5, bits).float()
            assert ((out - ref).abs().max() / ref.abs().max()).item() < 0.01, (n, m, bits)


def test_an_int8_model_replaces_every_projection_and_multiplies_by_the_dequantised_weight(setup):
    import copy

    from src.tec.models.wquant import Int8Linear, quantize_weights

    engine = setup[0]
    lm = copy.deepcopy(engine.lm)
    reference = lm.layers[0].mlp.down_proj.weight.detach().clone()
    assert quantize_weights(lm) == 7 * LAYERS
    down = lm.layers[0].mlp.down_proj
    assert isinstance(down, Int8Linear) and down.codes.dtype == torch.int8 and down.scale.shape == (reference.shape[0],)
    dequantised = down.codes.float() * down.scale[:, None]
    assert ((dequantised - reference).abs() <= 0.5 * down.scale[:, None] * 1.01 + 1e-6).all()
    x = torch.randn(3, 5, reference.shape[1])
    assert torch.allclose(down(x), x @ dequantised.t(), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel runs on a GPU")
def test_the_int8_product_matches_the_dequantised_one():
    from src.tec.models.wquant import int8_matmul

    gen = torch.Generator(device="cuda").manual_seed(0)
    for m, n, k in ((1, 1024, 2560), (12, 9728, 2560), (99, 2560, 9728), (300, 4096, 2560)):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        codes = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8, generator=gen)
        scale = torch.rand(n, device="cuda", generator=gen) * 1e-3
        ref = x.float() @ (codes.float() * scale[:, None]).t()
        out = int8_matmul(x, codes, scale).float()
        assert ((out - ref).abs().max() / ref.abs().max()).item() < 0.01, (m, n, k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernel runs on a GPU")
def test_the_fused_quantisation_writes_what_quantize_makes():
    from src.tec.models.qattn import quantize_into

    x = 3 * torch.randn(1, 8, 37, 128, device="cuda", dtype=torch.bfloat16, generator=torch.Generator(device="cuda").manual_seed(0))
    for bits in (8, 4):
        reference = quantize(x, bits)
        shapes = quantize(x[:, :, :1], bits)
        buffer = QuantKV(*(None if t is None else torch.zeros((*t.shape[:2], 50, *t.shape[3:]), dtype=t.dtype, device="cuda")
                           for t in shapes[:3]), bits)
        quantize_into(x.transpose(1, 2).contiguous().transpose(1, 2), buffer, 5)  # strided, as transformers hands it over
        for part, ref in zip(buffer[:3], reference[:3]):
            if ref is not None:
                assert torch.equal(part[:, :, :5], torch.zeros_like(part[:, :, :5]))
                same = (part[:, :, 5:42] == ref).float().mean().item()
                assert same > 0.999, (bits, same)


def test_the_masked_stream_of_codes_reads_what_quantising_on_entry_reads(setup):
    engine, tokens, prompt, keep = setup
    every = torch.arange(tokens.N)
    with torch.inference_mode():
        for bits in (8, 4, 16):
            for options in ({"keep": keep, "feed": "kept"}, {"keep": keep, "window": 2, "comp": (0, 2), "readers": "all"},
                            {"keep": every}):
                reference = engine.stream_memory(tokens, prompt, **options, **({"kv_quant": bits} if bits != 16 else {}))
                coded = engine.stream_memory(tokens, prompt, **options, kv_quant=bits, triton=True)
                assert coded["triton"] and coded["kv_quant"] == bits
                assert torch.equal(reference["rows"], coded["rows"]) and engine.lm.config._attn_implementation == "sdpa"
                for index, x in enumerate(reference["cache"].layers):
                    if bits == 16:
                        k = coded["cache"].layers[index].keys
                    else:
                        k = dequantize(coded["cache"].parts[index][0])
                    assert k.shape[-2] == x.keys.shape[-2] == coded["cache"].layers[index].keys.shape[-2]
                    close = (k - x.keys).abs() <= 1e-4 + 1e-3 * x.keys.abs()
                    assert close.float().mean() > 0.99, (bits, options)
        for bad in ({"triton": True},
                    {"triton": True, "kv_quant": 8, "window": 2, "comp": (0, 2)}, {"triton": True, "kv_quant": 8, "offload": True}):
            with pytest.raises(ValueError):
                engine.stream_memory(tokens, prompt, keep, **bad)
