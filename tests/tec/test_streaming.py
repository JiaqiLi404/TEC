import dataclasses

import pytest
import torch
import torch.nn.functional as F

from src.tec.models.qwen3 import attention_received
from src.tec.selection import build_selector
from src.tec.selection.base import check_selection
from src.tec.selection.streaming import density_peaks

from _helpers import make_ctx

STREAMING = ["dtd", "streamingtom", "stcpruner", "novacov", "visionzip",
             "coverfold", "tome", "divprune", "fastvid"]


def with_saliency(ctx, seed=5):
    gen = torch.Generator().manual_seed(seed)
    tokens = dataclasses.replace(ctx.tokens, saliency=torch.rand(ctx.tokens.T, ctx.tokens.P, generator=gen))
    return dataclasses.replace(ctx, tokens=tokens)


def kept_before(selection, step, per):
    keep = selection.keep
    return keep[keep < step * per]


@pytest.mark.parametrize("spec", STREAMING)
@pytest.mark.parametrize("budget", [20, 45])
def test_the_streaming_selectors_keep_exactly_the_budget(spec, budget):
    ctx = with_saliency(make_ctx(t=6, correlated=True))
    selection = build_selector(spec).select(ctx, budget)
    check_selection(selection, ctx.tokens.N, budget)
    if selection.feats is not None:
        assert selection.feats.shape == (budget, ctx.tokens.feats.shape[-1])
        assert all(layer.shape[0] == budget for layer in selection.deepstack)


@pytest.mark.parametrize("spec", STREAMING)
def test_the_streaming_selectors_are_causal(spec):
    ctx = with_saliency(make_ctx(t=6, correlated=True))
    tokens = ctx.tokens
    per, last = tokens.P, tokens.T - 1
    gen = torch.Generator().manual_seed(9)
    feats = tokens.feats.clone()
    feats[last] = torch.randn(per, feats.shape[-1], generator=gen)
    deep = [layer.clone() for layer in tokens.deepstack]
    deep[0][last * per:] = torch.randn(per, deep[0].shape[1], generator=gen)
    saliency = tokens.saliency.clone()
    saliency[last] = torch.rand(per, generator=gen)
    other = dataclasses.replace(ctx, tokens=dataclasses.replace(tokens, feats=feats, deepstack=deep, saliency=saliency))
    selector = build_selector(spec)
    a, b = selector.select(ctx, 30), selector.select(other, 30)
    assert torch.equal(kept_before(a, last, per), kept_before(b, last, per))
    if a.feats is not None:
        n = len(kept_before(a, last, per))
        assert torch.allclose(a.feats[:n], b.feats[:n]) and torch.allclose(a.deepstack[0][:n], b.deepstack[0][:n])


def test_dtd_keeps_the_first_step_whole_and_then_what_changed():
    ctx = make_ctx(t=2)
    tokens = ctx.tokens
    feats = tokens.feats.clone()
    feats[1] = feats[0]
    feats[1, [3, 7]] = torch.randn(2, feats.shape[-1], generator=torch.Generator().manual_seed(4))
    ctx = dataclasses.replace(ctx, tokens=dataclasses.replace(tokens, feats=feats))
    per = tokens.P
    assert build_selector("dtd").select(ctx, per + 2).keep.tolist() == list(range(per)) + [per + 3, per + 7]


def test_density_peaks_put_one_centre_in_every_cluster():
    gen = torch.Generator().manual_seed(1)
    centres = 5.0 * torch.randn(3, 8, generator=gen)
    points = torch.cat([c + 0.01 * torch.randn(5, 8, generator=gen) for c in centres])
    chosen, nearest = density_peaks(points, 3)
    assert sorted((chosen // 5).tolist()) == [0, 1, 2]
    assert torch.equal(nearest, torch.arange(15) // 5)


def test_streamingtom_keeps_salient_moving_tokens_and_merges_still_ones_into_cluster_means():
    ctx = with_saliency(make_ctx(t=2, rows=4, cols=5))
    tokens = ctx.tokens
    per = tokens.P
    feats = tokens.feats.clone()
    feats[1] = feats[0]  # step 1 is still except four moving tokens
    feats[1, :4] = torch.randn(4, feats.shape[-1], generator=torch.Generator().manual_seed(6))
    saliency = tokens.saliency.clone()
    saliency[1, :4] = torch.tensor([0.9, 0.1, 0.8, 0.05])
    ctx = dataclasses.replace(ctx, tokens=dataclasses.replace(tokens, feats=feats, saliency=saliency))
    selection = build_selector("streamingtom").select(ctx, 20)  # 10 per step: step 1 has 4 moving / 16 still -> 2 + 8
    step1 = selection.keep[selection.keep >= per] - per
    assert {0, 2} <= set(step1.tolist()) and not {1, 3} & set(step1.tolist())
    still = torch.arange(4, per)
    centres, nearest = density_peaks(feats[1][still], 8)
    assert set(step1.tolist()) == {0, 2} | set(still[centres].tolist())
    rows = {int(k): i for i, k in enumerate(selection.keep.tolist())}
    for c, centre in enumerate(centres.tolist()):
        expected = feats[1][still[nearest == c]].mean(0)
        assert torch.allclose(selection.feats[rows[per + int(still[centre])]], expected, atol=1e-6)


def test_stcpruner_keeps_the_tokens_least_like_the_frame_and_its_history():
    ctx = make_ctx(t=1, rows=4, cols=5)
    tokens = ctx.tokens
    feats = tokens.feats[0].mean(0, keepdim=True).repeat(tokens.P, 1)[None].clone()
    feats[0, [5, 11]] = torch.randn(2, feats.shape[-1], generator=torch.Generator().manual_seed(8)) * 3.0
    ctx = dataclasses.replace(ctx, tokens=dataclasses.replace(tokens, feats=feats + 1e-3 * torch.randn_like(feats)))
    assert build_selector("stcpruner").select(ctx, 2).keep.tolist() == [5, 11]


def test_novacov_on_the_first_frame_is_plain_coverage():
    ctx = make_ctx(t=1, rows=4, cols=5)
    units = F.normalize(ctx.tokens.feats[0].float(), dim=-1)
    cover = (units @ units.t()).clamp(0, 1)
    covered, chosen = torch.zeros(len(units)), []
    for _ in range(6):  # greedy facility location
        gain = (torch.maximum(covered[:, None], cover) - covered[:, None]).sum(0)
        gain[chosen] = -1.0
        j = int(gain.argmax())
        chosen.append(j)
        covered = torch.maximum(covered, cover[:, j])
    assert build_selector("novacov").select(ctx, 6).keep.tolist() == sorted(chosen)


def test_visionzip_adds_the_mean_of_its_members_to_each_target():
    ctx = with_saliency(make_ctx(t=1, rows=4, cols=5))
    selection = build_selector("visionzip:dominant=3,contextual=1").select(ctx, 4)  # 3 dominant + 1 target
    saliency, feats = ctx.tokens.saliency[0], ctx.tokens.feats[0]
    dominant = saliency.topk(3).indices
    rest = torch.tensor([i for i in range(ctx.tokens.P) if i not in dominant.tolist()])
    target, others = rest[0], rest[1:]
    assert sorted(selection.keep.tolist()) == sorted(dominant.tolist() + [int(target)])
    row = selection.keep.tolist().index(int(target))
    assert torch.allclose(selection.feats[row], feats[target] + feats[others].mean(0), atol=1e-5)


class TinyAttention(torch.nn.Module):
    def __init__(self, dim=8, heads=2):
        super().__init__()
        self.num_heads, self.scaling = heads, (dim // heads) ** -0.5
        self.qkv = torch.nn.Linear(dim, 3 * dim)


def test_attention_received_is_the_mean_softmax_column_inside_each_step():
    torch.manual_seed(0)
    attn = TinyAttention()
    hidden = torch.randn(10, 8)
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    rotary = (torch.ones(10, 4), torch.zeros(10, 4))  # cos 1, sin 0: no rotation
    received = attention_received(attn, hidden, cu, rotary)
    q, k, _ = attn.qkv(hidden).reshape(10, 3, 2, -1).permute(1, 0, 2, 3).unbind(0)
    expected = []
    for a, b in ((0, 4), (4, 10)):
        probs = torch.softmax(q[a:b].transpose(0, 1) @ k[a:b].transpose(0, 1).transpose(1, 2) * attn.scaling, dim=-1)
        expected.append(probs.mean(dim=(0, 1)))
    assert torch.allclose(received, torch.cat(expected), atol=1e-6)
    assert torch.allclose(received[:4].sum(), torch.tensor(1.0)) and torch.allclose(received[4:].sum(), torch.tensor(1.0))


def test_tome_keeps_cluster_means_and_divprune_starts_from_the_most_isolated_token():
    ctx = make_ctx(t=3, correlated=True)
    tokens = ctx.tokens
    per = tokens.P
    selection = build_selector("tome").select(ctx, 3 * 4)
    flat = tokens.feats.reshape(tokens.N, -1)
    untouched = [i for i, slot in enumerate(selection.keep.tolist()) if torch.allclose(selection.feats[i], flat[slot])]
    assert len(untouched) < len(selection.keep)  # most slots hold a merged cluster
    units = F.normalize(tokens.feats[0].float(), dim=-1)
    distance = 1.0 - units @ units.t()
    isolated = int(torch.topk(distance, 2, dim=0, largest=False).values[-1].argmax())
    picked = build_selector("divprune").select(ctx, 3 * 4).keep
    assert isolated in picked[picked < per].tolist()


def _tome_by_loop(tokens, budget):
    """Compute ToMe cluster means directly as a reference for the vectorized selector."""
    from src.tec.selection.streaming import _units, even_counts

    steps, per = tokens.T, tokens.P
    values = tokens.feats.reshape(steps, per, -1).float()
    keep, groups = [], {}
    for t, count in enumerate(even_counts(steps, budget).tolist()):
        if count <= 0:
            continue
        members = {i: [i] for i in range(per)}
        active = list(range(per))
        while len(active) > count:
            a, b = active[0::2], active[1::2]
            mean = lambda idx: torch.stack([values[t, members[i]].mean(0) for i in idx])  # noqa: E731
            score, best = (_units(mean(a)) @ _units(mean(b)).t()).max(dim=1)
            r = min(len(active) - count, len(a))
            merged_a = set(score.argsort(descending=True)[:r].tolist())
            for j in merged_a:
                members[b[int(best[j])]] += members.pop(a[j])
            active = sorted([a[j] for j in range(len(a)) if j not in merged_a] + b)
        for i in active:
            keep.append(i + t * per)
            if len(members[i]) > 1:
                groups[i + t * per] = sorted(m + t * per for m in members[i])
    return sorted(keep), groups


@pytest.mark.parametrize("seed", range(6))
def test_the_vectorised_tome_makes_the_loops_merges(seed):
    ctx = make_ctx(t=5, rows=6, cols=7, d=32, seed=seed, correlated=bool(seed % 2))
    tokens = ctx.tokens
    for budget in (5 * 3, 5 * 9, 5 * 20):
        selection = build_selector("tome").select(ctx, budget)
        keep, groups = _tome_by_loop(tokens, budget)
        assert selection.keep.tolist() == keep
        flat = tokens.feats.reshape(tokens.N, -1).float()
        for slot, members in groups.items():  # every merged slot enters as the mean of the loop's cluster
            row = selection.keep.tolist().index(slot)
            assert torch.allclose(selection.feats[row].float(), flat[members].mean(0), atol=1e-4)


def test_the_grid_ablation_keeps_the_change_tokens_and_spreads_the_rest_evenly():
    from src.tec.selection.coverfold import grid

    assert grid(10, 4).tolist() == [1, 3, 6, 8] and grid(10, 4, torch.tensor([3, 7])).tolist() == [2, 3, 7, 8]
    assert grid(4, 6).tolist() == [0, 1, 2, 3]
    ctx = make_ctx(t=4, correlated=True)
    spec = "coverfold:coverage={}"
    ours, ablated = build_selector(spec.format("greedy")).select(ctx, 24), build_selector(spec.format("grid")).select(ctx, 24)
    check_selection(ablated, ctx.tokens.N)
    assert len(ablated.keep) == len(ours.keep) == 24 and ablated.feats is not None  # the same quota, merged as well
    assert not torch.equal(ours.keep, ablated.keep)
    assert torch.equal(ablated.keep, build_selector(spec.format("grid")).select(ctx, 24).keep)  # deterministic
