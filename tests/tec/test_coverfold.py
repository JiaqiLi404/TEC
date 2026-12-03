from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from src.tec.selection import build_selector
from src.tec.selection.coverfold import fold_patch
from _helpers import make_ctx


def test_change_tokens_use_only_the_previous_picture():
    ctx = make_ctx(t=4, rows=1, cols=6)
    selector = build_selector("coverfold:gamma=1,fold=0")
    result = selector.select(ctx, 12)
    for step in range(1, 4):
        distance = (ctx.tokens.feats[step] - ctx.tokens.feats[step - 1]).norm(dim=-1)
        changes = distance.topk(2).indices + step * 6
        assert torch.isin(changes, result.keep).all()
    prefix = replace(ctx, tokens=ctx.tokens.prefix(2, 2.0), prompt=replace(ctx.prompt, query="another question"))
    assert torch.equal(selector.select(prefix, 6).keep, result.keep[:6])


def test_folding_uses_the_same_members_and_weights_for_deepstack():
    features = torch.tensor([[2., 0.], [0., 4.], [1., 1.], [-1., -1.]])
    deep = torch.tensor([[1., 2.], [3., 1.], [2., 4.], [-7., 3.]])
    units = F.normalize(features, dim=-1)
    keep = torch.tensor([0, 1])
    folded, layers, members = fold_patch(features, [deep], keep, units, 0)
    w = units[2, 0]
    for values, actual in [(features, folded), (deep, layers[0])]:
        direction = F.normalize(values[0] + w * values[2], dim=0)
        magnitude = (values[0].norm() + w * values[2].norm()) / (1 + w)
        torch.testing.assert_close(actual[0], direction * magnitude)
        torch.testing.assert_close(actual[1], values[1])
    assert members == 1


def test_online_counts_can_skip_a_patch_and_are_independent_of_the_question():
    ctx = replace(make_ctx(t=4), counts=torch.tensor([1, 0, 2, 3]))
    selector = build_selector("coverfold")
    first = selector.select(ctx, 6)
    other = selector.select(replace(ctx, prompt=replace(ctx.prompt, query_embeds=None)), 6)
    assert torch.bincount(first.keep // ctx.tokens.P, minlength=4).tolist() == [1, 0, 2, 3]
    assert torch.equal(first.keep, other.keep)
    torch.testing.assert_close(first.feats, other.feats)
    torch.testing.assert_close(first.deepstack[0], other.deepstack[0])
    with pytest.raises(ValueError):
        selector.select(ctx, 5)
