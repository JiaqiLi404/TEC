"""CPU contracts for the allocation helpers, the selector registry and every token."""

import pytest

from src.tec.selection import budget_tokens, build_selector
from src.tec.utils.allocation import even_counts, spread_positions

from _helpers import make_ctx


def test_even_counts_and_positions():
    counts = even_counts(7, 17)
    assert int(counts.sum()) == 17 and int(counts.max() - counts.min()) <= 1
    pos = spread_positions(5, 20)
    assert pos.tolist() == sorted(set(pos.tolist())) and pos.max() < 20


def test_full_keeps_every_token():
    ctx = make_ctx()
    assert build_selector("full").select(ctx, 1).keep.tolist() == list(range(ctx.tokens.N))


def test_budget_tokens_matches_v1_rounding():
    assert budget_tokens(3720, 0.125) == 465
    assert budget_tokens(10, 0.01) == 1
    with pytest.raises(ValueError):
        budget_tokens(10, 0)


def test_selector_spec_parsing_and_unknown_name():
    selector = build_selector("coverfold:tau=0.25,gamma=1")
    assert selector.tau == 0.25 and selector.gamma == 1 and selector.spec == "coverfold:tau=0.25,gamma=1"
    with pytest.raises(KeyError):
        build_selector("does_not_exist")
