"""Describe visual selections and register the available selectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from ..models.base import Prompt, VisualTokens


@dataclass
class SelectionContext:
    tokens: VisualTokens
    prompt: Prompt
    target: tuple[float, float] | None = None  # visible to oracle selectors only
    counts: torch.Tensor | None = None


@dataclass
class Selection:
    keep: torch.Tensor  # [K] strictly increasing indices into the flattened T*P tokens
    feats: torch.Tensor | None = None  # optional replacement embeddings for the kept slots (merging)
    deepstack: list[torch.Tensor] | None = None
    info: dict = field(default_factory=dict)
    late: tuple | None = None  # layer, share and optional merge rule


class Selector:
    """Base class; subclasses implement ``select`` and may set ``oracle = True``."""

    name = "base"
    oracle = False
    step_quotas = False

    def select(self, ctx: SelectionContext, budget: int) -> Selection:  # pragma: no cover - interface
        raise NotImplementedError


REGISTRY: dict[str, Callable[..., Selector]] = {}


def register(name: str):
    def wrap(factory):
        REGISTRY[name] = factory
        factory.name = name
        return factory
    return wrap


@register("full")
class Full(Selector):
    def select(self, ctx, budget):
        return Selection(torch.arange(ctx.tokens.N, device=ctx.tokens.feats.device))


def _parse_value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(text.lower(), text)


def build_selector(spec: str) -> Selector:
    """``name`` or ``name:key=value,key=value`` -> selector instance (spec kept as ``.spec``)."""
    name, _, args = spec.partition(":")
    kwargs = {}
    for item in filter(None, args.split(",")):
        key, value = item.split("=", 1)
        kwargs[key.strip()] = _parse_value(value.strip())
    if name == "v1x":
        # Map equivalent selector settings to CoverFold.
        options = kwargs.copy()
        fixed = {"alloc": "uniform", "eta": 0}
        if any(options.pop(k, None) != v for k, v in fixed.items()):
            raise ValueError("this archived selector used a different allocation or a question-dependent score")
        inside, motion = options.pop("inside", None), options.pop("motion", "none")
        merge = options.pop("merge", None)
        beta, ahead = options.pop("beta", 0.5), options.pop("ahead", 1)
        if (inside not in ("cover", "grid") or motion not in ("none", "v1") or merge not in (None, "all")
                or (motion == "v1" and (ahead != 0 or beta != 0)) or options.pop("hist", 0)):
            raise ValueError("this archived selector is outside the published CoverFold ablations")
        kwargs = {"coverage": "grid" if inside == "grid" else "greedy", "fold": merge == "all",
                  "gamma": options.pop("change", 0.4) if motion == "v1" else 0,
                  "kappa": options.pop("sal", 0.5), "tau": options.pop("mtau", 0.0)}
        if options:
            raise ValueError(f"unknown archived CoverFold options: {sorted(options)}")
        name = "coverfold"
    if name not in REGISTRY:
        raise KeyError(f"Unknown selector '{name}'. Available: {sorted(REGISTRY)}")
    selector = REGISTRY[name](**kwargs)
    selector.spec = spec
    return selector


def budget_tokens(total: int, ratio: float) -> int:
    """Round a retention fraction to a token count, keeping at least one token."""
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    return max(1, min(total, int(round(total * ratio))))


def check_selection(selection: Selection, total: int, budget: int | None = None) -> None:
    keep = selection.keep
    if keep.ndim != 1 or keep.dtype != torch.long or len(keep) == 0:
        raise ValueError("selection.keep must be a non-empty 1-D LongTensor")
    if int(keep.min()) < 0 or int(keep.max()) >= total or bool((keep[1:] <= keep[:-1]).any()):
        raise ValueError("selection.keep must be strictly increasing and within range")
    if budget is not None and len(keep) != budget:
        raise ValueError(f"selector returned {len(keep)} tokens for a budget of {budget}")
