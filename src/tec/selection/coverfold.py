"""Keep temporal changes, cover the rest of each picture, and fold discarded features."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..utils.allocation import spread_positions
from .base import Selection, Selector, register


def grid(size, count, first=None, device=None):
    """Fill the coverage ablation's remaining slots evenly across the picture."""
    cells = torch.arange(size, device=device)
    if count >= size:
        return cells
    seeds = cells[:0] if first is None else first
    free = cells[~torch.isin(cells, seeds)]
    remaining = count - len(seeds)
    if remaining:
        seeds = torch.cat((seeds, free[spread_positions(remaining, len(free)).to(cells.device)]))
    return seeds.sort().values


def cover(units, weight, count, first=None):
    """Greedily add the token that improves weighted cosine coverage the most."""
    if count >= len(units):
        return torch.arange(len(units), device=units.device)
    similarity = (units @ units.T).clamp_min(0)
    chosen = [] if first is None else [first]
    free = torch.ones(len(units), dtype=torch.bool, device=units.device)
    covered = torch.zeros_like(weight)
    if first is not None:
        free[first] = False
        covered = similarity.index_select(1, first).amax(1)
    seeded = 0 if first is None else len(first)
    for _ in range(count - seeded):
        gain = ((similarity - covered[:, None]).clamp_min(0) * weight[:, None]).sum(0)
        index = gain.masked_fill(~free, -1).argmax().reshape(1)
        chosen.append(index)
        free.index_fill_(0, index, False)
        covered = torch.maximum(covered, similarity.index_select(1, index).squeeze(1))
    return torch.cat(chosen).sort().values


def fold_patch(features, deepstack, keep, units, threshold):
    """Fold each eligible feature into its closest representative using the same weights at every vision layer."""
    discarded = torch.ones(len(features), dtype=torch.bool, device=keep.device)
    discarded[keep] = False
    loose = discarded.nonzero(as_tuple=True)[0]
    if len(loose):
        cosine, nearest = (units[loose] @ units[keep].T).max(1)
        eligible = cosine > threshold
        eligible = eligible.nonzero(as_tuple=True)[0]
        members, rows, weights = loose[eligible], nearest[eligible], cosine[eligible]
    else:
        members = rows = keep[:0]
        weights = units.new_empty(0)
    mass = weights.new_ones(len(keep)).index_add_(0, rows, weights)

    def fold(values):
        values32 = values.float()
        total = values32[keep].clone()
        norms = total.norm(dim=-1)
        if len(members):
            others = values32[members]
            total.index_add_(0, rows, weights[:, None] * others)
            norms.index_add_(0, rows, weights * others.norm(dim=-1))
        mean = total / mass[:, None]
        return (F.normalize(mean, dim=-1) * (norms / mass)[:, None]).to(values.dtype)

    return fold(features), [fold(layer) for layer in deepstack], len(members)


@register("coverfold")
class CoverFold(Selector):
    """Select representatives independently of the query. The grid option ablates coverage."""

    step_quotas = True

    def __init__(self, gamma=0.4, kappa=0.5, tau=0.0, fold=True, coverage="greedy"):
        if not (0 <= gamma <= 1 and kappa >= 0 and -1 <= tau < 1):
            raise ValueError("CoverFold needs gamma in [0, 1], kappa >= 0 and tau in [-1, 1)")
        if coverage not in ("greedy", "grid") or fold not in (False, True):
            raise ValueError("coverage must be greedy or grid, fold must be boolean")
        self.gamma, self.kappa, self.tau = gamma, kappa, tau
        self.fold, self.coverage = bool(fold), coverage

    def select_patch(self, features, previous, count, deepstack=()):
        units = F.normalize(features.float(), dim=-1)
        # Reserve a representative before assigning the change quota.
        n_change = int(self.gamma * (count - 1) + 0.5) if previous is not None else 0
        changes = None
        if n_change:
            distance = (previous - features).float().norm(dim=-1)
            distance = distance / distance.max().clamp_min(1e-6)
            changes = distance.topk(n_change).indices
        if self.coverage == "grid":
            keep = grid(len(features), count, changes, features.device)
        else:
            norms = features.float().norm(dim=-1)
            weights = (norms / norms.mean().clamp_min(1e-6)).pow(self.kappa)
            keep = cover(units, weights, count, changes)
        if not self.fold:
            return keep, None, [], 0
        merged, deep, members = fold_patch(features, deepstack, keep, units, self.tau)
        return keep, merged, deep, members

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, cells = tokens.T, tokens.P
        if not 1 <= budget <= tokens.N:
            raise ValueError("the visual budget must fit the video and keep at least one token")
        counts = ctx.counts
        if counts is None:
            # Match the equal-weight allocation and its tie ordering on the inference device.
            base, extra = divmod(max(steps, budget), steps)
            counts = torch.full((steps,), base, device=tokens.feats.device)
            if extra:
                counts[torch.ones_like(counts, dtype=torch.float).topk(extra).indices] += 1
        elif len(counts) != steps or int(counts.sum()) != budget or bool(((counts < 0) | (counts > cells)).any()):
            raise ValueError("per-patch quotas must fit the picture and add up to the budget")
        indices, merged = [], []
        deep = [[] for _ in tokens.deepstack or ()]
        members = 0
        for t, count in enumerate(counts.tolist()):
            if not count:
                continue
            layers = [layer[t * cells:(t + 1) * cells] for layer in tokens.deepstack or ()]
            keep, features, folded_layers, n = self.select_patch(
                tokens.feats[t], tokens.feats[t - 1] if t else None, count, layers)
            indices.append(keep + t * cells)
            if self.fold:
                merged.append(features)
                for parts, layer in zip(deep, folded_layers):
                    parts.append(layer)
                members += n
        keep = torch.cat(indices)
        if not self.fold:
            return Selection(keep)
        return Selection(keep, torch.cat(merged), [torch.cat(parts) for parts in deep] if deep else None,
                         info={"merged": len(keep), "merge_members": round(members / len(keep), 3)})
