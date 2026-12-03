"""Select tokens with FlashVID and prune again inside the language model."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..utils.allocation import even_counts
from .base import Selection, Selector, register
from .streaming import density_peaks


def dyseg(frames: torch.Tensor, threshold: float, minimum: int) -> list[tuple[int, int]]:
    """Group adjacent steps into segments according to visual changes."""
    steps = len(frames)
    if steps < 2:
        return [(0, steps)]
    units = F.normalize(frames.float(), dim=-1)
    transition = (units[1:] * units[:-1]).sum(-1)
    cuts = (transition < threshold).nonzero().flatten()
    if len(cuts) + 1 < minimum:
        others = transition.masked_fill(transition < threshold, 1.0)
        more = others.topk(min(minimum - len(cuts) - 1, len(others)), largest=False).indices
        cuts = torch.cat([cuts, more]).unique()
    edges = [0] + (cuts + 1).tolist() + [steps]
    return list(zip(edges[:-1], edges[1:]))


def calibrated_max_min(units: torch.Tensor, weight: torch.Tensor, count: int) -> torch.Tensor:
    """Choose complementary representatives by their distances."""
    n = len(units)
    distance = (1.0 - units @ units.t()) * weight[None, :]
    picked = [int(torch.topk(distance, min(2, n), dim=0, largest=False).values[-1].argmax())]
    for _ in range(min(count, n) - 1):
        score = distance[picked].min(dim=0).values
        score[picked] = -float("inf")
        picked.append(int(score.argmax()))
    return torch.tensor(picked, dtype=torch.long, device=units.device)


def apportion(sizes: list[int], total: int) -> list[int]:
    """Distribute the quota by largest remainder, breaking ties in temporal order."""
    whole = sum(sizes)
    if total >= whole:
        return list(sizes)
    exact = [size * total / whole for size in sizes]
    parts = [int(math.floor(x)) for x in exact]
    for i in sorted(range(len(sizes)), key=lambda i: (parts[i] - exact[i], i))[:total - sum(parts)]:
        parts[i] += 1
    return parts


@register("flashvid")
class FlashVID(Selector):
    """Select visual features and prune again inside the language model."""

    needs_saliency = True

    def __init__(self, alpha: float = 0.7, temporal: float = 0.8, segment: float = 0.9, segments: int = 4,
                 expansion: float = 1.25, layer: int = 28, llm_ratio: float = 0.1):
        if not 0.0 <= float(alpha) <= 1.0 or int(segments) < 1 or float(expansion) <= 0.0 or int(layer) < 1 \
                or not 0.0 < float(llm_ratio) <= 1.0:
            raise ValueError("alpha in [0, 1], segments >= 1, expansion > 0, layer >= 1, llm_ratio in (0, 1]")
        self.alpha, self.temporal, self.segment, self.segments = float(alpha), float(temporal), float(segment), int(segments)
        self.expansion, self.layer, self.llm_ratio = float(expansion), int(layer), float(llm_ratio)

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        if tokens.saliency is None:
            raise ValueError("flashvid needs the vision tower's attention: engine.encode_video(video, saliency=True)")
        device = tokens.feats.device
        total = min(tokens.N, max(1, int(round(self.expansion * budget))))
        quota = even_counts(steps, total).tolist()
        chosen = [min(q, math.ceil(q * self.alpha)) for q in quota]
        values = tokens.feats.reshape(steps, per, -1).float()
        units = F.normalize(values, dim=-1)
        saliency = tokens.saliency.float().to(device)
        adts = torch.zeros(steps, per, dtype=torch.bool, device=device)
        for t in range(steps):
            if chosen[t]:
                adts[t, calibrated_max_min(units[t], saliency[t], chosen[t])] = True
        trees, groups, keep = values.clone(), {}, [adts.flatten().nonzero().flatten()]
        segments = dyseg(values.mean(1), self.segment, self.segments)
        for start, stop in segments:
            share = sum(quota[start:stop]) - sum(chosen[start:stop])
            if share <= 0:
                continue
            roots = self._trees(units[start:stop], trees[start:stop], ~adts[start:stop], sum(quota[start:stop]))
            roots &= ~adts[start:stop]
            for offset, count in enumerate(apportion(roots.sum(1).tolist(), share)):
                t = start + offset
                rest = roots[offset].nonzero().flatten()
                if count <= 0:
                    continue
                if count >= len(rest):
                    centres, nearest = torch.arange(len(rest), device=device), torch.arange(len(rest), device=device)
                else:
                    centres, nearest = density_peaks(trees[t][rest], count, min(count, 7))
                for c, centre in enumerate(centres.tolist()):
                    groups[int(rest[centre]) + t * per] = rest[nearest == c] + t * per
                keep.append(rest[centres] + t * per)
        keep = torch.cat(keep).sort().values
        flat, means = tokens.feats.reshape(tokens.N, -1), trees.reshape(tokens.N, -1)
        out = flat.clone()
        for slot, members in groups.items():
            out[slot] = means[members].mean(0).to(out.dtype)
        deep = [layer[keep] for layer in tokens.deepstack] if tokens.deepstack is not None else None
        late = max(1, int(round(self.llm_ratio * len(keep))))
        return Selection(keep, feats=out[keep], deepstack=deep, late=(self.layer, self.llm_ratio),
                         info={"llm_kept": late, "segments": len(segments)})

    def _trees(self, units: torch.Tensor, trees: torch.Tensor, free: torch.Tensor, bound: int) -> torch.Tensor:
        """Group related features across steps before selecting representatives."""
        frames, per = free.shape
        if frames < 2:
            return torch.ones_like(free)
        sims = units[1:] @ units[:-1].transpose(1, 2)  # [F - 1, P, P]: a step's tokens against the step before's
        sims = sims.masked_fill(~free[1:, :, None], -1.0).masked_fill(~free[:-1, None, :], -1.0)
        best, anchor = sims.max(-1)
        best = torch.cat([best.new_full((1, per), -1.0), best])  # the segment's first step links to nothing
        anchor = torch.cat([anchor.new_zeros(1, per), anchor])
        linked = best > self.temporal
        if int((~linked).sum()) < bound:
            spare = frames * per - bound
            linked = best > max(float(best.flatten().topk(spare).values[-1]), -1.0 + 1e-6) if spare > 0 \
                else torch.zeros_like(linked)
        sizes = torch.ones(frames, per, dtype=trees.dtype, device=trees.device)
        for f in range(frames - 1, 0, -1):
            moving = linked[f]
            if bool(moving.any()):
                trees[f - 1].index_add_(0, anchor[f][moving], trees[f][moving])
                sizes[f - 1].index_add_(0, anchor[f][moving], sizes[f][moving])  # Accumulate subtree sizes to normalize each root.
        roots = ~linked
        trees[roots] = trees[roots] / sizes[roots][:, None]
        return roots
