"""Implement the temporal grouping, spatial merging and language-model stages of HoliTom."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import Selection, Selector, register
from .flashvid import apportion
from .streaming import density_peaks


def static_windows(sims: torch.Tensor, tau: float, longest: int = 1024) -> tuple[list[tuple[int, int]], int]:
    """Find adjacent steps with stable spatial features."""
    steps = len(sims) + 1
    still = (sims > tau).long().cpu()
    removed = torch.zeros(steps, steps, dtype=torch.float64)  # [s, e]: places static over s..e, times e - s
    for s in range(steps - 1):
        static = torch.cumprod(still[s:], dim=0).sum(1).double()  # [T - 1 - s]: places static over s..s + 1 + i
        removed[s, s + 1:] = static * torch.arange(1, steps - s, dtype=torch.float64)
    removed = removed.tolist()
    best, first = [0.0] * steps, [0] * steps
    for i in range(steps):
        value, start = (best[i - 1] if i > 0 else 0.0), i
        for size in range(2, min(i + 1, longest) + 1):
            j = i - size
            candidate = (best[j] if j >= 0 else 0.0) + removed[j + 1][i]
            if candidate > value:
                value, start = candidate, j + 1
        best[i], first[i] = value, start
    segments, i = [], steps - 1
    while i >= 0:
        segments.append((first[i], i))
        i = first[i] - 1
    return segments[::-1], int(best[-1])


@register("holitom")
class HoliTom(Selector):
    """Merge stable visual content before pruning inside the language model."""

    needs_saliency = True

    def __init__(self, tau: float = 0.8, beta: float = 0.6, knn: int = 7, longest: int = 1024, layer: int = 23,
                 share: float = 0.5, layers: int = 36):
        if not 0.0 <= float(beta) <= 1.0 or int(knn) < 1 or int(longest) < 2 or not 0 <= int(layer) < int(layers) \
                or not 0.0 < float(share) <= 1.0:
            raise ValueError("beta in [0, 1], knn >= 1, longest >= 2, 0 <= layer < layers, share in (0, 1]")
        self.tau, self.beta, self.knn, self.longest = float(tau), float(beta), int(knn), int(longest)
        self.layer, self.share, self.layers = int(layer), float(share), int(layers)
        self.expansion = 1.0 if self.layer == 0 else self.layers / (self.layer + (self.layers - self.layer) * self.share)

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        if tokens.saliency is None:
            raise ValueError("holitom needs the vision tower's attention: engine.encode_video(video, saliency=True)")
        device = tokens.feats.device
        total = min(tokens.N, max(1, int(round(self.expansion * budget))))
        values = tokens.feats.reshape(steps, per, -1).float()
        units = F.normalize(values, dim=-1)
        sims = (units[1:] * units[:-1]).sum(-1)  # [T - 1, P]
        segments, removed = static_windows(sims, self.tau, self.longest)
        groups = []  # (start, end, places): a segment's static places (start < end) or a step's dynamic ones (start == end)
        for start, end in segments:
            static = (sims[start:end] > self.tau).all(0) if end > start else torch.zeros(per, dtype=torch.bool, device=device)
            if bool(static.any()):
                groups.append((start, end, static.nonzero().flatten()))
            for t in range(start, end + 1):
                groups.append((t, t, (~static).nonzero().flatten()))
        counts = apportion([len(places) for _, _, places in groups], total)
        saliency = tokens.saliency.float().to(device)
        deep = [layer.reshape(steps, per, -1).float() for layer in tokens.deepstack] if tokens.deepstack is not None else None
        keep, merged = [], {}  # merged: kept slot -> (feature, DeepStack features)
        for (start, end, places), count in zip(groups, counts):
            if count <= 0:
                continue
            if start == end:  # a step's dynamic tokens: the most attended ones, as they are
                keep.append(places[saliency[start, places].topk(count).indices] + start * per)
                continue
            means = values[start:end + 1, places].mean(0)  # a segment's static tokens: their means over its steps
            deep_means = [d[start:end + 1, places].mean(0) for d in deep] if deep is not None else []
            if count >= len(places):
                centres, nearest = torch.arange(len(places), device=device), torch.arange(len(places), device=device)
            else:
                centres, nearest = density_peaks(means, count, min(self.knn, count))
            for c, centre in enumerate(centres.tolist()):
                others = (nearest == c).nonzero().flatten()
                others = others[others != centre]
                parts = [means] + deep_means
                if len(others):
                    parts = [self.beta * x[centre] + (1.0 - self.beta) * x[others].mean(0) for x in parts]
                else:
                    parts = [x[centre] for x in parts]
                merged[int(places[centre]) + start * per] = (parts[0], parts[1:])
            keep.append(places[centres] + start * per)
        keep = torch.cat(keep).sort().values
        flat = tokens.feats.reshape(tokens.N, -1)
        out = flat[keep].clone()
        out_deep = [layer[keep].clone() for layer in tokens.deepstack] if tokens.deepstack is not None else None
        slot = {int(index): i for i, index in enumerate(keep.tolist())}
        for index, (feature, deep_features) in merged.items():
            out[slot[index]] = feature.to(out.dtype)
            for layer, value in zip(out_deep or [], deep_features):
                layer[slot[index]] = value.to(layer.dtype)
        late = None if self.layer == 0 else (self.layer, self.share, "merge")
        info = {"segments": len(segments), "removed": removed, "vision_kept": len(keep)}
        if late is not None:
            info["llm_kept"] = max(1, int(round(self.share * len(keep))))
        return Selection(keep, feats=out, deepstack=out_deep, late=late, info=info)
