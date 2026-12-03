"""Adapt published visual token selectors to a common budget and feature representation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..utils.allocation import even_counts, spread_positions
from .base import Selection, Selector, register


def _units(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


def _gaussians(x: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """STC-Pruner's similarity: a sum of Gaussian kernels of the squared distance at five scales."""
    distance = ((x - centre) ** 2).sum(-1)
    return sum(torch.exp(-distance / (2.0 * a)) for a in (0.125, 0.25, 0.5, 1.0, 2.0))


def _saliency(tokens) -> torch.Tensor:
    if tokens.saliency is None:
        raise ValueError("this selector needs the vision tower's attention: engine.encode_video(video, saliency=True)")
    return tokens.saliency


def _merged(tokens, keep: torch.Tensor, groups: dict[int, torch.Tensor], mode: str):
    """Apply merge assignments to both visual embeddings and DeepStack features."""
    def fold(values: torch.Tensor) -> torch.Tensor:
        out = values.clone()
        for slot, members in groups.items():
            rows = values[members].float()
            out[slot] = (rows.mean(0) if mode == "mean" else values[slot].float() + rows.mean(0)).to(values.dtype)
        return out[keep]

    flat = tokens.feats.reshape(tokens.N, -1)
    deep = [fold(layer) for layer in tokens.deepstack] if tokens.deepstack is not None else None
    return fold(flat), deep


def _quotas(ctx, budget: int) -> list[int]:
    return ctx.counts.tolist() if ctx.counts is not None else even_counts(ctx.tokens.T, budget).tolist()


@register("dtd")
class DTD(Selector):
    """Remove redundant visual features using changes from the previous step."""

    step_quotas = True

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        units = _units(tokens.feats)
        similar = (units[1:] * units[:-1]).sum(-1) if steps > 1 else units.new_zeros(0, per)  # [T - 1, P]
        if ctx.counts is not None:
            quotas = [min(per, int(count)) for count in ctx.counts.tolist()]
        else:
            first = min(per, budget)
            quotas = [first] + (even_counts(steps - 1, budget - first).tolist() if steps > 1 and budget > first
                                else [0] * (steps - 1))
        keep = [torch.arange(per, device=units.device) if quotas[0] == per
                else spread_positions(quotas[0], per).to(units.device)]
        for t, count in enumerate(quotas[1:], start=1):
            if count > 0:
                keep.append(similar[t - 1].topk(count, largest=False).indices + t * per)
        return Selection(torch.cat(keep).sort().values)


def density_peaks(x: torch.Tensor, count: int, knn: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign tokens to density-peak representatives."""
    n = len(x)
    if count >= n:
        index = torch.arange(n, device=x.device)
        return index, index
    distance = torch.cdist(x[None].float(), x[None].float())[0] / x.shape[1] ** 0.5
    density = torch.exp(-(distance.topk(min(knn, n), dim=1, largest=False).values ** 2).mean(1))
    order = torch.arange(n, device=x.device)
    denser = (density[None, :] > density[:, None]) | ((density[None, :] == density[:, None]) & (order[None, :] < order[:, None]))
    delta = torch.where(denser, distance, distance.max()).min(1).values
    centres = (delta * density).topk(count).indices.sort().values
    return centres, distance[:, centres].argmin(1)


@register("streamingtom")
class StreamingTOM(Selector):
    """Combine attention and token merging within the current step."""

    needs_saliency = True

    static_similarity = 0.9

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        saliency, units = _saliency(tokens), _units(tokens.feats)
        keep, groups, static_kept = [], {}, 0
        for t, count in enumerate(even_counts(steps, budget).tolist()):
            if count <= 0:
                continue
            static = (units[t] * units[t - 1]).sum(-1) > self.static_similarity if t > 0 else torch.zeros(per, dtype=torch.bool, device=units.device)
            still, moving = static.nonzero().flatten(), (~static).nonzero().flatten()
            k_still = int(round(count * len(still) / per))
            k_move = min(count - k_still, len(moving))
            k_still = count - k_move
            if k_move > 0:
                keep.append(moving[saliency[t][moving].topk(k_move).indices] + t * per)
            if k_still > 0:
                centres, nearest = density_peaks(tokens.feats[t][still], k_still)
                for c, centre in enumerate(centres.tolist()):
                    groups[int(still[centre]) + t * per] = still[nearest == c] + t * per
                keep.append(still[centres] + t * per)
                static_kept += k_still
        keep = torch.cat(keep).sort().values
        feats, deep = _merged(tokens, keep, groups, "mean")
        return Selection(keep, feats=feats, deepstack=deep, info={"static_share": round(static_kept / max(len(keep), 1), 4)})


@register("stcpruner")
class STCPruner(Selector):
    """Select visual tokens using the STC-Pruner score."""

    step_quotas = True

    def select(self, ctx, budget):
        tokens = ctx.tokens
        per = tokens.P
        memory, keep = [], []
        for t, count in enumerate(_quotas(ctx, budget)):
            count = min(int(count), per)
            x = tokens.feats[t].float()
            width = max(1, int(x.shape[1] * 0.5))
            x = x[:, x.var(0, unbiased=False).topk(width, largest=False).indices]
            memory.append(x.mean(0))
            if count <= 0:
                continue
            units = F.normalize(x, dim=-1)
            history = F.normalize(torch.stack(memory).mean(0), dim=0)
            score = _gaussians(units, units.mean(0)) + _gaussians(units, history)
            picked = score.topk(count, largest=False).indices
            keep.append(picked + t * per)
        return Selection(torch.cat(keep).sort().values)


@register("novacov")
class NovaCov(Selector):
    """Select a diverse set of representatives for each visual step."""

    step_quotas = True

    bank_capacity = 512
    half_life = 16.0
    match_threshold = 0.9
    update_rate = 0.1
    coverage_weight = 0.1
    novelty_weight = 0.9
    minimum_weight = 0.2

    def _choose(self, units: torch.Tensor, history: torch.Tensor, count: int) -> list[int]:
        n = len(units)
        cover = (units @ units.t()).clamp(0.0, 1.0)  # [i, j]
        novelty = 1.0 - history  # Equal novelty scores share their mean rank.
        rank = ((novelty[None, :] < novelty[:, None]).sum(1) + 0.5 * ((novelty[None, :] == novelty[:, None]).sum(1) - 1)).float()
        weight = self.minimum_weight + (1.0 - self.minimum_weight) * rank / max(n - 1, 1)
        covered = units.new_zeros(n)
        free = torch.ones(n, dtype=torch.bool, device=units.device)
        chosen = []
        for _ in range(min(count, n)):
            after = torch.maximum(covered[:, None], cover)
            gain = self.coverage_weight * (weight[:, None] * (after - covered[:, None])).sum(0) \
                + self.novelty_weight * ((after - history[:, None]).clamp_min(0.0) - (covered - history).clamp_min(0.0)[:, None]).sum(0)
            j = int(torch.argmax(gain.masked_fill(~free, -float("inf"))))
            chosen.append(j)
            free[j] = False
            covered = after[:, j]
        return sorted(chosen)

    def select(self, ctx, budget):
        tokens = ctx.tokens
        per = tokens.P
        units = _units(tokens.feats)
        bank = units.new_zeros(0, units.shape[-1])
        stamp = units.new_zeros(0)
        hits = units.new_zeros(0)
        keep = []
        for t, count in enumerate(_quotas(ctx, budget)):
            x = units[t]
            if len(bank):
                decay = torch.pow(2.0, -(t - stamp) / self.half_life)
                history = ((x @ bank.t()).clamp(0.0, 1.0) * decay[None]).max(1).values
            else:
                history = x.new_zeros(per)
            chosen = self._choose(x, history, count) if count > 0 else []
            keep += [i + t * per for i in chosen]
            for i in chosen:
                v = x[i]
                if len(bank):
                    sims = bank @ v
                    j = int(torch.argmax(sims))
                    if float(sims[j]) > self.match_threshold:
                        bank[j] = F.normalize((1.0 - self.update_rate) * bank[j] + self.update_rate * v, dim=0)
                        stamp[j], hits[j] = float(t), hits[j] + 1.0
                        continue
                bank = torch.cat([bank, v[None]])
                stamp = torch.cat([stamp, stamp.new_tensor([float(t)])])
                hits = torch.cat([hits, hits.new_tensor([1.0])])
            while len(bank) > self.bank_capacity:
                j = int(torch.argmin(torch.pow(2.0, -(t - stamp) / self.half_life) * torch.log1p(hits)))
                rest = torch.arange(len(bank), device=bank.device) != j
                bank, stamp, hits = bank[rest], stamp[rest], hits[rest]
        return Selection(torch.tensor(sorted(keep), dtype=torch.long, device=units.device), info={"bank": len(bank)})


@register("visionzip")
class VisionZip(Selector):
    """Keep high-attention tokens and merge the remainder into contextual tokens."""

    needs_saliency = True
    step_quotas = True

    def __init__(self, dominant: int = 54, contextual: int = 10):
        if int(dominant) < 1 or int(contextual) < 0:
            raise ValueError("dominant >= 1, contextual >= 0")
        self.dominant, self.contextual = int(dominant), int(contextual)

    def select(self, ctx, budget):
        tokens = ctx.tokens
        per = tokens.P
        saliency, units = _saliency(tokens), _units(tokens.feats)
        keep, groups = [], {}
        for t, count in enumerate(_quotas(ctx, budget)):
            if count <= 0:
                continue
            k_ctx = count - int(round(count * self.dominant / (self.dominant + self.contextual)))
            dominant = saliency[t].topk(count - k_ctx).indices
            keep.append(dominant + t * per)
            rest = torch.ones(per, dtype=torch.bool, device=units.device)
            rest[dominant] = False
            rest = rest.nonzero().flatten()
            if k_ctx <= 0 or len(rest) == 0:
                continue
            local = torch.arange(0, len(rest), max(1, len(rest) // k_ctx), device=units.device)[:k_ctx]
            targets = rest[local]
            others = rest[~torch.isin(torch.arange(len(rest), device=units.device), local)]
            keep.append(targets + t * per)
            if len(others):
                nearest = (units[t][others] @ units[t][targets].t()).argmax(1)
                for c, target in enumerate(targets.tolist()):
                    members = others[nearest == c]
                    if len(members):
                        groups[target + t * per] = members + t * per
        keep = torch.cat(keep).sort().values
        feats, deep = _merged(tokens, keep, groups, "plus")
        return Selection(keep, feats=feats, deepstack=deep)


@register("tome")
class ToMe(Selector):
    """Merge similar tokens by bipartite matching until the step fits its budget."""

    step_quotas = True

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        dev = tokens.feats.device
        values = tokens.feats.reshape(steps, per, -1).float()
        keep, groups = [], {}
        for t, count in enumerate(_quotas(ctx, budget)):
            if count <= 0:
                continue
            sums, sizes = values[t].clone(), torch.ones(per, device=dev)  # per cluster, at its surviving token's index
            owner = torch.arange(per, device=dev)  # the surviving token every original token is merged into
            active = torch.arange(per, device=dev)
            while len(active) > count:
                a, b = active[0::2], active[1::2]
                means = sums / sizes[:, None]
                score, best = (_units(means[a]) @ _units(means[b]).t()).max(dim=1)
                r = min(len(active) - count, len(a))
                merged = score.argsort(descending=True)[:r]
                src, dst = a[merged], b[best[merged]]
                sums.index_add_(0, dst, sums[src])
                sizes.index_add_(0, dst, sizes[src])
                target = torch.arange(per, device=dev)
                target[src] = dst
                owner = target[owner]
                stays = torch.ones(len(a), dtype=torch.bool, device=dev)
                stays[merged] = False
                active = torch.cat([a[stays], b]).sort().values
            clusters = torch.argsort(owner, stable=True).split(torch.bincount(owner, minlength=per).tolist())
            for i in active.tolist():
                keep.append(i + t * per)
                if len(clusters[i]) > 1:  # its original tokens, in index order
                    groups[i + t * per] = clusters[i] + t * per
        keep = torch.tensor(sorted(keep), dtype=torch.long, device=dev)
        feats, deep = _merged(tokens, keep, groups, "mean")
        return Selection(keep, feats=feats, deepstack=deep, info={"merged_slots": len(groups)})


@register("divprune")
class DivPrune(Selector):
    """Select diverse visual tokens by their distances."""

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        units = _units(tokens.feats.reshape(steps, per, -1))
        keep = []
        for t, count in enumerate(even_counts(steps, budget).tolist()):
            if count <= 0:
                continue
            distance = 1.0 - units[t] @ units[t].t()
            picked = [int(torch.topk(distance, min(2, per), dim=0, largest=False).values[-1].argmax())]
            for _ in range(min(count, per) - 1):
                score = distance[picked].min(dim=0).values
                score[picked] = -1.0
                picked.append(int(score.argmax()))
            keep.extend(i + t * per for i in sorted(picked))
        return Selection(torch.tensor(sorted(keep), dtype=torch.long, device=tokens.feats.device))


@register("fastvid")
class FastVID(Selector):
    """Keep salient features and merge nearby tokens into context representatives."""

    needs_saliency = True

    context_fraction = 0.4
    minimum_center_weight = 0.6

    def select(self, ctx, budget):
        tokens = ctx.tokens
        steps, per = tokens.T, tokens.P
        saliency, units = _saliency(tokens), _units(tokens.feats)
        values = tokens.feats.reshape(steps, per, -1)
        deep = [layer.reshape(steps, per, -1) for layer in tokens.deepstack] if tokens.deepstack is not None else None
        keep, replaced = [], {}  # replaced: global slot -> (members' local indices, weight of the slot itself)
        for t, count in enumerate(even_counts(steps, budget).tolist()):
            if count <= 0:
                continue
            k_ctx = min(max(int(count * self.context_fraction), 1), per // 2) if count > 1 else 0
            salient = saliency[t].topk(count - k_ctx).indices
            keep.append(salient + t * per)
            rest = torch.ones(per, dtype=torch.bool, device=units.device)
            rest[salient] = False
            rest = rest.nonzero().flatten()
            if k_ctx <= 0 or len(rest) == 0:
                continue
            centres, _ = density_peaks(values[t][rest], min(k_ctx, len(rest)))
            targets = rest[centres]
            keep.append(targets + t * per)
            others = rest[~torch.isin(torch.arange(len(rest), device=units.device), centres)]
            if len(others):
                nearest = (units[t][others] @ units[t][targets].t()).argmax(1)
                for c, target in enumerate(targets.tolist()):
                    members = others[nearest == c]
                    if len(members):
                        replaced[target + t * per] = (members, max(1.0 / (len(members) + 1), self.minimum_center_weight))
        keep = torch.cat(keep).sort().values

        def fold(layers):  # [T, P, D] -> the kept slots, the context tokens replaced
            flat = layers.reshape(steps * per, -1)
            out = flat.clone()
            for slot, (members, w) in replaced.items():
                t = slot // per
                mean = layers[t][members].float().mean(0)
                out[slot] = (w * flat[slot].float() + (1 - w) * mean).to(flat.dtype)
            return out[keep]

        return Selection(keep, feats=fold(values), deepstack=[fold(layer) for layer in deep] if deep is not None else None)
