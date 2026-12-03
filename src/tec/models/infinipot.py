"""Score and evict visual cache entries with InfiniPot-V."""

from __future__ import annotations

import torch

TAR_RATIO = 0.5  # tar_ratio: TaR's share of the budget (the paper's alpha); VaN fills the rest
RECENT_RATIO = 0.25  # query_ratio: TaR's recent frames (kept whole, compared with), a share of the frames in the cache
RELEASED_BLOCK, RELEASED_KEPT = 32, 24  # the released block_size, compress_frame_num: the cap |M|, the target |C| in frames


def block_steps(budget: int, per_step: int) -> int:
    """Choose how many steps to process between cache evictions."""
    return max(1, round(budget * (RELEASED_BLOCK - RELEASED_KEPT) / (RELEASED_KEPT * per_step)))


def tar_scores(keys: torch.Tensor, places: torch.Tensor, recent: torch.Tensor, per_step: int) -> torch.Tensor:
    """Combine relevance and redundancy before pruning a block."""
    units = keys.float() / (keys.float().norm(dim=-1, keepdim=True) + 1e-9)
    heads, _, dim = units.shape
    spread = places[..., None].expand(-1, -1, dim)
    sums = units.new_zeros(heads, per_step, dim).scatter_add_(1, spread, units * recent[..., None])
    counts = units.new_zeros(heads, per_step).scatter_add_(1, places, recent.float())
    return -(units * (sums / counts.clamp_min(1.0)[..., None]).gather(1, spread)).sum(-1)


def compress(keys: torch.Tensor, values: torch.Tensor, index: torch.Tensor, per_step: int,
             budget: int) -> tuple[torch.Tensor, int]:
    """Choose cached entries separately for each layer and key-value head."""
    steps, places = index // per_step, index % per_step
    recent = steps > int(steps.max()) - max(1, int(index.shape[1] // per_step * RECENT_RATIO))
    share = budget - round((1 - TAR_RATIO) * budget)
    held = recent.sum(1)
    room = (share - held).clamp_min(0)  # the older tokens TaR keeps in each head
    top = tar_scores(keys, places, recent, per_step).masked_fill(recent, -float("inf")).topk(int(room.max()), dim=1).indices
    picked = torch.arange(top.shape[1], device=top.device)[None] < room[:, None]
    forced = recent | torch.zeros_like(recent).scatter(1, top, picked)
    van = values.float().norm(dim=-1)
    chosen = (van + forced * (van.max() + 1)).topk(budget, dim=1).indices.sort(dim=1).values
    most = int(held.max())
    return chosen, 2 if most > budget else int(most > share)


def compress_step(keys: torch.Tensor, values: torch.Tensor, places: torch.Tensor, quota: int, per_step: int,
                  following: torch.Tensor | None = None, following_places: torch.Tensor | None = None) -> torch.Tensor:
    """Keep the current step's share before storing it as a retrieval block."""
    heads, n = keys.shape[:2]
    if not 0 <= int(quota) <= n:
        raise ValueError("compress_step: the quota is from 0 to the step's visual tokens")
    van = values.float().norm(dim=-1)
    if following is None:
        return van.topk(int(quota), dim=1).indices.sort(dim=1).values
    share = int(quota) - round((1 - TAR_RATIO) * int(quota))
    recent = torch.zeros(heads, n + following.shape[1], dtype=torch.bool, device=keys.device)
    recent[:, n:] = True
    at = torch.cat([places, following_places]).to(keys.device).expand(heads, -1)
    top = tar_scores(torch.cat([keys, following], dim=1), at, recent, per_step)[:, :n].topk(share, dim=1).indices
    forced = torch.zeros(heads, n, dtype=torch.bool, device=keys.device).scatter(1, top, True)
    return (van + forced * (van.max() + 1)).topk(int(quota), dim=1).indices.sort(dim=1).values
