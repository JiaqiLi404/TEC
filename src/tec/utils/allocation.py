from __future__ import annotations

from typing import Sequence

import torch


def even_counts(frames: int, total: int) -> torch.Tensor:
    """As-even-as-possible per-frame counts; the remainder is spread evenly over time."""
    base, rem = divmod(total, frames)
    counts = torch.full((frames,), base, dtype=torch.long)
    if rem:
        counts[((torch.arange(rem, dtype=torch.float64) + 0.5) * frames / rem).floor().long()] += 1
    return counts


def step_counts(per_step: int, text: Sequence[int], ratio: float) -> torch.Tensor:
    """Charge timestamps as each step arrives and allocate the remaining visual budget causally."""
    counts, kept, visual, said = [], 0, 0, 0
    for tokens in text:
        visual, said = visual + int(per_step), said + int(tokens)
        total = max(kept, 1, min(visual, int(round((visual + said) * ratio)) - said))  # never fewer than before
        counts.append(min(total - kept, int(per_step)))
        kept += counts[-1]
    return torch.tensor(counts, dtype=torch.long)


def spread_positions(count: int, size: int) -> torch.Tensor:
    """``count`` evenly spaced indices in [0, size)."""
    return ((torch.arange(count, dtype=torch.float64) + 0.5) * size / count).floor().long()
