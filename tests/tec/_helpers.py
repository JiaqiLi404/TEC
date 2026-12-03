"""Synthetic fixtures shared by the CPU tests."""

import torch

from src.tec.models.base import Prompt, VisualTokens
from src.tec.selection import SelectionContext


def make_ctx(t=6, rows=4, cols=5, d=16, seed=0, correlated=False):
    gen = torch.Generator().manual_seed(seed)
    feats = torch.randn(t, rows * cols, d, generator=gen)
    if correlated:  # video-like: a shared scene component keeps neighbouring frames similar
        feats = feats + 3.0 * torch.randn(1, 1, d, generator=gen) + torch.randn(t, 1, d, generator=gen).cumsum(0) * 0.3
    tokens = VisualTokens(feats=feats, grid=(rows, cols), times=torch.arange(t, dtype=torch.float64) + 0.5,
                          duration=float(t), deepstack=[torch.randn(t * rows * cols, d, generator=gen)])
    prompt = Prompt(input_ids=torch.zeros(1, dtype=torch.long), video_pos=torch.zeros(1, dtype=torch.long),
                    position_ids=torch.zeros(3, 1, dtype=torch.long), next_position=1, query="q",
                    query_embeds=torch.randn(3, d, generator=gen))
    return SelectionContext(tokens=tokens, prompt=prompt)
