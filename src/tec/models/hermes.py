"""Select and summarize cache entries with HERMES."""

from __future__ import annotations

import torch
import torch.nn.functional as F

SHORT_RATIO, LONG_RATIO = 0.1, 0.3  # load_model's: short-term layers l < int(0.1 L), long-term l >= int((1 - 0.3) L)
LOCAL_QUESTION = ("Describe the current scene in detail, focusing on specific objects, fine-grained actions, and spatial "
                  "relationships.")
GLOBAL_QUESTION = ("Summarize the video narrative, identifying main characters, key events, timeline changes, and the overall "
                   "theme.")
MIXED_QUESTION = LOCAL_QUESTION + "; " + GLOBAL_QUESTION  # pseudo_forward's mixed question
GAMMA = {"short": 0.1, "mid": 0.3, "long": 0.4}  # the smoothing's weight of the next deeper layer, by the layer's own kind
QUESTION = {"short": LOCAL_QUESTION, "mid": MIXED_QUESTION, "long": GLOBAL_QUESTION}  # the attention each kind reads


def layer_kind(layer: int, layers: int) -> str:
    """Choose the HERMES cache policy for a layer."""
    short, long = int(layers * SHORT_RATIO), int(layers * (1 - LONG_RATIO))
    return "short" if layer < short else "long" if layer >= long else "mid"


def recency_mix(layer: int, layers: int) -> tuple[float, float]:
    """Combine importance and recency for each cached position."""
    kind = layer_kind(layer, layers)
    if kind == "short":
        return 1.0, 20.0
    if kind == "long":
        return 0.0, 0.0
    short, long = int(layers * SHORT_RATIO), int(layers * (1 - LONG_RATIO))
    progress = (layer - short) / (long - short)
    return 0.75 - 0.6 * progress, 20.0 - 12.0 * progress


def _minmax(values: torch.Tensor) -> torch.Tensor:
    return (values - values.min()) / (values.max() - values.min() + 1e-6)


def layer_score(attention: torch.Tensor, layer: int, layers: int, recency: bool = True) -> torch.Tensor:
    """Score positions using the layer's HERMES policy."""
    alpha, k = recency_mix(layer, layers)
    n = int(attention.shape[0])
    if recency:
        distance = (n - 1 - torch.arange(n, dtype=torch.float32, device=attention.device)) / max(n - 1, 1)
        near = _minmax(torch.exp(-k * distance))
    else:
        near = torch.zeros(n, dtype=torch.float32, device=attention.device)
    return _minmax(attention.float()) * (1 - alpha) + near * alpha


def smooth(scores: list[torch.Tensor]) -> list[torch.Tensor]:
    """Smooth importance across adjacent positions."""
    refined = [s.clone() for s in scores]
    for i in range(len(refined) - 2, -1, -1):
        gamma = GAMMA[layer_kind(i, len(refined))]
        deeper = refined[i + 1]
        if deeper.shape[0] != refined[i].shape[0]:
            deeper = F.interpolate(deeper.view(1, 1, -1), size=refined[i].shape[0], mode="linear",
                                   align_corners=False).view(-1)
        refined[i] = (1 - gamma) * refined[i] + gamma * deeper
    return refined


def kept_entries(score: torch.Tensor, budget: int, layer: int, layers: int) -> torch.Tensor:
    """Allocate visual cache slots while preserving text positions."""
    count = min(max(0, int(budget) - (layer_kind(layer, layers) == "long")), int(score.shape[0]))
    return torch.topk(score, count, sorted=False).indices.sort().values
