"""Represent the features, prompts and predictions shared by the inference engines."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


TEC_READERS = ("text", "stamps", "markers", "visual", "all")


def readers_mask(readers: str, ids: torch.Tensor, is_video: torch.Tensor, staying: torch.Tensor,
                markers: tuple[int, int]) -> torch.Tensor:
    """Select the retained positions allowed to attend to discarded evidence."""
    if readers == "all":
        return staying
    if readers == "visual":
        return staying & is_video
    text = staying & ~is_video
    if readers == "text":
        return text
    marker = (ids == markers[0]) | (ids == markers[1])
    if readers == "stamps":
        return text & ~marker
    if readers == "markers":
        return text & marker
    raise ValueError(f"unknown TEC reader {readers!r}")


@dataclass
class VisualTokens:
    """Post-projector visual tokens of one video, laid out as time x space."""

    feats: torch.Tensor  # [T, P, D] in the LLM embedding space
    grid: tuple[int, int]  # tokens per frame (rows, cols); rows * cols == P
    times: torch.Tensor  # [T] timestamp (s) of each temporal step
    duration: float
    deepstack: list[torch.Tensor] | None = None  # per injected LLM layer: [T * P, D]
    saliency: torch.Tensor | None = None  # [T, P] attention each token receives in the vision tower's last layer (on request)

    @property
    def T(self) -> int:
        return self.feats.shape[0]

    @property
    def P(self) -> int:
        return self.feats.shape[1]

    @property
    def N(self) -> int:
        return self.feats.shape[0] * self.feats.shape[1]

    def prefix(self, steps: int, duration: float) -> "VisualTokens":
        """Cut the visual and auxiliary features to the visible prefix."""
        if not 0 < int(steps) <= self.T:
            raise ValueError("prefix: from one step to all of them")
        cut = int(steps) * self.P
        return VisualTokens(feats=self.feats[:steps], grid=self.grid, times=self.times[:steps], duration=float(duration),
                            deepstack=None if self.deepstack is None else [layer[:cut] for layer in self.deepstack],
                            saliency=None if self.saliency is None else self.saliency[:steps])


@dataclass
class Prompt:
    """Tokenized multimodal prompt for one (video, query) pair, before pruning."""

    input_ids: torch.Tensor  # [S]
    video_pos: torch.Tensor  # [N] index of every video token inside input_ids (time-major)
    position_ids: torch.Tensor  # [3, S] multimodal rotary positions of the unpruned sequence
    next_position: int  # rotary position of the first generated token
    query: str
    query_embeds: torch.Tensor  # [L, D] embedding-layer vectors of the query word pieces (model dtype, unnormalised)
    query_pooled: bool = False  # True when a long query was mean-pooled into a single vector (v1 rule)
    step_of_pos: torch.Tensor | None = None  # Temporal step per position, or -1 for template and question text.


@dataclass
class RunOutput:
    text: str
    token_ids: list[int]
    kept_tokens: int
    prefix_len: int
    timing: dict
    logprob: float  # sum of log-probs of the greedy answer
    token_logprobs: list[float] = field(default_factory=list)  # log-prob of every generated token
