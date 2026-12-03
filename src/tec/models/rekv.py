"""Encode video into blocks and retrieve relevant evidence at each language-model layer."""

from __future__ import annotations

import torch

REKV_INIT = "<|im_start|>system \nYou are a helpful assistant.<|im_end|><|im_start|>user "
REKV_LOCAL = 15000  # Recent positions visible during video encoding.
REKV_TOPK = 64  # Maximum blocks retrieved per layer.
REKV_NEW_TOKENS = 16
LETTERS = "ABCDEFGH"


def retrieval_blocks(owner: torch.Tensor, steps: int, kept: torch.Tensor | None = None):
    """Group prompt positions into the opening text and one ordered block per video step."""
    opening = (owner < 0).nonzero(as_tuple=True)[0]
    if not len(opening) or int(opening[-1]) != len(opening) - 1:
        raise ValueError("the prompt must open with text and then hold only the video's steps")
    visible = (owner >= 0) & (owner < steps)
    if kept is not None:
        visible &= kept
    rows = visible.nonzero(as_tuple=True)[0]
    step_ids = owner[rows]
    counts = torch.bincount(step_ids, minlength=steps).tolist()
    # Keep the original token order within a step, including steps with no retained tokens.
    rows = rows[torch.argsort(step_ids, stable=True)]
    return opening, list(rows.split(counts))


def rekv_tail(question: str, options: list[str], think_block: bool = False) -> str:
    """Format the question, choices and answer prefix."""
    choices = "\n".join(f"({LETTERS[i]}) {option}" for i, option in enumerate(options))
    query = f"Question: {question}\nOptions:\n{choices}\nOnly give the best option."
    return f"\n{query}<|im_end|><|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if think_block else "") + "Best option: ("


def rekv_grounding_tail(question: str, think_block: bool = False) -> str:
    """Append the grounding request and open the assistant turn."""
    return f"\n{question.strip()}<|im_end|><|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if think_block else "")


def rekv_text_tail(text: str, think_block: bool = False) -> str:
    """Append a free-text question and open the assistant turn."""
    return f"{text}<|im_end|><|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if think_block else "")


def rekv_choice(text: str, n_options: int) -> int | None:
    """Extract the answer letter using ReKV's decoding convention."""
    text = text.strip()
    if ")" in text:
        letter = text[text.index(")") - 1: text.index(")")]
    else:
        letter = text[0] if text else "A"
    return LETTERS.index(letter) if letter and letter in LETTERS[:n_options] else None


def window_start(n_init: int, past: int, n_local: int) -> int:
    """The first stream token after the opening that a block arriving after ``past`` tokens may still see (the first ``n_init``
    tokens are the opening, always seen)."""
    return max(int(n_init), int(past) - int(n_local) + 1)


def window_mask(n_init: int, past: int, count: int, n_local: int, dtype: torch.dtype, device=None) -> torch.Tensor:
    """Restrict attention to the initial prompt and the visible sliding window."""
    start = window_start(n_init, past, n_local)
    keys = torch.cat([torch.arange(n_init), torch.arange(start, past), torch.arange(past, past + count)]).to(device)
    query = torch.arange(past, past + count, device=device)[:, None]
    seen = (keys[None] <= query) & ((keys[None] < n_init) | (query - keys[None] < n_local))
    mask = torch.zeros(1, 1, count, len(keys), dtype=dtype, device=device)
    return mask.masked_fill(~seen[None, None], torch.finfo(dtype).min)


def comp_window_mask(n_init: int, past: int, stay: torch.Tensor, lent: int, readable: torch.Tensor, n_local: int,
                     dtype: torch.dtype, device=None) -> torch.Tensor:
    """Let eligible readers see discarded evidence within the TEC window."""
    stay, readable = stay.to(device), readable.to(device)
    count = len(stay)
    start = window_start(n_init, past, n_local)
    query = past + torch.cumsum(stay.long(), 0) - stay.long()  # a row's stream position (a transient one: the next staying's)
    stream = torch.cat([torch.arange(n_init), torch.arange(start, past)]).to(device)
    sees_stream = (stream[None] <= query[:, None]) & ((stream[None] < n_init) | (query[:, None] - stream[None] < n_local))
    reads_lent = ~stay | readable
    causal = torch.ones(count, count, dtype=torch.bool, device=device).tril()
    sees_block = causal & (stay[None, :] | reads_lent[:, None])
    seen = torch.cat([sees_stream, reads_lent[:, None].expand(count, int(lent)), sees_block], dim=1)
    mask = torch.zeros(1, 1, count, seen.shape[1], dtype=dtype, device=device)
    return mask.masked_fill(~seen[None, None], torch.finfo(dtype).min)


class WindowCache:
    """Keep the initial prompt and recent video positions available during streaming."""

    def __init__(self, n_init: int, n_local: int = REKV_LOCAL, offload: bool = True, reach: int = 0, exit: int = 0,
                 deferred: bool = False):
        self.n_init, self.n_local, self.offload = int(n_init), int(n_local), bool(offload)
        self.reach, self.exit, self.deferred = int(reach), int(exit), bool(deferred)
        self.lent: dict[int, list[tuple[int, torch.Tensor, torch.Tensor]]] = {}  # layer -> (block, keys, values)
        self.block, self.stay = -1, None
        self.opening_k: dict[int, torch.Tensor] = {}  # layer -> keys
        self.opening_v: dict[int, torch.Tensor] = {}
        self.recent_k: dict[int, torch.Tensor] = {}  # the stream after the opening from recent_start on
        self.recent_v: dict[int, torch.Tensor] = {}
        self.recent_start: dict[int, int] = {}
        self.blocks_k: dict[int, list[torch.Tensor]] = {}  # layer -> per block
        self.blocks_v: dict[int, list[torch.Tensor]] = {}
        self.past = 0

    def begin(self, past: int, stay: torch.Tensor | None = None) -> None:
        self.past, self.stay = int(past), stay
        if self.past >= self.n_init:
            self.block += 1
            for layer, entries in self.lent.items():  # what this block may no longer read
                self.lent[layer] = [entry for entry in entries if entry[0] >= self.block - self.reach]

    def lent_length(self, layer_idx: int) -> int:
        return sum(int(entry[1].shape[-2]) for entry in self.lent.get(layer_idx, []))

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int, cache_kwargs=None):
        if self.past < self.n_init:  # the opening
            self.opening_k[layer_idx], self.opening_v[layer_idx] = key, value
            self.recent_k[layer_idx], self.recent_v[layer_idx] = key[:, :, :0], value[:, :, :0]
            self.recent_start[layer_idx] = self.n_init
            self.blocks_k[layer_idx], self.blocks_v[layer_idx] = [], []
            return key, value
        start = window_start(self.n_init, self.past, self.n_local)
        drop = max(start - self.recent_start[layer_idx], 0)  # what no later block can see either
        lending = self.stay is not None and layer_idx < self.exit and key.shape[-2] == len(self.stay)
        staying_k = key[:, :, self.stay] if lending else key
        staying_v = value[:, :, self.stay] if lending else value
        window_k, window_v = self.recent_k[layer_idx][:, :, drop:], self.recent_v[layer_idx][:, :, drop:]
        self.recent_k[layer_idx] = torch.cat([window_k, staying_k], dim=-2)
        self.recent_v[layer_idx] = torch.cat([window_v, staying_v], dim=-2)
        self.recent_start[layer_idx] += drop
        if not self.deferred:  # a deferred block is stored by settle
            self._store(layer_idx, staying_k, staying_v)
        entries = self.lent.get(layer_idx, []) if layer_idx < self.exit else []
        keys = torch.cat([self.opening_k[layer_idx], window_k] + [entry[1] for entry in entries] + [key], dim=-2)
        values = torch.cat([self.opening_v[layer_idx], window_v] + [entry[2] for entry in entries] + [value], dim=-2)
        if lending:
            self.lent.setdefault(layer_idx, []).append((self.block, key[:, :, ~self.stay], value[:, :, ~self.stay]))
        return keys, values

    def _store(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor) -> None:
        kept = (lambda t: t.to("cpu")) if self.offload else (lambda t: t)
        self.blocks_k[layer_idx].append(kept(key))
        self.blocks_v[layer_idx].append(kept(value))

    def _span(self, layer_idx: int, start: int, stop: int) -> tuple[int, int]:
        at, to = int(start) - self.recent_start[layer_idx], int(stop) - self.recent_start[layer_idx]
        if at < 0 or to > self.recent_k[layer_idx].shape[-2]:
            raise ValueError("WindowCache: those stream positions are not in the window")
        return at, to

    def window(self, layer_idx: int, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys and values the window holds of the stream positions ``start``..``stop``-1."""
        at, to = self._span(layer_idx, start, stop)
        return self.recent_k[layer_idx][:, :, at:to], self.recent_v[layer_idx][:, :, at:to]

    def settle(self, layer_idx: int, start: int, stop: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Replace a completed block with its retained rows in the window and retrieval store."""
        at, to = self._span(layer_idx, start, stop)
        for held, rows in ((self.recent_k, key), (self.recent_v, value)):
            held[layer_idx] = torch.cat([held[layer_idx][:, :, :at], rows, held[layer_idx][:, :, to:]], dim=-2)
        self._store(layer_idx, key, value)


class ReadCache:
    """Supply each layer with its own retrieved keys and values."""

    def __init__(self, keys, values, store: bool):
        index = lambda part: dict(part) if isinstance(part, dict) else dict(enumerate(part))  # noqa: E731
        self.keys, self.values, self.store = index(keys), index(values), bool(store)

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int, cache_kwargs=None):
        keys = torch.cat([self.keys[layer_idx], key], dim=-2)
        values = torch.cat([self.values[layer_idx], value], dim=-2)
        if self.store:
            self.keys[layer_idx], self.values[layer_idx] = keys, values
        return keys, values

    def length(self, layer_idx: int) -> int:
        return int(self.keys[layer_idx].shape[-2])


def block_scores(reps: torch.Tensor, query_mean: torch.Tensor) -> torch.Tensor:
    """Score video blocks for question-time retrieval."""
    blocks, kv_heads, dim = reps.shape
    query = query_mean.float().reshape(kv_heads, -1, dim).sum(1)  # a key head meets the sum of its group's queries
    return (reps.float() * query[None]).sum((1, 2))


def retrieve(scores: torch.Tensor, topk: int = REKV_TOPK) -> torch.Tensor:
    """Select the highest-scoring blocks and return them in video order."""
    if len(scores) <= int(topk):
        return torch.arange(len(scores), device=scores.device)
    return scores.topk(int(topk)).indices.sort().values
