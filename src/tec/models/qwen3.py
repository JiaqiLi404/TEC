"""Run Qwen3-VL on timestamped video with TEC and the streaming baselines."""

from __future__ import annotations

import contextlib
import os
import re
import time

import torch

from ..utils.allocation import even_counts
from ..video.loading import VideoFrames
from . import hermes
from .base import TEC_READERS, Prompt, RunOutput, VisualTokens, readers_mask
from .cache import PACKED_ATTENTION, host_cache, packed_attention, packed_cache, rounded_cache
from .infinipot import block_steps, compress, compress_step
from .rekv import (
    REKV_INIT, REKV_LOCAL, REKV_NEW_TOKENS, REKV_TOPK, ReadCache, WindowCache, block_scores,
    comp_window_mask, rekv_grounding_tail, rekv_tail, rekv_text_tail, retrieval_blocks, retrieve, window_mask, window_start,
)

GROUNDING_PROMPT = (  # SemVID v1's grounding question
    "Give you a textual query: {query}.\n"
    "When does the described content occur in the video?\n"
    "Please return the final timestamps in seconds directly in one sentence.\n"
)
GROUNDING_PROMPTS = {
    "v1": GROUNDING_PROMPT,
    "timechat": "Localize the visual content described by the given textual query '{query}' in the video, and output the "
                "start and end timestamps in seconds.\n",
    "ewb": "[Video Temporal Grounding]\nYou are watching a {dur:.0f}-second long video.\nPlease find the moment described by "
           "the following question, determining its starting and ending times. The format should be: 'The event happens in "
           "the start time - end time'. For example, The event 'person turn a light on' happens in the 24.3 - 30.4 seconds. "
           "Now I will give you the question: \"{query}\"\nPlease return its start time and end time.",
}


VIT_CHUNK = int(os.environ.get("TEC_VIT_CHUNK", os.environ.get("SEMVID2_VIT_CHUNK", 128)))
FAST_STEPS = 60  # Group untimed steps for the host-offload latency baseline.
REFOLD_ROWS = 2048  # Limit rows per batch when HoliTom re-encodes merged blocks.


def stamp_text(tokens: VisualTokens, step: int, style: str = "time") -> str:
    """Render the sampled timestamp or the fixed timestamp for the control."""
    text = f"<{float(tokens.times[step]):.1f} seconds>"
    if style == "time":
        return text
    if style == "zero":
        return re.sub(r"[0-9]", "0", text)
    raise ValueError(f"unknown timestamp style '{style}'")


def video_chunks(input_ids: torch.Tensor, vision_end_id: int) -> list[tuple[int, int]]:
    """Separate the video prompt into successive timestamped steps."""
    ends = (input_ids == vision_end_id).nonzero(as_tuple=True)[0].tolist()
    return [(start, end + 1) for start, end in zip([0] + [e + 1 for e in ends[:-1]], ends)]


def _causal(prefix: int, count: int, dtype: torch.dtype, device) -> torch.Tensor:
    """Expose the cached prefix and apply causal attention within the current block."""
    mask = torch.zeros(1, 1, count, prefix + count, dtype=dtype, device=device)
    mask[..., prefix:] = torch.full((count, count), torch.finfo(dtype).min, dtype=dtype, device=device).triu(1)
    return mask


def unread(mask: torch.Tensor, readers: torch.Tensor, leaving: torch.Tensor) -> torch.Tensor:
    """Mask discarded visual evidence from selected readers."""
    rows, cols = readers.nonzero(as_tuple=True)[0], leaving.nonzero(as_tuple=True)[0]
    if len(rows) and len(cols):
        mask[0, 0, rows[:, None], cols[None, :]] = torch.finfo(mask.dtype).min
    return mask


def holitom_fold(x: torch.Tensor, rows: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    """Combine dropped hidden states with their nearest retained features."""
    if len(others) == 0:
        return x
    units = torch.nn.functional.normalize(x, dim=-1)
    target = (units[others] @ units[rows].t()).argmax(1)  # [others] -> rows
    taken = torch.bincount(target, minlength=len(rows))
    order = torch.sort(target, stable=True).indices  # by chosen row, then by position
    rank = torch.empty_like(target)
    rank[order] = torch.arange(len(target), device=x.device) - (torch.cumsum(taken, 0) - taken)[target[order]]
    new = x.clone()
    new[rows] = x[rows] * torch.pow(2.0, -taken.double()).float()[:, None]
    new.index_add_(0, rows[target], x[others] * torch.pow(2.0, -(taken[target] - rank).double()).float()[:, None])
    return new


def attention_received(attn, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, position_embeddings) -> torch.Tensor:
    """Measure attention received by visual tokens in the vision tower."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

    n = hidden_states.shape[0]
    query, key, _ = attn.qkv(hidden_states).reshape(n, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb_vision(query, key, cos, sin)
    bounds = cu_seqlens.tolist()
    received = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        q, k = query[start:stop].transpose(0, 1).float(), key[start:stop].transpose(0, 1).float()  # [heads, m, d]
        received.append(torch.softmax(q @ k.transpose(1, 2) * attn.scaling, dim=-1).mean(dim=(0, 1)))
    return torch.cat(received)


class Qwen3Engine:
    MODEL_CLASS = "Qwen3VLForConditionalGeneration"
    stamps = "time"

    def __init__(self, model_path: str, *, device: str = "cuda", dtype: str = "bfloat16", attn: str = "sdpa",
                 query_token_max: int = 50, prompt: str = "v1", stamps: str = "time"):
        if stamps not in ("time", "zero"):
            raise ValueError(f"unknown timestamp style {stamps!r}")
        import transformers
        from transformers import AutoProcessor

        self.model = getattr(transformers, self.MODEL_CLASS).from_pretrained(
            str(model_path), dtype=getattr(torch, dtype), attn_implementation=attn, local_files_only=True
        ).eval()
        self.model.to(device)
        self.model_path = str(model_path)
        self.processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.device = torch.device(device)
        # Close the thinking prefix to elicit the grounding answer directly.
        self.stop_thinking = "thinking" in str(model_path).lower()
        self.template_kwargs = {}
        self.grounding_prompt = GROUNDING_PROMPTS[prompt]
        self.stamps = stamps
        self.query_token_max = query_token_max
        cfg = self.model.config
        self.video_token_id = cfg.video_token_id
        self._special_ids = {getattr(cfg, name, None) for name in (
            "image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")}
        self._special_ids |= {self.tokenizer.bos_token_id, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        self._special_ids.discard(None)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tokenizer.eos_token_id}
        self.lm = self.model.model.language_model
        self.embed = self.model.get_input_embeddings()
        self.patch_size = cfg.vision_config.patch_size
        self.merge = cfg.vision_config.spatial_merge_size

    @torch.inference_mode()
    def encode_video(self, video: VideoFrames, saliency: bool = False) -> VisualTokens:
        """Encode temporal patches in chunks and collect the features needed by the selectors."""
        processed = self.processor.video_processor(
            videos=[video.frames], video_metadata=[video.metadata], do_resize=False, do_sample_frames=False,
            return_tensors="pt")
        pixels, grid_thw = processed["pixel_values_videos"], processed["video_grid_thw"]  # the patches stay in host memory
        t, h, w = (int(x) for x in grid_thw[0])
        rows, cols = h // self.merge, w // self.merge
        received, hook = [], None
        if saliency:
            hook = self.model.model.visual.blocks[-1].attn.register_forward_hook(
                lambda module, args, kwargs, output: received.append(attention_received(
                    module, args[0] if args else kwargs["hidden_states"], kwargs["cu_seqlens"], kwargs["position_embeddings"])),
                with_kwargs=True)
        parts = []
        try:  # Each temporal patch has independent vision attention, so it can be encoded in chunks.
            for first in range(0, t, VIT_CHUNK):
                steps = min(VIT_CHUNK, t - first)
                parts.append(self._video_features(pixels[first * h * w:(first + steps) * h * w].to(self.device),
                                                  torch.tensor([[steps, h, w]], device=self.device)))
        finally:
            if hook is not None:
                hook.remove()
        embeds = torch.cat([part[0] for part in parts])
        deepstack = [torch.cat(layer) for layer in zip(*(part[1] for part in parts))] if parts[0][1] is not None else None
        times = video.step_times()
        if len(times) != t:
            raise ValueError(f"temporal grid {t} disagrees with {len(times)} sampled steps")
        # Pool the consecutive vision patches that form each language-model token.
        token_saliency = torch.cat(received).view(t, rows * cols, self.merge * self.merge).mean(-1) if saliency else None
        return VisualTokens(feats=embeds.view(t, rows * cols, -1), grid=(rows, cols), times=times, duration=video.duration,
                            deepstack=deepstack, saliency=token_saliency)

    def _video_features(self, pixels: torch.Tensor, grid_thw: torch.Tensor):
        """([N, D] the video's tokens in the LLM embedding space, the DeepStack features per injected layer or None)."""
        embeds, deepstack = self.model.model.get_video_features(pixels, grid_thw)
        return embeds[0], list(deepstack)

    def _video_text(self, tokens):
        proc = self.processor
        frame = proc.vision_start_token + proc.video_token * tokens.P + proc.vision_end_token
        return "".join(stamp_text(tokens, i, self.stamps) + frame for i in range(tokens.T))

    def render_text(self, user_text: str, tokens: VisualTokens) -> str:
        """Replace the video placeholder in the chat template with timestamped visual tokens."""
        content = [{"type": "video"}, {"type": "text", "text": user_text}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True, **self.template_kwargs)
        if self.stop_thinking:
            text += "</think>"
        proc = self.processor
        marker = f"{proc.vision_start_token}{proc.video_token}{proc.vision_end_token}"
        parts = text.split(marker)
        if len(parts) != 2:
            raise ValueError("chat template must contain exactly one video placeholder")
        return parts[0] + self._video_text(tokens) + parts[1]

    @torch.inference_mode()
    def build_prompt(self, tokens: VisualTokens, query: str) -> Prompt:
        """The prompt of a grounding question about the video (the engine's grounding prompt with ``query``; a template that
        states the video's length reads ``tokens.duration``)."""
        text = self.render_text(self.grounding_prompt.format(query=query, dur=float(tokens.duration)), tokens)
        return self._prompt(self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device),
                            tokens, query)

    @property
    def _rekv_think_block(self):
        return self.stop_thinking or self.template_kwargs.get("enable_thinking") is False

    def _retrieval_prompt(self, tokens, query, tail):
        # ReKV tokenizes the video, opening and question separately.
        parts = (REKV_INIT, self._video_text(tokens), tail)
        ids = [self.tokenizer(part, add_special_tokens=False, return_tensors="pt").input_ids for part in parts]
        return self._prompt(torch.cat(ids, dim=1).to(self.device), tokens, query)

    @torch.inference_mode()
    def rekv_prompt(self, tokens: VisualTokens, question: str, options: list[str]) -> Prompt:
        tail = rekv_tail(question, options, think_block=self._rekv_think_block)
        return self._retrieval_prompt(tokens, question, tail)

    @torch.inference_mode()
    def rekv_grounding_prompt(self, tokens: VisualTokens, query: str) -> Prompt:
        question = self.grounding_prompt.format(query=query, dur=float(tokens.duration))
        return self._retrieval_prompt(tokens, query, rekv_grounding_tail(question, think_block=self._rekv_think_block))

    @torch.inference_mode()
    def rekv_text_prompt(self, tokens: VisualTokens, text: str) -> Prompt:
        return self._retrieval_prompt(tokens, text, rekv_text_tail(text, think_block=self._rekv_think_block))

    def _prompt(self, input_ids: torch.Tensor, tokens: VisualTokens, query: str) -> Prompt:
        """The ``Prompt`` of the tokenised text ``input_ids`` [1, S] around ``tokens``."""
        video_pos = (input_ids[0] == self.video_token_id).nonzero(as_tuple=True)[0]
        if len(video_pos) != tokens.N:
            raise ValueError(f"{len(video_pos)} video placeholders for {tokens.N} visual tokens")
        rows, cols = tokens.grid
        grid_thw = torch.tensor([[tokens.T, rows * self.merge, cols * self.merge]], device=self.device)
        position_ids, _ = self._rope_index(input_ids, grid_thw)
        vectors, pooled = self.query_embeds(query)
        return Prompt(input_ids=input_ids[0], video_pos=video_pos, position_ids=position_ids[:, 0],
                      next_position=int(position_ids.max()) + 1, query=query,
                      query_embeds=vectors, query_pooled=pooled,
                      step_of_pos=self._step_ownership(input_ids[0], tokens))

    def _rope_index(self, input_ids: torch.Tensor, grid_thw: torch.Tensor):
        """The multimodal rotary positions [3, 1, S] of the prompt (and the model's position delta)."""
        return self.model.model.get_rope_index(input_ids, None, grid_thw, attention_mask=torch.ones_like(input_ids))

    def _step_ownership(self, ids: torch.Tensor, tokens: VisualTokens) -> torch.Tensor:
        """Map every position of a step's block (timestamp text .. vision end) to its step index."""
        cfg = self.model.config
        starts = (ids == cfg.vision_start_token_id).nonzero(as_tuple=True)[0]
        ends = (ids == cfg.vision_end_token_id).nonzero(as_tuple=True)[0]
        owner = torch.full_like(ids, -1)
        if len(starts) != tokens.T or len(ends) != tokens.T:
            return owner
        listed = ids.tolist()
        stamps: dict[str, list[int]] = {}
        for step in range(tokens.T):
            text = stamp_text(tokens, step, self.stamps)
            if text not in stamps:
                stamps[text] = self.tokenizer(text, add_special_tokens=False).input_ids
            stamp, start = stamps[text], int(starts[step])
            begin = start - len(stamp)
            if begin < 0 or listed[begin:start] != stamp:
                begin = start  # unexpected tokenisation: leave this timestamp as ordinary text
            owner[begin:int(ends[step]) + 1] = step
        return owner

    @torch.inference_mode()
    def query_embeds(self, query: str) -> tuple[torch.Tensor, bool]:
        """Embedding-layer query vectors, as in v1: per word piece if short, mean-pooled otherwise."""
        table = self.embed.weight.device
        ids = self.tokenizer(query, add_special_tokens=True, return_tensors="pt").input_ids[0].to(table)
        valid = torch.tensor([int(i) not in self._special_ids for i in ids], device=table)
        vectors = self.embed(ids)[valid] if valid.any() else self.embed(ids)
        pooled = vectors.shape[0] > self.query_token_max
        if pooled:
            vectors = vectors.mean(0, keepdim=True)
        return vectors.to(self.device), pooled

    def _positions(self, start: int, length: int) -> torch.Tensor:
        return torch.arange(start, start + length, device=self.device).view(1, 1, -1).expand(3, 1, -1)

    def _lm_forward(self, embeds: torch.Tensor, positions: torch.Tensor, cache=None, start: int = 0, **kwargs):
        """The language model on ``embeds`` [1, n, D] at ``positions`` [3, 1, n], on top of ``cache`` (``start`` positions)."""
        return self.lm(inputs_embeds=embeds, position_ids=positions, past_key_values=cache, use_cache=True,
                       cache_position=torch.arange(start, start + embeds.shape[1], device=self.device), **kwargs)

    def _logprobs(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.model.lm_head(hidden).float(), dim=-1)

    def _video_part(self, prompt: Prompt) -> tuple[torch.Tensor, int]:
        """([S] bool, the visual token positions; the first position after the video - after its last visual token and the
        last step's marker text)."""
        is_video = torch.zeros(prompt.input_ids.shape[0], dtype=torch.bool, device=self.device)
        is_video[prompt.video_pos] = True
        owner = prompt.step_of_pos.to(self.device) if prompt.step_of_pos is not None else torch.full_like(prompt.input_ids, -1)
        return is_video, int(torch.nonzero(is_video | (owner >= 0))[-1]) + 1

    @torch.inference_mode()
    def run(self, tokens: VisualTokens, prompt: Prompt, keep: torch.Tensor | None = None, *,
            feats: torch.Tensor | None = None, deepstack: list[torch.Tensor] | None = None,
            max_new_tokens: int = 64, draft: list[int] | None = None, memory: dict | None = None,
            late: tuple[int, float] | None = None) -> RunOutput:
        """Generate a grounding answer from retained features or a stream cache."""
        n = tokens.N
        dev = self.device
        keep = torch.arange(n, device=dev) if keep is None else keep.to(dev)
        ndim = 3 if memory is not None and memory["rows"].ndim == 3 else 1  # infinipot_memory: per layer and key-value head
        if keep.ndim != ndim or keep.shape[-1] == 0 or int(keep.min()) < 0 or int(keep.max()) >= n \
                or bool((keep[..., 1:] <= keep[..., :-1]).any()):
            raise ValueError("keep must be a non-empty, strictly increasing index vector into the visual tokens (one per layer "
                             "and key-value head with a memory of infinipot_memory)")
        timing = {}
        self._sync()
        tick = time.perf_counter()
        packed = bool(memory and memory.get("triton"))
        with self._late_pruning(prompt, keep, memory, late), self._withdrawn(prompt, memory, late), \
                self._attention(packed):
            if memory is not None:
                cache, first, prefix_len = self._continue(memory, prompt, keep)
            else:
                cache, first, prefix_len = self._prefill(tokens, prompt, keep, feats, deepstack)
            self._sync()
            timing["prefill_s"] = time.perf_counter() - tick
            tick = time.perf_counter()
            generated, token_logprobs, passes = self._greedy(first, cache, prefix_len, prompt.next_position,
                                                             max_new_tokens, draft)
        self._sync()
        timing["decode_s"] = time.perf_counter() - tick
        timing["decode_passes"] = passes
        text = self.tokenizer.decode([t for t in generated if t not in self.eos_ids], skip_special_tokens=True)
        return RunOutput(text=text, token_ids=generated, kept_tokens=int(keep.shape[-1]), prefix_len=prefix_len,
                         timing=timing, logprob=float(sum(token_logprobs)), token_logprobs=token_logprobs)

    @contextlib.contextmanager
    def _attention(self, packed):
        """Apply the attention implementation selected for this stream."""
        config = self.lm.config
        before = config._attn_implementation
        if packed:
            from transformers import AttentionInterface

            AttentionInterface.register(PACKED_ATTENTION, packed_attention)
            config._attn_implementation = PACKED_ATTENTION
        try:
            yield
        finally:
            config._attn_implementation = before

    @contextlib.contextmanager
    def _late_pruning(self, prompt: Prompt, keep: torch.Tensor, memory: dict | None, late: tuple[int, float] | None):
        """Hide or merge visual positions at the baseline's chosen language-model layer."""
        if late is None:
            yield None
            return
        if self.MODEL_CLASS != Qwen3Engine.MODEL_CLASS:
            raise NotImplementedError("the late pruning reads a softmax attention layer: Qwen3-VL only")
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

        lm, dev, layer = self.lm, self.device, int(late[0])
        merge = len(late) > 2 and late[2] == "merge"
        if not 0 < layer < len(lm.layers) or not 0.0 < float(late[1]) <= 1.0 or late[2:] not in ((), ("merge",)):
            raise ValueError("late is (layer, share[, 'merge']): a layer after the first and a share in (0, 1]")
        if merge and memory is not None:
            raise NotImplementedError("HoliTom's merge changes the video's hidden states: one prefill of video and question")
        is_video = torch.zeros(prompt.input_ids.shape[0], dtype=torch.bool, device=dev)
        is_video[prompt.video_pos] = True
        if memory is None:  # the pruned prompt, in order: the text and the kept visual tokens
            held = ~is_video
            held[prompt.video_pos[keep]] = True
            visual = is_video[held].nonzero(as_tuple=True)[0]
        else:  # the memory's rows, then the prompt after the video
            visual = is_video[memory["rows"].to(dev)].nonzero(as_tuple=True)[0]
        count = min(len(visual), max(1, int(round(float(late[1]) * len(visual)))))
        chosen = {}

        def choose(attn, args, kwargs, output):  # once, in the prefill: the last position's attention in this layer
            if "kept" in chosen:
                return
            query = attn.q_norm(attn.q_proj(kwargs["hidden_states"][:, -1:]).view(1, 1, -1, attn.head_dim)).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            query = apply_rotary_pos_emb(query, query, cos[:, -1:], sin[:, -1:])[0]
            keys = repeat_kv(kwargs["past_key_values"].layers[layer - 1].keys, attn.num_key_value_groups)
            weights = torch.softmax(query.float() @ keys.float().transpose(2, 3) * attn.scaling, dim=-1)[0, :, 0].mean(0)
            chosen["kept"] = visual[weights[visual].topk(count).indices].sort().values
            chosen["hidden"] = visual[~torch.isin(visual, chosen["kept"])]

        def fold(block, args, kwargs):  # HoliTom, once, in the prefill: the hidden visual tokens into the chosen ones
            if "folded" in chosen:
                return None
            chosen["folded"] = True
            states = args[0] if args else kwargs["hidden_states"]
            if len(chosen["hidden"]) == 0:
                return None
            states = holitom_fold(states[0].float(), chosen["kept"], chosen["hidden"]).to(states.dtype)[None]
            if args:
                return (states,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = states
            return args, kwargs

        def hide(block, args, kwargs):  # from ``layer`` on: the causal mask without the visual tokens not chosen
            states = args[0] if args else kwargs["hidden_states"]
            mask = _causal(int(kwargs["cache_position"][0]), states.shape[1], states.dtype, dev)
            mask[..., chosen["hidden"]] = torch.finfo(states.dtype).min
            kwargs["attention_mask"] = mask
            return args, kwargs

        hooks = [lm.layers[layer - 1].self_attn.register_forward_hook(choose, with_kwargs=True)]
        if merge:
            hooks.append(lm.layers[layer].register_forward_pre_hook(fold, with_kwargs=True))
        hooks += [lm.layers[i].register_forward_pre_hook(hide, with_kwargs=True) for i in range(layer, len(lm.layers))]
        try:
            yield chosen
        finally:
            for hook in hooks:
                hook.remove()

    @contextlib.contextmanager
    def _withdrawn(self, prompt: Prompt, memory: dict | None, late):
        """Stop all visual tokens at the layer chosen for the withdrawal control."""
        if memory is None or memory.get("withdrawn") is None:
            yield
            return
        if late is not None:
            raise ValueError("a withdrawn memory takes no late pruning")
        dev = self.device
        is_video = torch.zeros(prompt.input_ids.shape[0], dtype=torch.bool, device=dev)
        is_video[prompt.video_pos] = True
        visual = is_video[memory["rows"].to(dev)].nonzero(as_tuple=True)[0]  # their columns in the cache

        def hide(block, args, kwargs):
            states = args[0] if args else kwargs["hidden_states"]
            mask = _causal(int(kwargs["cache_position"][0]), states.shape[1], states.dtype, dev)
            mask[..., visual] = torch.finfo(states.dtype).min
            kwargs["attention_mask"] = mask
            return args, kwargs

        hooks = [self.lm.layers[i].register_forward_pre_hook(hide, with_kwargs=True)
                 for i in range(int(memory["withdrawn"]), len(self.lm.layers))]
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()

    def _prefill(self, tokens: VisualTokens, prompt: Prompt, keep: torch.Tensor, feats, deepstack):
        """Run the retained prompt once to cache the prefix and predict the first answer token."""
        n, dev = tokens.N, self.device
        is_video = torch.zeros(prompt.input_ids.shape[0], dtype=torch.bool, device=dev)
        is_video[prompt.video_pos] = True
        kept_mask = ~is_video
        kept_mask[prompt.video_pos[keep]] = True
        embeds = self.embed(prompt.input_ids)
        visual = tokens.feats.reshape(n, -1)[keep] if feats is None else feats
        embeds = embeds.clone()
        embeds[prompt.video_pos[keep]] = visual.to(embeds.dtype)
        embeds = embeds[kept_mask][None]
        positions = prompt.position_ids[:, kept_mask][:, None]
        prefix_len = embeds.shape[1]
        kwargs = {}
        if tokens.deepstack is not None:
            layers = [d[keep] for d in tokens.deepstack] if deepstack is None else deepstack
            kwargs = {"visual_pos_masks": is_video[kept_mask][None], "deepstack_visual_embeds": layers}
        out = self._lm_forward(embeds, positions, None, 0, **kwargs)
        return out.past_key_values, self._logprobs(out.last_hidden_state[:, -1])[0], prefix_len

    def _rows(self, prompt: Prompt, is_video: torch.Tensor, end: int, keep: torch.Tensor) -> torch.Tensor:
        """Locate the text and retained visual positions in the original prompt."""
        held = ~is_video[:end]
        chosen = prompt.video_pos[keep.to(self.device)]
        held[chosen[chosen < end]] = True
        return torch.nonzero(held)[:, 0]

    @staticmethod
    def _memory(cache, prompt: Prompt, rows: torch.Tensor, end: int, keep: torch.Tensor) -> dict:
        """Package the cached positions a question can read."""
        return {"cache": cache, "rows": rows, "end": int(end), "keep": keep.clone(), "ids": prompt.input_ids[rows].clone()}

    @torch.inference_mode()
    def stream_memory(self, tokens: VisualTokens, prompt: Prompt, keep: torch.Tensor, window: int | None = None,
                      feed: str = "all", on_step=None, comp: tuple[int, int] | None = None,
                      readers: str = "text", delay: int = 0, flush: bool = False,
                      blind: tuple[int, int] | None = None, offload: bool = False,
                      fast: int = 0, kv_quant: int | None = None, triton: bool = False,
                      withdraw: bool = False) -> dict:
        """Advance the video step by step and consolidate discarded evidence into retained positions."""
        from transformers import DynamicCache

        dev, lm = self.device, self.lm
        keep = keep.to(dev)
        if window is not None and int(window) < 0:
            raise ValueError("stream_memory: window is a number of steps >= 0, or None")
        if feed not in ("all", "kept"):
            raise ValueError("stream_memory: feed is all or kept")
        if comp is not None and (feed != "all" or not 0 <= int(comp[0]) < int(comp[1]) <= len(lm.layers)):
            raise ValueError("stream_memory: comp is a layer range a < b in the model, with every token fed")
        if readers not in TEC_READERS or (readers != "text" and comp is None):
            raise ValueError(f"stream_memory: readers is one of {TEC_READERS}, with comp")
        if int(delay) < 0 or (delay and (comp is None or window is None)) or (flush and not delay):
            raise ValueError("stream_memory: delay is a number of steps >= 0, with comp and a window (flush with a delay)")
        if blind is not None and (comp is not None or not 0 <= int(blind[0]) < int(blind[1]) <= len(lm.layers)):
            raise ValueError("stream_memory: blind is a layer range a < b in the model, without comp")
        if (offload or fast) and (int(fast) < 0 or window is not None or comp is not None or blind is not None):
            raise ValueError("stream_memory: offload and fast (>= 0) take a plain stream: no window, comp or blind")
        if triton and (kv_quant is None or blind is not None or delay
                       or (comp is not None and (readers != "all" or int(comp[0]) != 0))):
            raise ValueError("stream_memory: packed attention requires kv_quant and a causal stream with all retained positions reading")
        if kv_quant is not None and (int(kv_quant) not in ((16, 8, 4) if triton else (8, 4))
                                     or (offload and not (triton and int(kv_quant) == 16))):
            raise ValueError("stream_memory: kv_quant is 8 or 4 (16 with triton), without offload (but "
                             "16 with triton)")
        if withdraw and (comp is None or int(comp[1]) >= len(lm.layers) or triton or kv_quant is not None):
            raise ValueError("stream_memory: withdraw takes comp ending below the last layer, in the masked stream (no "
                             "triton or kv_quant)")
        exiting = comp is not None and int(comp[1]) < len(lm.layers)
        is_video, end = self._video_part(prompt)
        chunks = video_chunks(prompt.input_ids[:end], self.model.config.vision_end_token_id)
        if len(chunks) != tokens.T or chunks[-1][1] != end:
            raise ValueError("stream_memory: the prompt's steps do not match the visual tokens")
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.device, embeds.dtype)
        kept = torch.zeros(prompt.input_ids.shape[0], dtype=torch.bool, device=dev)
        kept[prompt.video_pos[keep]] = True
        token_of = torch.full((prompt.input_ids.shape[0],), -1, dtype=torch.long, device=dev)
        token_of[prompt.video_pos] = torch.arange(tokens.N, device=dev)
        deep = tokens.deepstack
        rows = self._rows(prompt, is_video, end, keep)
        if offload:  # Reserve host buffers for the video and answer together.
            cache = host_cache(int(prompt.input_ids.shape[0]) + 1024)
        elif triton:
            cache = packed_cache(int(kv_quant)) if int(kv_quant) in (8, 4) else DynamicCache()
        elif kv_quant is not None:
            cache = rounded_cache(int(kv_quant))
        else:
            cache = DynamicCache()
        held = torch.empty(0, dtype=torch.long, device=dev)  # the prompt positions in the cache, in order
        upper = torch.empty(0, dtype=torch.long, device=dev)  # exiting: the positions in the layers from comp[1] on

        def evict(held, gone, layers=None):  # [len(held)] bool: those positions leave every layer (or those layers)
            if not bool(gone.any()):
                return held
            stay = (~gone).nonzero(as_tuple=True)[0]
            layers = range(len(cache.layers)) if layers is None else layers
            if hasattr(cache, "drop"):
                cache.drop(layers, gone)
            else:
                for layer in [cache.layers[i] for i in layers]:
                    layer.keys, layer.values = layer.keys[:, :, stay], layer.values[:, :, stay]
            return held[stay]

        markers = (self.model.config.vision_start_token_id, self.model.config.vision_end_token_id)
        fast = min(int(fast), len(chunks))
        blocks = [(min(first + FAST_STEPS, fast) - 1, (chunks[first][0], chunks[min(first + FAST_STEPS, fast) - 1][1]))
                  for first in range(0, fast, FAST_STEPS)] + list(enumerate(chunks))[fast:]
        for step, (start, stop) in blocks:  # step: the block's last step
            tick = time.perf_counter()
            fed = torch.arange(start, stop, device=dev)
            if feed == "kept":
                fed = fed[~is_video[start:stop] | kept[start:stop]]
            past, count = int(len(held)), len(fed)
            hidden = embeds[None, fed]
            positions = prompt.position_ids[:, None, fed]
            mask = _causal(past, count, embeds.dtype, dev)
            layer_masks = None
            if comp is not None:
                staying = ~(is_video[fed] & ~kept[fed])
                reading = readers_mask(readers, prompt.input_ids[fed], is_video[fed], staying, markers)
                seen = torch.cat([held, fed])
                leaving = is_video[seen] & ~kept[seen]
                opened = unread(mask.clone(), staying & ~reading, leaving)
                if delay and not (flush and step == len(chunks) - 1):  # too recent for the readers: fewer than ``delay`` steps
                    opened = unread(opened, reading, leaving & (prompt.step_of_pos.to(dev)[seen] > step - int(delay)))
                closed = unread(mask, staying, leaving)
                layer_masks = [opened if int(comp[0]) <= i < int(comp[1]) else closed for i in range(len(lm.layers))]
            elif blind is not None:  # the text reads no visual token in layers blind[0]..blind[1]-1
                seen = torch.cat([held, fed])
                dark = unread(mask.clone(), ~is_video[fed], is_video[seen])
                layer_masks = [dark if int(blind[0]) <= i < int(blind[1]) else mask for i in range(len(lm.layers))]
            rotary = lm.rotary_emb(hidden, positions)
            order = torch.arange(past, past + count, device=dev)
            visual = is_video[fed]
            live = torch.arange(count, device=dev)
            with self._attention(triton):
                for index, layer in enumerate(lm.layers):
                    if exiting and index == int(comp[1]):  # Release discarded rows above the last TEC layer.
                        live = (~is_video[fed] if withdraw else ~(is_video[fed] & ~kept[fed])).nonzero(as_tuple=True)[0]
                        hidden, positions, layer_masks = hidden[:, live], positions[:, :, live], None
                        rotary = (rotary[0][:, live], rotary[1][:, live])
                        mask = _causal(len(upper), len(live), embeds.dtype, dev)
                        order = torch.arange(len(upper), len(upper) + len(live), device=dev)
                    hidden = layer(hidden, attention_mask=mask if layer_masks is None else layer_masks[index],
                                   position_ids=positions[0], past_key_values=cache, cache_position=order,
                                   position_embeddings=rotary)
                    if deep is not None and index < len(deep) and bool(visual[live].any()):
                        own = deep[index][token_of[fed[live]][visual[live]]]
                        hidden = lm._deepstack_process(hidden, visual[live][None], own)
            held = torch.cat([held, fed])
            if exiting:
                upper = torch.cat([upper, fed[~is_video[fed] if withdraw else ~(is_video[fed] & ~kept[fed])]])
            if window is not None and step >= int(window) + int(delay):
                old_start, old_stop = chunks[step - int(window) - int(delay)]
                held = evict(held, (held >= old_start) & (held < old_stop) & is_video[held] & ~kept[held],
                             range(int(comp[1])) if exiting else None)
            if on_step is not None:
                self._sync()
                on_step(step, time.perf_counter() - tick, int(len(held)))
        held = evict(held, ~torch.isin(held, rows), range(int(comp[1])) if exiting else None)
        if exiting:
            upper = evict(upper, ~torch.isin(upper, rows), range(int(comp[1]), len(lm.layers)))
        if not torch.equal(held, rows) or (exiting and not torch.equal(upper, rows[~is_video[rows]] if withdraw else rows)):
            raise RuntimeError("stream_memory: the cache does not hold the positions it should")
        if withdraw:  # Pad withdrawn visual positions to align the cache across layers.
            text = (~is_video[rows]).nonzero(as_tuple=True)[0]
            for layer in cache.layers[int(comp[1]):]:
                for name in ("keys", "values"):
                    part = getattr(layer, name)
                    whole = part.new_zeros(part.shape[0], part.shape[1], len(rows), part.shape[3])
                    whole[:, :, text] = part
                    setattr(layer, name, whole)
        return {**self._memory(cache, prompt, rows, end, keep), "triton": bool(triton),
                "kv_quant": None if kv_quant is None else int(kv_quant), "withdrawn": int(comp[1]) if withdraw else None}

    @torch.inference_mode()
    def infinipot_memory(self, tokens: VisualTokens, prompt: Prompt, budget: int, block: int | None = None,
                         on_step=None) -> dict:
        """Compress the cache after each InfiniPot-V block."""
        from transformers import DynamicCache

        dev, lm = self.device, self.lm
        if not 0 < int(budget) <= tokens.N:
            raise ValueError("infinipot_memory: the budget is a number of visual tokens from 1 to N")
        block = block_steps(int(budget), tokens.P) if block is None else int(block)
        if block < 1:
            raise ValueError("infinipot_memory: a block is at least one step")
        is_video, end = self._video_part(prompt)
        chunks = video_chunks(prompt.input_ids[:end], self.model.config.vision_end_token_id)
        if len(chunks) != tokens.T or chunks[-1][1] != end:
            raise ValueError("infinipot_memory: the prompt's steps do not match the visual tokens")
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.device, embeds.dtype)
        token_of = torch.full((prompt.input_ids.shape[0],), -1, dtype=torch.long, device=dev)
        token_of[prompt.video_pos] = torch.arange(tokens.N, device=dev)
        deep, layers, heads = tokens.deepstack, len(lm.layers), lm.config.num_key_value_heads
        cache = DynamicCache()
        rows = torch.empty(layers, heads, 0, dtype=torch.long, device=dev)  # each layer's and head's cached positions, in order
        plain = [embeds.new_empty(heads, 0, lm.config.head_dim) for _ in lm.layers]  # their visual keys before the rotation
        captured, visual_held = [], 0
        info = {"block": block, "compressions": 0, "recent_over_tar": 0, "recent_over_budget": 0}

        def squeeze(i):  # layer i cut back to the budget: its rows and infinipot.compress's case
            slots, layer = rows[i], cache.layers[i]
            vis = is_video[slots]
            seen, text = vis.nonzero(as_tuple=True)[1].view(heads, -1), (~vis).nonzero(as_tuple=True)[1].view(heads, -1)
            dim = layer.values.shape[-1]
            values = layer.values[0].gather(1, seen[..., None].expand(-1, -1, dim))
            chosen, case = compress(plain[i], values, token_of[slots.gather(1, seen)], tokens.P, int(budget))
            stay = torch.cat([text, seen.gather(1, chosen)], dim=1).sort(dim=1).values
            index = stay[None, :, :, None].expand(-1, -1, -1, dim)
            layer.keys, layer.values = layer.keys.gather(2, index), layer.values.gather(2, index)
            plain[i] = plain[i].gather(1, chosen[..., None].expand(-1, -1, plain[i].shape[-1]))
            return slots.gather(1, stay), case

        hooks = [layer.self_attn.k_norm.register_forward_hook(lambda module, args, output: captured.append(output))
                 for layer in lm.layers]
        try:
            for first in range(0, tokens.T, block):
                tick = time.perf_counter()
                last = min(first + block, tokens.T) - 1
                fed = torch.arange(chunks[first][0], chunks[last][1], device=dev)
                past, count = int(rows.shape[-1]), len(fed)
                hidden = embeds[None, fed]
                positions = prompt.position_ids[:, None, fed]
                mask = _causal(past, count, embeds.dtype, dev)
                rotary = lm.rotary_emb(hidden, positions)
                order = torch.arange(past, past + count, device=dev)
                visual = is_video[fed]
                for index, layer in enumerate(lm.layers):
                    hidden = layer(hidden, attention_mask=mask, position_ids=positions[0], past_key_values=cache,
                                   cache_position=order, position_embeddings=rotary)
                    if deep is not None and index < len(deep) and bool(visual.any()):
                        hidden = lm._deepstack_process(hidden, visual[None], deep[index][token_of[fed[visual]]])
                    plain[index] = torch.cat([plain[index], captured.pop()[0][visual].transpose(0, 1)], dim=1)
                rows = torch.cat([rows, fed.expand(layers, heads, count)], dim=-1)
                peak = int(rows.shape[-1])
                visual_held += int(visual.sum())
                if visual_held > int(budget):
                    squeezed = [squeeze(i) for i in range(layers)]
                    rows, case = torch.stack([r for r, _ in squeezed]), max(c for _, c in squeezed)
                    visual_held = int(budget)
                    info["compressions"] += 1
                    info["recent_over_tar"] += int(case == 1)
                    info["recent_over_budget"] += int(case == 2)
                if on_step is not None:
                    self._sync()
                    on_step(last, time.perf_counter() - tick, peak)
        finally:
            for hook in hooks:
                hook.remove()
        vis = is_video[rows]
        text = (~is_video[:end]).nonzero(as_tuple=True)[0]
        if not bool((vis.sum(-1) == int(budget)).all()) or not torch.equal(rows[~vis].view(layers, heads, -1),
                                                                          text.expand(layers, heads, -1)):
            raise RuntimeError("infinipot_memory: the cache does not hold the positions it should")
        return {"cache": cache, "rows": rows, "end": int(end), "keep": token_of[rows[vis]].view(layers, heads, -1),
                "ids": prompt.input_ids[rows], "info": info}

    @torch.inference_mode()
    def rekv_memory(self, tokens: VisualTokens, prompt: Prompt, keep: torch.Tensor, n_local: int = REKV_LOCAL,
                    offload: bool = True, comp: tuple[int, int] | None = None, readers: str = "text", reach: int = 2,
                    capture: int | None = None) -> dict:
        """Store one retrieval block per step and carry discarded evidence through the TEC window."""
        dev, lm = self.device, self.lm
        keep = keep.to(dev)
        if capture is not None and (comp is not None
                                    or not max(1, len(tokens.deepstack or [])) <= int(capture) < len(lm.layers)):
            raise ValueError("rekv_memory: capture is a layer of the model after the first and DeepStack's, without comp")
        is_video, end = self._video_part(prompt)
        owner = prompt.step_of_pos.to(dev)[:end]
        kept = ~is_video[:end]
        chosen = prompt.video_pos[keep]
        kept[chosen[chosen < end]] = True
        if comp is not None and (readers not in TEC_READERS or not 0 <= int(comp[0]) < int(comp[1]) <= len(lm.layers)
                                 or int(reach) < 0):
            raise ValueError(f"rekv_memory: comp is a layer range a < b in the model, readers one of {TEC_READERS}, reach >= 0")
        low, high = (int(comp[0]), int(comp[1])) if comp is not None else (0, 0)
        opening, blocks = retrieval_blocks(owner, tokens.T, kept if comp is None else None)
        markers = (self.model.config.vision_start_token_id, self.model.config.vision_end_token_id)
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.dtype)
        token_of = torch.full((end,), -1, dtype=torch.long, device=dev)
        token_of[prompt.video_pos] = torch.arange(tokens.N, device=dev)
        deep, n_init = tokens.deepstack, len(opening)
        cache = WindowCache(n_init, n_local, offload, reach=int(reach) if comp is not None else 0, exit=high)
        captured, reps, bounds, past, states = [], [[] for _ in lm.layers], [], 0, []
        hooks = [layer.self_attn.k_norm.register_forward_hook(lambda module, args, output: captured.append(output))
                 for layer in lm.layers]
        try:
            for index, fed in enumerate([opening] + blocks):
                count = len(fed)
                hidden = embeds[None, fed]
                positions = prompt.position_ids[:, None, fed]
                rotary = lm.rotary_emb(hidden, positions)
                visual = is_video[fed]
                stay = kept[fed]
                lending = index > 0 and comp is not None and not bool(stay.all())
                if comp is not None and index > 0:
                    reading = readers_mask(readers, prompt.input_ids[fed], visual, stay, markers)
                cache.begin(past, stay if lending else None)
                captured.clear()
                live = torch.arange(count, device=dev)
                for layer_index, layer in enumerate(lm.layers):
                    if lending and layer_index == high:
                        live = stay.nonzero(as_tuple=True)[0]
                        hidden, positions = hidden[:, live], positions[:, :, live]
                        rotary = (rotary[0][:, live], rotary[1][:, live])
                    if index == 0:
                        mask = _causal(0, count, embeds.dtype, dev)
                    elif comp is not None and layer_index < high:
                        mask = comp_window_mask(n_init, past, stay, cache.lent_length(layer_index),
                                                reading & (low <= layer_index), n_local, embeds.dtype, dev)
                    else:
                        mask = window_mask(n_init, past, len(live), n_local, embeds.dtype, dev)
                    if capture is not None and index > 0 and layer_index == int(capture):  # the block's stored rows
                        states.append(hidden[0].to("cpu") if offload else hidden[0])
                    hidden = layer(hidden, attention_mask=mask, position_ids=positions[0], past_key_values=cache,
                                   cache_position=torch.arange(past, past + len(live), device=dev), position_embeddings=rotary)
                    if deep is not None and layer_index < len(deep) and bool(visual[live].any()):
                        hidden = lm._deepstack_process(hidden, visual[live][None], deep[layer_index][token_of[fed[live]][visual[live]]])
                staying = int(stay.sum())
                if index > 0:  # a block's representative key per layer: [1, rows, kv heads, d] before the rotary embedding
                    for layer_index, keys in enumerate(captured):
                        rows = keys[0][stay] if lending and layer_index < high else keys[0]
                        reps[layer_index].append(rows.float().mean(0).to(embeds.dtype))
                    bounds.append((past, past + staying))
                past += staying
        finally:
            for hook in hooks:
                hook.remove()
        return {"opening_k": cache.opening_k, "opening_v": cache.opening_v, "blocks_k": cache.blocks_k,
                "blocks_v": cache.blocks_v, "reps": [torch.stack(r) for r in reps], "bounds": bounds, "n_init": n_init,
                "end": int(end), "keep": keep.clone(), "positions": past, "n_local": int(n_local),
                "capture": None if capture is None else int(capture), "hidden": states, "ids": prompt.input_ids[:end].clone()}

    def rekv_cut(self, memory: dict, prompt: Prompt) -> dict:
        """Expose only the retrieval blocks available when the question arrived."""
        end = self._video_part(prompt)[1]
        steps = int(prompt.step_of_pos.max()) + 1
        if (memory.get("ids") is None or memory["keep"].dim() != 1 or steps > len(memory["bounds"]) or end > memory["end"]
                or not torch.equal(prompt.input_ids[:end].to(memory["ids"].device), memory["ids"][:end])):
            raise ValueError("rekv_cut: the prompt's video must be a prefix of the memory's (a rekv_memory)")
        per_step = len(prompt.video_pos) // steps
        bounds = memory["bounds"][:steps]
        return {**memory, "blocks_k": {layer: blocks[:steps] for layer, blocks in memory["blocks_k"].items()},
                "blocks_v": {layer: blocks[:steps] for layer, blocks in memory["blocks_v"].items()},
                "reps": [reps[:steps] for reps in memory["reps"]],
                "bounds": bounds, "end": int(end), "keep": memory["keep"][memory["keep"] < steps * per_step],
                "positions": bounds[-1][1], "hidden": memory["hidden"][:steps], "ids": memory["ids"][:end]}

    @torch.inference_mode()
    def infinipot_rekv_memory(self, tokens: VisualTokens, prompt: Prompt, budget: int, n_local: int = REKV_LOCAL,
                              offload: bool = True) -> dict:
        """Compress each step before adding it as a retrieval block."""
        dev, lm = self.device, self.lm
        if not 0 < int(budget) <= tokens.N:
            raise ValueError("infinipot_rekv_memory: the budget is a number of visual tokens from 1 to N")
        is_video, end = self._video_part(prompt)
        owner = prompt.step_of_pos.to(dev)[:end]
        opening, steps = retrieval_blocks(owner, tokens.T)
        if int(n_local) <= max(len(fed) for fed in steps):
            raise ValueError("infinipot_rekv_memory: the window must hold more than a step")
        quotas = even_counts(tokens.T, int(budget)).tolist()
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.dtype)
        token_of = torch.full((end,), -1, dtype=torch.long, device=dev)
        token_of[prompt.video_pos] = torch.arange(tokens.N, device=dev)
        deep, n_init, heads = tokens.deepstack, len(opening), lm.config.num_key_value_heads
        cache = WindowCache(n_init, n_local, offload, deferred=True)
        captured, reps, keeps, bounds = [], [[] for _ in lm.layers], [[] for _ in lm.layers], []

        def settle(step, fed, plain, start, following):  # a step cut back to its quota and stored; returns what stays
            visual = is_video[fed]
            text, seen = (~visual).nonzero(as_tuple=True)[0], visual.nonzero(as_tuple=True)[0]
            places = token_of[fed[visual]] % tokens.P
            if following is not None:
                later, later_plain = following
                later_visual = is_video[later]
                later_places = token_of[later[later_visual]] % tokens.P
            stop, kept = start + len(fed), len(text) + quotas[step]
            for i in range(len(lm.layers)):
                window_k, window_v = cache.window(i, start, stop)
                against = () if following is None else (later_plain[i][later_visual].transpose(0, 1), later_places)
                chosen = compress_step(plain[i][visual].transpose(0, 1), window_v[0][:, visual], places, quotas[step],
                                       tokens.P, *against)
                rows = torch.cat([text.expand(heads, -1), seen[chosen]], dim=1).sort(dim=1).values  # [heads, kept]
                index = rows[None, :, :, None].expand(-1, -1, -1, window_k.shape[-1])
                cache.settle(i, start, stop, window_k.gather(2, index), window_v.gather(2, index))
                reps[i].append(plain[i].gather(0, rows.T[:, :, None].expand(-1, -1, plain[i].shape[-1]))
                               .float().mean(0).to(embeds.dtype))
                keeps[i].append(token_of[fed[seen[chosen]]])
            bounds.append((start, start + kept))
            return kept

        hooks = [layer.self_attn.k_norm.register_forward_hook(lambda module, args, output: captured.append(output))
                 for layer in lm.layers]
        try:
            settled, pending = 0, None  # the stream positions stored so far; the step still whole (step, rows, keys)
            for index, fed in enumerate([opening] + steps):
                count = len(fed)
                past = settled + (len(pending[1]) if pending is not None else 0)
                hidden = embeds[None, fed]
                positions = prompt.position_ids[:, None, fed]
                rotary = lm.rotary_emb(hidden, positions)
                visual = is_video[fed]
                cache.begin(past)
                captured.clear()
                mask = (_causal(0, count, embeds.dtype, dev) if index == 0
                        else window_mask(n_init, past, count, int(n_local), embeds.dtype, dev))
                for layer_index, layer in enumerate(lm.layers):
                    hidden = layer(hidden, attention_mask=mask, position_ids=positions[0], past_key_values=cache,
                                   cache_position=torch.arange(past, past + count, device=dev), position_embeddings=rotary)
                    if deep is not None and layer_index < len(deep) and bool(visual.any()):
                        hidden = lm._deepstack_process(hidden, visual[None], deep[layer_index][token_of[fed[visual]]])
                if index == 0:
                    settled = count
                    continue
                plain = [keys[0] for keys in captured]  # per layer [rows, kv heads, d] before the rotary embedding
                if pending is not None:
                    settled += settle(*pending, settled, (fed, plain))
                pending = (index - 1, fed, plain)
            settled += settle(*pending, settled, None)
        finally:
            for hook in hooks:
                hook.remove()
        keep = torch.stack([torch.cat(per_step, dim=1) for per_step in keeps])
        return {"opening_k": cache.opening_k, "opening_v": cache.opening_v, "blocks_k": cache.blocks_k,
                "blocks_v": cache.blocks_v, "reps": [torch.stack(r) for r in reps], "bounds": bounds, "n_init": n_init,
                "end": int(end), "keep": keep, "positions": settled,
                "info": {"quota_min": min(quotas), "quota_max": max(quotas)}}

    def _hermes_questions(self) -> dict[str, torch.Tensor]:
        """HERMES's three pseudo-questions (models/hermes.py), tokenised as its release does - the raw text, no template -
        and embedded: their layer-0 embeddings [q, D] by layer kind."""
        ids = {kind: self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0].to(self.device)
               for kind, text in hermes.QUESTION.items()}
        return {kind: self.embed(question) for kind, question in ids.items()}

    def _hermes_attention(self, layer_index: int, keys: torch.Tensor, start: int, question: torch.Tensor) -> torch.Tensor:
        """Measure attention over cached positions for the HERMES retention scores."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

        layer = self.lm.layers[layer_index]
        attn = layer.self_attn
        count = int(question.shape[0])
        hidden = layer.input_layernorm(question[None])
        shape = (1, count, -1, attn.head_dim)
        query = attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2)
        key = attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
        cos, sin = self.lm.rotary_emb(hidden, torch.arange(start, start + count, device=self.device).expand(3, 1, -1))
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        every = repeat_kv(torch.cat([keys, key.to(keys.dtype)], dim=2), attn.num_key_value_groups)
        weights = torch.softmax(query.float() @ every.float().transpose(2, 3) * attn.scaling, dim=-1)
        return weights[0].mean(0)[:, :keys.shape[2]].mean(0)

    def _hermes_summary(self, plain: torch.Tensor, values: torch.Tensor, at: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the long-term summary from evicted visual positions."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        mean = plain.float().mean(1)[None, :, None].to(values.dtype)
        cos, sin = self.lm.rotary_emb(mean, torch.full((3, 1, 1), int(at), device=self.device))
        return apply_rotary_pos_emb(mean, mean, cos, sin)[1], values.float().mean(2, keepdim=True).to(values.dtype)

    def _hermes_moved(self, keys: torch.Tensor, places: torch.Tensor, values: torch.Tensor,
                      at: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Align evicted keys to the summary position before averaging keys and values."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        cos, sin = self.lm.rotary_emb(keys, (int(at) - places)[:, None, :])
        moved = apply_rotary_pos_emb(keys, keys, cos, sin)[1]
        return (moved.float().mean(2, keepdim=True).to(keys.dtype),
                values.float().mean(2, keepdim=True).to(values.dtype))

    @torch.inference_mode()
    def hermes_memory(self, tokens: VisualTokens, prompt: Prompt, budget: int, on_step=None) -> dict:
        """Update the HERMES layer caches after each step."""
        from transformers import DynamicCache

        dev, lm = self.device, self.lm
        if not 0 < int(budget) <= tokens.N:
            raise ValueError("hermes_memory: the budget is a number of visual tokens from 1 to N")
        is_video, end = self._video_part(prompt)
        chunks = video_chunks(prompt.input_ids[:end], self.model.config.vision_end_token_id)
        if len(chunks) != tokens.T or chunks[-1][1] != end:
            raise ValueError("hermes_memory: the prompt's steps do not match the visual tokens")
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.device, embeds.dtype)
        token_of = torch.full((prompt.input_ids.shape[0],), -1, dtype=torch.long, device=dev)
        token_of[prompt.video_pos] = torch.arange(tokens.N, device=dev)
        deep, layers, heads = tokens.deepstack, len(lm.layers), lm.config.num_key_value_heads
        places_of = prompt.position_ids.to(dev)
        questions = self._hermes_questions()
        cache = DynamicCache()
        rows = [torch.empty(0, dtype=torch.long, device=dev) for _ in range(layers)]
        summary = [torch.empty(0, dtype=torch.bool, device=dev) for _ in range(layers)]
        places = [places_of.new_empty(3, 0) for _ in range(layers)]
        visual_held = 0
        info = {"compressions": 0}

        def cut():  # every layer back to the budget, HERMES's scores smoothed over the layers
            scores, candidates = [], []
            for i in range(layers):
                candidate = is_video[rows[i]].nonzero(as_tuple=True)[0]  # visual and summary entries, in cache order
                weights = self._hermes_attention(i, cache.layers[i].keys, int(places[i].max()) + 1,
                                                 questions[hermes.layer_kind(i, layers)])
                scores.append(hermes.layer_score(weights[candidate], i, layers))
                candidates.append(candidate)
            for i, score in enumerate(hermes.smooth(scores)):
                chosen = hermes.kept_entries(score, int(budget), i, layers)
                held = torch.ones(len(rows[i]), dtype=torch.bool, device=dev)
                held[candidates[i]] = False
                held[candidates[i][chosen]] = True
                gone = (~held).nonzero(as_tuple=True)[0]
                stay = held.nonzero(as_tuple=True)[0]
                layer = cache.layers[i]
                keys, values = layer.keys[:, :, stay], layer.values[:, :, stay]
                kept = (rows[i][stay], summary[i][stay], places[i][:, stay])
                if hermes.layer_kind(i, layers) == "long" and len(gone):
                    at = int(kept[2].max()) + 1
                    key, value = self._hermes_moved(layer.keys[:, :, gone], places[i][:, gone], layer.values[:, :, gone], at)
                    keys, values = torch.cat([keys, key], dim=2), torch.cat([values, value], dim=2)
                    stand = rows[i][gone][~summary[i][gone]].max()  # the newest visual token it takes in
                    kept = (torch.cat([kept[0], stand[None]]), torch.cat([kept[1], kept[1].new_ones(1)]),
                            torch.cat([kept[2], kept[2].new_full((3, 1), at)], dim=1))
                layer.keys, layer.values = keys, values
                rows[i], summary[i], places[i] = kept

        for step, (start, stop) in enumerate(chunks):
            tick = time.perf_counter()
            fed = torch.arange(start, stop, device=dev)
            past, count = int(rows[0].shape[0]), len(fed)
            hidden = embeds[None, fed]
            positions = prompt.position_ids[:, None, fed]
            mask = _causal(past, count, embeds.dtype, dev)
            rotary = lm.rotary_emb(hidden, positions)
            order = torch.arange(past, past + count, device=dev)
            visual = is_video[fed]
            for index, layer in enumerate(lm.layers):
                hidden = layer(hidden, attention_mask=mask, position_ids=positions[0], past_key_values=cache,
                               cache_position=order, position_embeddings=rotary)
                if deep is not None and index < len(deep) and bool(visual.any()):
                    hidden = lm._deepstack_process(hidden, visual[None], deep[index][token_of[fed[visual]]])
            for i in range(layers):
                rows[i] = torch.cat([rows[i], fed])
                summary[i] = torch.cat([summary[i], torch.zeros(count, dtype=torch.bool, device=dev)])
                places[i] = torch.cat([places[i], places_of[:, fed]], dim=1)
            peak = int(rows[0].shape[0])
            visual_held += int(visual.sum())
            if visual_held > int(budget):
                cut()
                visual_held = int(budget)
                info["compressions"] += 1
            if on_step is not None:
                self._sync()
                on_step(step, time.perf_counter() - tick, peak)
        ordered = torch.stack([held.sort().values for held in rows])  # [layers, positions]
        vis = is_video[ordered]
        text = (~is_video[:end]).nonzero(as_tuple=True)[0]
        if not bool((vis.sum(-1) == min(int(budget), tokens.N)).all()) \
                or not torch.equal(ordered[~vis].view(layers, -1), text.expand(layers, -1)) \
                or any(int(cache.layers[i].keys.shape[2]) != ordered.shape[1] for i in range(layers)):
            raise RuntimeError("hermes_memory: the cache does not hold the entries it should")
        rows_3d = ordered[:, None].expand(layers, heads, -1)
        return {"cache": cache, "rows": rows_3d, "end": int(end), "keep": token_of[rows_3d[is_video[rows_3d]]].view(
            layers, heads, -1), "ids": prompt.input_ids[rows_3d], "info": info,
                "order": torch.stack(rows), "summary": torch.stack(summary)}  # the cache's own order, its summary entries

    @torch.inference_mode()
    def hermes_rekv_memory(self, tokens: VisualTokens, prompt: Prompt, budget: int, n_local: int = REKV_LOCAL,
                           offload: bool = True) -> dict:
        """Apply HERMES to each block before retrieval."""
        dev, lm = self.device, self.lm
        if not 0 < int(budget) <= tokens.N:
            raise ValueError("hermes_rekv_memory: the budget is a number of visual tokens from 1 to N")
        is_video, end = self._video_part(prompt)
        owner = prompt.step_of_pos.to(dev)[:end]
        opening, steps = retrieval_blocks(owner, tokens.T)
        if int(n_local) <= max(len(fed) for fed in steps):
            raise ValueError("hermes_rekv_memory: the window must hold more than a step")
        quotas = even_counts(tokens.T, int(budget)).tolist()
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.dtype)
        token_of = torch.full((end,), -1, dtype=torch.long, device=dev)
        token_of[prompt.video_pos] = torch.arange(tokens.N, device=dev)
        deep, n_init, heads, layers = tokens.deepstack, len(opening), lm.config.num_key_value_heads, len(lm.layers)
        places_of = prompt.position_ids.to(dev)
        questions = self._hermes_questions()
        cache = WindowCache(n_init, n_local, offload, deferred=True)
        captured, reps, keeps, bounds = [], [[] for _ in lm.layers], [[] for _ in lm.layers], []

        def settle(step, fed, plain, start):  # the step cut back to its quota and stored; returns what stays
            visual = is_video[fed]
            text, seen = (~visual).nonzero(as_tuple=True)[0], visual.nonzero(as_tuple=True)[0]
            stop, after = start + len(fed), int(places_of[:, fed].max()) + 1  # the text position after the step
            first = window_start(n_init, stop, int(n_local))  # what a question right after the step sees of the stream
            if len(seen) <= quotas[step]:  # within its share: HERMES cuts only a cache over its budget
                for i in range(layers):
                    window_k, window_v = cache.window(i, start, stop)
                    cache.settle(i, start, stop, window_k, window_v)
                    reps[i].append(plain[i].float().mean(0).to(embeds.dtype))
                    keeps[i].append(token_of[fed[seen]].expand(heads, -1))
                bounds.append((start, stop))
                return len(fed)
            scores = []
            for i in range(layers):
                held = torch.cat([cache.opening_k[i], cache.window(i, first, stop)[0]], dim=2)
                weights = self._hermes_attention(i, held, after, questions[hermes.layer_kind(i, layers)])
                scores.append(hermes.layer_score(weights[n_init + start - first + seen], i, layers, recency=False))
            for i, score in enumerate(hermes.smooth(scores)):
                chosen = hermes.kept_entries(score, quotas[step], i, layers)
                window_k, window_v = cache.window(i, start, stop)
                stay = torch.cat([text, seen[chosen]]).sort().values
                gone = seen[~torch.isin(torch.arange(len(seen), device=dev), chosen)]
                keys, values, rows = window_k[:, :, stay], window_v[:, :, stay], plain[i][stay]  # rows [kept, kv, d]
                kept = token_of[fed[seen[chosen]]]
                if hermes.layer_kind(i, layers) == "long" and len(gone) and quotas[step] > 0:  # a step keeping nothing: none
                    key, value = self._hermes_summary(plain[i][gone].transpose(0, 1), window_v[:, :, gone], after)
                    keys, values = torch.cat([keys, key], dim=2), torch.cat([values, value], dim=2)
                    rows = torch.cat([rows, plain[i][gone].float().mean(0, keepdim=True).to(rows.dtype)])
                    kept = torch.cat([kept, token_of[fed[gone]].max()[None]]).sort().values
                cache.settle(i, start, stop, keys, values)
                reps[i].append(rows.float().mean(0).to(embeds.dtype))  # [kv heads, d], as rekv_memory's
                keeps[i].append(kept.expand(heads, -1))
            staying = len(text) + min(quotas[step], len(seen))
            bounds.append((start, start + staying))
            return staying

        hooks = [layer.self_attn.k_norm.register_forward_hook(lambda module, args, output: captured.append(output))
                 for layer in lm.layers]
        try:
            settled = 0  # the stream positions stored so far
            for index, fed in enumerate([opening] + steps):
                count = len(fed)
                hidden = embeds[None, fed]
                positions = prompt.position_ids[:, None, fed]
                rotary = lm.rotary_emb(hidden, positions)
                visual = is_video[fed]
                cache.begin(settled)
                captured.clear()
                mask = (_causal(0, count, embeds.dtype, dev) if index == 0
                        else window_mask(n_init, settled, count, int(n_local), embeds.dtype, dev))
                for layer_index, layer in enumerate(lm.layers):
                    hidden = layer(hidden, attention_mask=mask, position_ids=positions[0], past_key_values=cache,
                                   cache_position=torch.arange(settled, settled + count, device=dev),
                                   position_embeddings=rotary)
                    if deep is not None and layer_index < len(deep) and bool(visual.any()):
                        hidden = lm._deepstack_process(hidden, visual[None], deep[layer_index][token_of[fed[visual]]])
                if index == 0:
                    settled = count
                    continue
                plain = [keys[0] for keys in captured[:layers]]  # per layer [rows, kv heads, d] before the rotary embedding
                settled += settle(index - 1, fed, plain, settled)
        finally:
            for hook in hooks:
                hook.remove()
        keep = torch.stack([torch.cat(per_step, dim=1) for per_step in keeps])
        return {"opening_k": cache.opening_k, "opening_v": cache.opening_v, "blocks_k": cache.blocks_k,
                "blocks_v": cache.blocks_v, "reps": [torch.stack(r) for r in reps], "bounds": bounds, "n_init": n_init,
                "end": int(end), "keep": keep, "positions": settled,
                "info": {"quota_min": min(quotas), "quota_max": max(quotas)}}

    @torch.inference_mode()
    def rekv_answer(self, memory: dict, prompt: Prompt, topk: int = REKV_TOPK,
                    max_new_tokens: int = REKV_NEW_TOKENS, late: tuple[int, float] | None = None) -> RunOutput:
        """Retrieve blocks for this question and generate the answer greedily."""
        dev, lm = self.device, self.lm
        self._sync()
        tick = time.perf_counter()
        end = memory["end"]
        tail = prompt.input_ids[end:]
        tail_positions = prompt.position_ids[:, None, end:]
        merge = late is not None and len(late) > 2
        if late is not None and memory["keep"].dim() > 1:
            raise ValueError("rekv_answer: late ranks the visual rows every head shares - InfiniPot-V's heads keep their own")
        if late is not None and (not 0 < int(late[0]) < len(lm.layers) or not 0.0 < float(late[1]) <= 1.0
                                 or late[2:] not in ((), ("merge",))):
            raise ValueError("late is (layer, share[, 'merge']): a layer after the first and a share in (0, 1]")
        if merge and memory.get("capture") != int(late[0]):
            raise ValueError("rekv_answer: HoliTom's merge reads a memory of rekv_memory(capture=layer)")
        bounds = memory["bounds"]
        start = int(tail_positions[0, 0, 0])
        answering, read_blocks = self._rekv_read(memory, prompt, start, topk)
        hidden = self.embed(tail[None])
        rotary = lm.rotary_emb(hidden, tail_positions)
        if late is not None:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
        if late is not None and not merge:  # FlashVID's step: which stored rows of every block are visual
            is_video, owner = self._video_part(prompt)[0][:end], prompt.step_of_pos.to(dev)[:end]
            chosen, stored = prompt.video_pos[memory["keep"].to(dev)], ~is_video
            stored[chosen[chosen < end]] = True
            visual_rows = [is_video[(owner == block) & stored] for block in range(len(bounds))]
        ranks = None
        for index, layer in enumerate(lm.layers):
            if merge and index == int(late[0]):  # HoliTom's: the video from here merged, encoded again and retrieved anew
                view = self._rekv_refold(memory, prompt, ranks, index, float(late[1]))
                again, blocks_again = self._rekv_read(view, prompt, start, topk)
                for upper in range(index, len(lm.layers)):
                    answering.keys[upper], answering.values[upper] = again.keys[upper], again.values[upper]
                    read_blocks[upper] = blocks_again[upper]
            elif late is not None and index == int(late[0]):  # from here on every layer reads its best ranked visual tokens
                for upper in range(index, len(lm.layers)):
                    columns, visual, scores, at = [torch.arange(memory["n_init"], device=dev)], [], [], memory["n_init"]
                    for block in read_blocks[upper].tolist():
                        rows = torch.arange(at, at + bounds[block][1] - bounds[block][0], device=dev)
                        columns.append(rows[~visual_rows[block]])
                        visual.append(rows[visual_rows[block]])
                        scores.append(ranks[bounds[block][0]:bounds[block][1]][visual_rows[block]])
                        at += bounds[block][1] - bounds[block][0]
                    if visual and len(torch.cat(visual)):
                        visual, scores = torch.cat(visual), torch.cat(scores)
                        columns.append(visual[scores.topk(max(1, int(round(float(late[1]) * len(visual))))).indices])
                    columns = torch.cat(columns).sort().values
                    answering.keys[upper] = answering.keys[upper][:, :, columns]
                    answering.values[upper] = answering.values[upper][:, :, columns]
            held = answering.length(index)
            entering = hidden
            hidden = layer(hidden, attention_mask=_causal(held, hidden.shape[1], hidden.dtype, dev),
                           position_ids=tail_positions[0], past_key_values=answering,
                           cache_position=torch.arange(held, held + hidden.shape[1], device=dev), position_embeddings=rotary)
            if late is not None and index == int(late[0]) - 1:  # the last position's attention here, over the whole video
                attn = layer.self_attn
                query = attn.q_norm(attn.q_proj(layer.input_layernorm(entering[:, -1:])).view(1, 1, -1, attn.head_dim))
                query = apply_rotary_pos_emb(query.transpose(1, 2), query.transpose(1, 2), rotary[0][:, -1:],
                                             rotary[1][:, -1:])[0]
                keys = torch.cat([memory["opening_k"][index]] + [k.to(dev) for k in memory["blocks_k"][index]]
                                 + [answering.keys[index][:, :, held:]], dim=-2)
                ranks = torch.softmax(query.float() @ repeat_kv(keys, attn.num_key_value_groups).float().transpose(2, 3)
                                      * attn.scaling, dim=-1)[0, :, 0].mean(0)
        logp = self._logprobs(lm.norm(hidden[:, -1]))[0]
        self._sync()
        timing = {"prefill_s": time.perf_counter() - tick}
        tick = time.perf_counter()
        generated, values = [], []
        best = logp.topk(2).indices.tolist()
        token = best[1] if best[0] in self.eos_ids else best[0]  # ReKV always emits its first answer token.
        for step in range(max_new_tokens):
            generated.append(token)
            values.append(float(logp[token]))
            if token in self.eos_ids or step == max_new_tokens - 1:
                break
            hidden = self.embed(torch.tensor([[token]], device=dev))
            positions = self._positions(prompt.next_position + step, 1)
            rotary = lm.rotary_emb(hidden, positions)
            for index, layer in enumerate(lm.layers):
                held = answering.length(index)
                hidden = layer(hidden, attention_mask=None, position_ids=positions[0], past_key_values=answering,
                               cache_position=torch.arange(held, held + 1, device=dev), position_embeddings=rotary)
            logp = self._logprobs(lm.norm(hidden[:, -1]))[0]
            token = int(logp.argmax())
        self._sync()
        timing["decode_s"] = time.perf_counter() - tick
        text = self.tokenizer.decode([t for t in generated if t not in self.eos_ids], skip_special_tokens=True)
        timing.update(read_blocks=len({int(b) for picked in read_blocks for b in picked}), blocks=len(bounds))
        return RunOutput(text=text, token_ids=generated, kept_tokens=int(memory["keep"].shape[-1]),
                         prefix_len=answering.length(0), timing=timing, logprob=float(sum(values)), token_logprobs=values)

    def _rekv_refold(self, memory: dict, prompt: Prompt, ranks: torch.Tensor, layer: int, share: float) -> dict:
        """Apply the baseline's hidden-state merging to retrieved positions."""
        dev, lm = self.device, self.lm
        n_init, end, bounds = memory["n_init"], memory["end"], memory["bounds"]
        is_video, owner = self._video_part(prompt)[0][:end], prompt.step_of_pos.to(dev)[:end]
        chosen, stored = prompt.video_pos[memory["keep"].to(dev)], ~is_video
        stored[chosen[chosen < end]] = True
        order = torch.arange(end, device=dev)
        rows = torch.cat([order[(owner == block) & stored] for block in range(len(bounds))])  # the stream's prompt positions
        if len(rows) != memory["positions"] - n_init:
            raise RuntimeError("_rekv_refold: the memory holds other rows than the prompt's")
        visual = is_video[rows].nonzero(as_tuple=True)[0]  # the stream's visual rows
        count = min(len(visual), max(1, int(round(share * len(visual)))))
        picked = visual[ranks[n_init + visual].topk(count).indices].sort().values
        others = visual[~torch.isin(visual, picked)]
        states = torch.cat([part.to(dev) for part in memory["hidden"]])  # [stream, D] entering ``layer``
        states = holitom_fold(states.float(), picked, others).to(states.dtype)
        left = torch.ones(len(rows), dtype=torch.bool, device=dev)
        left[others] = False
        stream = left.nonzero(as_tuple=True)[0]
        places = n_init + stream  # their places in the stream as it was encoded
        sizes = [int(left[a - n_init:b - n_init].sum()) for a, b in bounds]  # every block's rows that go on
        edges = [0] + torch.tensor(sizes).cumsum(0).tolist()
        hidden, positions = states[stream][None], prompt.position_ids[:, None, rows[stream]]
        upper = range(int(layer), len(lm.layers))
        cache = ReadCache({i: memory["opening_k"][i] for i in upper}, {i: memory["opening_v"][i] for i in upper}, store=True)
        captured, reps, opening = [], {i: [] for i in upper}, torch.arange(n_init, device=dev)
        hooks = [lm.layers[i].self_attn.k_norm.register_forward_hook(lambda module, args, output: captured.append(output))
                 for i in upper]
        try:
            first = 0
            while first < len(bounds):  # whole blocks, about REFOLD_ROWS rows
                last = first + 1
                while last < len(bounds) and edges[last + 1] - edges[first] <= REFOLD_ROWS:
                    last += 1
                a, z = edges[first], edges[last]
                keys = torch.cat([opening, places[:z]])
                query = places[a:z, None]
                seen = (keys[None] <= query) & ((keys[None] < n_init) | (query - keys[None] < int(memory["n_local"])))
                mask = torch.zeros(1, 1, z - a, len(keys), dtype=hidden.dtype, device=dev)
                mask = mask.masked_fill(~seen[None, None], torch.finfo(hidden.dtype).min)
                part, at = hidden[:, a:z], positions[:, :, a:z]
                rotary = lm.rotary_emb(part, at)
                captured.clear()
                for i in upper:
                    held = cache.length(i)
                    part = lm.layers[i](part, attention_mask=mask, position_ids=at[0], past_key_values=cache,
                                        cache_position=torch.arange(held, held + z - a, device=dev), position_embeddings=rotary)
                for i, plain in zip(upper, captured):  # [1, rows, kv heads, d] before the rotary embedding
                    for block_rows in torch.split(plain[0], sizes[first:last]):
                        reps[i].append(block_rows.float().mean(0).to(hidden.dtype))
                first = last
        finally:
            for hook in hooks:
                hook.remove()
        blocks_k, blocks_v, all_reps = dict(memory["blocks_k"]), dict(memory["blocks_v"]), list(memory["reps"])
        for i in upper:
            blocks_k[i] = [cache.keys[i][:, :, n_init + s:n_init + e] for s, e in zip(edges[:-1], edges[1:])]
            blocks_v[i] = [cache.values[i][:, :, n_init + s:n_init + e] for s, e in zip(edges[:-1], edges[1:])]
            all_reps[i] = torch.stack(reps[i])
        return dict(memory, blocks_k=blocks_k, blocks_v=blocks_v, reps=all_reps)

    def _rekv_read(self, memory: dict, prompt: Prompt, start: int, topk: int) -> tuple[ReadCache, list[torch.Tensor]]:
        """Assemble the per-layer memory used by this question."""
        dev, lm = self.device, self.lm
        question = self.tokenizer(prompt.query, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        positions = self._positions(start, question.shape[1])  # where the prompt after the video starts
        hidden = self.embed(question)
        rotary = lm.rotary_emb(hidden, positions)
        reading, read_blocks = ReadCache({}, {}, store=False), []
        for index, layer in enumerate(lm.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm(hidden)
            query = attn.q_norm(attn.q_proj(normed).view(*normed.shape[:-1], -1, attn.head_dim))  # [1, n, heads, d]
            picked = retrieve(block_scores(memory["reps"][index], query[0].float().mean(0)), topk)
            read_blocks.append(picked)
            def fetch(part):
                blocks = [memory[f"blocks_{part}"][index][b].to(dev) for b in picked.tolist()]
                return torch.cat([memory[f"opening_{part}"][index], *blocks], dim=-2)

            reading.keys[index], reading.values[index] = fetch("k"), fetch("v")
            held = reading.length(index)
            hidden = layer(hidden, attention_mask=_causal(held, hidden.shape[1], hidden.dtype, dev),
                           position_ids=positions[0], past_key_values=reading,
                           cache_position=torch.arange(held, held + hidden.shape[1], device=dev), position_embeddings=rotary)
        return ReadCache(reading.keys, reading.values, store=True), read_blocks

    def _continue(self, memory: dict, prompt: Prompt, keep: torch.Tensor):
        """Advance the model from the saved recurrent and full-attention states."""
        dev = self.device
        if not torch.equal(keep, memory["keep"].to(dev)):
            raise ValueError("the memory was built with other kept tokens (the selection depends on the question?)")
        rows, end = memory["rows"].to(dev), memory["end"]
        if self._video_part(prompt)[1] != end or not torch.equal(prompt.input_ids[rows], memory["ids"].to(dev)):
            raise ValueError("the prompt before the question differs from the memory's")
        held = int(rows.shape[-1])  # the positions of each layer and key-value head (an infinipot_memory: each its own)
        cache = memory["cache"]
        cache.crop(held)  # what an earlier question of the video added
        prefix_len = held + int(prompt.input_ids.shape[0]) - end
        out = self.lm(inputs_embeds=self.embed(prompt.input_ids[end:])[None], position_ids=prompt.position_ids[:, None, end:],
                      past_key_values=cache, use_cache=True, cache_position=torch.arange(held, prefix_len, device=dev))
        return out.past_key_values, self._logprobs(out.last_hidden_state[:, -1])[0], prefix_len

    def _greedy(self, first: torch.Tensor, cache, prefix_len: int, next_position: int, max_new_tokens: int,
                draft: list[int] | None) -> tuple[list[int], list[float], int]:
        """Decode greedily until a stop token or the answer-length limit."""
        dev = self.device
        generated: list[int] = []
        values: list[float] = []
        passes, logp = 0, first
        while len(generated) < max_new_tokens:
            token = int(logp.argmax())
            values.append(float(logp[token]))
            generated.append(token)
            if token in self.eos_ids:
                break
            index = len(generated)  # position of the next token to produce
            tail = list(draft[index:max_new_tokens]) if draft is not None else []
            block = torch.tensor([[token] + tail], device=dev)
            start = prefix_len + index - 1
            out = self._lm_forward(self.embed(block), self._positions(next_position + index - 1, block.shape[1]), cache, start)
            passes += 1
            logps = self._logprobs(out.last_hidden_state[0])
            if not tail:
                logp = logps[0]
                continue
            agree = (logps[: len(tail)].argmax(-1) == torch.tensor(tail, device=dev)).long()
            accepted = int(agree.cumprod(0).sum())
            finished = False
            for k in range(accepted):
                values.append(float(logps[k, tail[k]]))
                generated.append(tail[k])
                if tail[k] in self.eos_ids:
                    finished = True
                    break
            if finished:
                break
            logp = logps[accepted]
            cache.crop(prefix_len + index + accepted)
        return generated, values, passes

    def answer_ids(self, text: str, eos: bool = True) -> list[int]:
        """Token ids of an assistant answer, optionally followed by the end-of-turn token."""
        ids = self.tokenizer(text, add_special_tokens=False).input_ids
        return ids + [self.tokenizer.eos_token_id] if eos else ids

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()


def engine_class(model_path) -> type:
    """The engine of a local checkpoint by the model type in its config: Qwen3.5 (``qwen35.Qwen35Engine``) or Qwen3-VL."""
    import json
    from pathlib import Path

    kind = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8")).get("model_type")
    if kind == "qwen3_5":
        from .qwen35 import Qwen35Engine

        return Qwen35Engine
    return Qwen3Engine


def build_engine(model_path, **kwargs) -> Qwen3Engine:
    """The inference engine of a local checkpoint (Qwen3-VL or Qwen3.5)."""
    return engine_class(model_path)(model_path, **kwargs)
