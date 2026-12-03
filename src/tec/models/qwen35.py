"""Run TEC and ReKV on Qwen3.5's recurrent and full-attention layers."""

from __future__ import annotations

import time

import torch

from .base import Prompt, RunOutput, VisualTokens, readers_mask
from .qwen3 import Qwen3Engine, _causal, unread, video_chunks
from .rekv import (
    REKV_LOCAL, REKV_NEW_TOKENS, REKV_TOPK, ReadCache, WindowCache, block_scores, comp_window_mask,
    retrieval_blocks, retrieve, window_mask,
)

HYBRID_READERS = ("text", "stamps", "all")


class Qwen35Engine(Qwen3Engine):
    MODEL_CLASS = "Qwen3_5ForConditionalGeneration"

    def __init__(self, model_path: str, **kwargs):
        super().__init__(model_path, **kwargs)
        self.stop_thinking = False  # the template closes the think block itself
        self.template_kwargs = {"enable_thinking": False}
        self.linear = [kind == "linear_attention" for kind in self.lm.config.layer_types]

    def _video_features(self, pixels: torch.Tensor, grid_thw: torch.Tensor):
        out = self.model.model.get_video_features(pixels, grid_thw)
        embeds = out.pooler_output if hasattr(out, "pooler_output") else out[0]
        return embeds[0], None

    def _rope_index(self, input_ids: torch.Tensor, grid_thw: torch.Tensor):
        types = (input_ids == self.video_token_id).int() * 2  # the modality of every position: text 0, image 1, video 2
        return self.model.model.get_rope_index(input_ids, types, None, grid_thw, attention_mask=torch.ones_like(input_ids))

    def _lm_forward(self, embeds: torch.Tensor, positions: torch.Tensor, cache=None, start: int = 0, **kwargs):
        return self.lm(inputs_embeds=embeds, position_ids=positions, past_key_values=cache, use_cache=True, **kwargs)

    def _greedy(self, first, cache, prefix_len, next_position, max_new_tokens, draft):
        return super()._greedy(first, cache, prefix_len, next_position, max_new_tokens, None)  # The recurrent cache cannot roll back a speculative prefix.

    @torch.inference_mode()
    def stream_memory(self, tokens: VisualTokens, prompt: Prompt, keep: torch.Tensor, window: int | None = None,
                      feed: str = "all", on_step=None, comp: tuple[int, int] | None = None,
                      readers: str = "text", state: str = "aux") -> dict:
        """Advance the video step by step and consolidate discarded evidence into retained positions."""
        from transformers import DynamicCache

        dev, lm = self.device, self.lm
        layers = len(lm.layers)
        keep = keep.to(dev)
        if window is not None and int(window) < 0:
            raise ValueError("stream_memory: window is a number of steps >= 0, or None")
        if feed not in ("all", "kept") or (feed == "kept" and comp is not None) \
                or (feed == "all" and comp is None and len(keep) < tokens.N):
            raise ValueError("stream_memory (Qwen3.5): pruned tokens fed only with the compensation (a linear-attention state "
                             "cannot evict them), feed='kept' without it")
        if comp is not None and not 0 <= int(comp[0]) < int(comp[1]) <= layers:
            raise ValueError("stream_memory: comp is a layer range a < b in the model")
        if readers not in HYBRID_READERS:
            raise ValueError(f"stream_memory (Qwen3.5): readers is one of {HYBRID_READERS}")
        if state not in ("aux", "main") or (state == "main" and comp is None):
            raise ValueError("stream_memory (Qwen3.5): state is aux or main (with comp)")
        low, top = (int(comp[0]), int(comp[1])) if comp is not None else (layers, layers)
        exiting = comp is not None and top < layers
        full = [i for i in range(layers) if not self.linear[i]]
        is_video, end = self._video_part(prompt)
        markers = (self.model.config.vision_start_token_id, self.model.config.vision_end_token_id)
        chunks = video_chunks(prompt.input_ids[:end], self.model.config.vision_end_token_id)
        if len(chunks) != tokens.T or chunks[-1][1] != end:
            raise ValueError("stream_memory: the prompt's steps do not match the visual tokens")
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.device, embeds.dtype)
        kept = torch.zeros(prompt.input_ids.shape[0], dtype=torch.bool, device=dev)
        kept[prompt.video_pos[keep]] = True
        cache = DynamicCache(config=lm.config)  # Questions resume from the main recurrent state.
        aux = DynamicCache(config=lm.config) if comp is not None and state == "aux" else None  # linear layers below the top
        held = torch.empty(0, dtype=torch.long, device=dev)  # the prompt positions in the full-attention layers below the top
        upper = torch.empty(0, dtype=torch.long, device=dev)  # exiting: those in the full-attention layers from the top on

        def evict(held, gone, which):  # [len(held)] bool: those positions leave the full-attention layers ``which``
            if not bool(gone.any()):
                return held
            stay = (~gone).nonzero(as_tuple=True)[0]
            for i in which:
                slot = cache.layers[i]
                slot.keys, slot.values = slot.keys[:, :, stay], slot.values[:, :, stay]
            return held[stay]

        for step, (start, stop) in enumerate(chunks):
            tick = time.perf_counter()
            fed = torch.arange(start, stop, device=dev)
            if feed == "kept":
                fed = fed[~is_video[start:stop] | kept[start:stop]]
            past, count = int(len(held)), len(fed)
            hidden = embeds[None, fed]
            positions = prompt.position_ids[:, None, fed]
            staying = ~(is_video[fed] & ~kept[fed])
            reading = readers_mask(readers, prompt.input_ids[fed], is_video[fed], staying, markers)
            mask = _causal(past, count, embeds.dtype, dev)
            if comp is not None:
                seen = torch.cat([held, fed])
                leaving = is_video[seen] & ~kept[seen]
                opened = unread(mask.clone(), staying & ~reading, leaving)
                mask = unread(mask, staying, leaving)
            rotary = lm.rotary_emb(hidden, positions)
            stays = staying.nonzero(as_tuple=True)[0]  # the block's rows in the main linear-attention states
            live = torch.arange(count, device=dev)
            for index, layer in enumerate(lm.layers):
                if exiting and index == top:
                    live = stays
                    hidden, rotary = hidden[:, live], (rotary[0][:, live], rotary[1][:, live])
                    mask = _causal(len(upper), len(live), embeds.dtype, dev)
                if not self.linear[index]:
                    hidden = layer(hidden, position_embeddings=rotary,
                                   attention_mask=opened if low <= index < top else mask, past_key_values=cache)
                    continue
                residual, normed = hidden, layer.input_layernorm(hidden)
                if aux is None or index >= top:
                    mixed = layer.linear_attn(normed, cache_params=cache)
                else:  # Route only the designated readers through the auxiliary state.
                    mixed = layer.linear_attn(normed, cache_params=aux)
                    main = layer.linear_attn(normed[:, stays], cache_params=cache)
                    own = ~reading[stays] if low <= index < top else torch.ones_like(stays, dtype=torch.bool)
                    mixed[:, stays[own]] = main[:, own]
                hidden = residual + mixed
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            held = torch.cat([held, fed])
            if exiting:
                upper = torch.cat([upper, fed[staying]])
            if window is not None and step >= int(window):
                old_start, old_stop = chunks[step - int(window)]
                held = evict(held, (held >= old_start) & (held < old_stop) & is_video[held] & ~kept[held],
                             [i for i in full if i < top])
            if on_step is not None:
                self._sync()
                on_step(step, time.perf_counter() - tick, int(len(held)))
        rows = self._rows(prompt, is_video, end, keep)
        held = evict(held, ~torch.isin(held, rows), [i for i in full if i < top])
        if exiting:
            upper = evict(upper, ~torch.isin(upper, rows), [i for i in full if i >= top])
        if not torch.equal(held, rows) or (exiting and not torch.equal(upper, rows)):
            raise RuntimeError("stream_memory: the cache does not hold the positions it should")
        memory = self._memory(cache, prompt, rows, end, keep)
        memory["linear"] = {i: (cache.layers[i].conv_states.clone(), cache.layers[i].recurrent_states.clone())
                            for i in range(layers) if self.linear[i]}
        return memory

    def _continue(self, memory: dict, prompt: Prompt, keep: torch.Tensor):
        """Answer using the stored recurrent and full-attention states."""
        dev = self.device
        if not torch.equal(keep, memory["keep"].to(dev)):
            raise ValueError("the memory was built with other kept tokens (the selection depends on the question?)")
        rows, end = memory["rows"].to(dev), memory["end"]
        if self._video_part(prompt)[1] != end or not torch.equal(prompt.input_ids[rows], memory["ids"].to(dev)):
            raise ValueError("the prompt before the question differs from the memory's")
        held = int(len(rows))
        cache = memory["cache"]
        cache.crop(held)  # what an earlier question of the video added (the linear-attention layers ignore it)
        for i, (conv, recurrent) in memory["linear"].items():
            slot = cache.layers[i]
            slot.conv_states.copy_(conv)
            slot.recurrent_states.copy_(recurrent)
            slot.has_previous_state = True
        prefix_len = held + int(prompt.input_ids.shape[0]) - end
        out = self.lm(inputs_embeds=self.embed(prompt.input_ids[end:])[None], position_ids=prompt.position_ids[:, None, end:],
                      past_key_values=cache, use_cache=True)
        return out.past_key_values, self._logprobs(out.last_hidden_state[:, -1])[0], prefix_len

    @torch.inference_mode()
    def rekv_memory(self, tokens: VisualTokens, prompt: Prompt, keep: torch.Tensor, n_local: int = REKV_LOCAL,
                    offload: bool = True, comp: tuple[int, int] | None = None, readers: str = "text", reach: int = 2,
                    state: str = "aux") -> dict:
        """Store one retrieval block per step and carry discarded evidence through the TEC window."""
        from transformers import DynamicCache

        dev, lm = self.device, self.lm
        layers = len(lm.layers)
        keep = keep.to(dev)
        is_video, end = self._video_part(prompt)
        markers = (self.model.config.vision_start_token_id, self.model.config.vision_end_token_id)
        owner = prompt.step_of_pos.to(dev)[:end]
        kept = ~is_video[:end]
        chosen = prompt.video_pos[keep]
        kept[chosen[chosen < end]] = True
        if comp is not None and (readers not in HYBRID_READERS or not 0 <= int(comp[0]) < int(comp[1]) <= layers
                                 or int(reach) < 1):
            raise ValueError(f"rekv_memory: comp is a layer range a < b in the model, readers one of {HYBRID_READERS}, reach >= 1")
        if state not in ("aux", "main"):
            raise ValueError("rekv_memory (Qwen3.5): state is aux or main")
        low, high = (int(comp[0]), int(comp[1])) if comp is not None else (0, 0)
        opening, blocks = retrieval_blocks(owner, tokens.T, kept if comp is None else None)
        embeds = self.embed(prompt.input_ids[:end]).clone()
        embeds[prompt.video_pos] = tokens.feats.reshape(tokens.N, -1).to(embeds.dtype)
        n_init = len(opening)
        cache = WindowCache(n_init, n_local, offload, reach=int(reach) if comp is not None else 0, exit=high)
        states = DynamicCache(config=lm.config)  # the main linear-attention states: where the question starts
        aux = DynamicCache(config=lm.config) if comp is not None and state == "aux" else None
        full = [i for i in range(layers) if not self.linear[i]]
        captured, reps, bounds, past = [], {i: [] for i in full}, [], 0
        hooks = [lm.layers[i].self_attn.k_norm.register_forward_hook(lambda module, args, output: captured.append(output))
                 for i in full]
        try:
            for index, fed in enumerate([opening] + blocks):
                count = len(fed)
                hidden = embeds[None, fed]
                rotary = lm.rotary_emb(hidden, prompt.position_ids[:, None, fed])
                stay = kept[fed]
                stays = stay.nonzero(as_tuple=True)[0]
                lending = index > 0 and comp is not None and not bool(stay.all())
                reading = torch.zeros_like(stay)
                if comp is not None and index > 0:
                    reading = readers_mask(readers, prompt.input_ids[fed], is_video[fed], stay, markers)
                cache.begin(past, stay if lending else None)
                captured.clear()
                for layer_index, layer in enumerate(lm.layers):
                    if lending and layer_index == high:
                        hidden, rotary = hidden[:, stays], (rotary[0][:, stays], rotary[1][:, stays])
                    if not self.linear[layer_index]:
                        if index == 0:
                            mask = _causal(0, count, embeds.dtype, dev)
                        elif comp is not None and layer_index < high:
                            mask = comp_window_mask(n_init, past, stay, cache.lent_length(layer_index),
                                                    reading & (low <= layer_index), n_local, embeds.dtype, dev)
                        else:
                            mask = window_mask(n_init, past, hidden.shape[1], n_local, embeds.dtype, dev)
                        hidden = layer(hidden, position_embeddings=rotary, attention_mask=mask, past_key_values=cache)
                        continue
                    residual, normed = hidden, layer.input_layernorm(hidden)
                    if aux is None or layer_index >= high:
                        mixed = layer.linear_attn(normed, cache_params=states)
                    else:  # Restore the main-state output for retained positions outside the reader set.
                        mixed = layer.linear_attn(normed, cache_params=aux)
                        main = layer.linear_attn(normed[:, stays], cache_params=states)
                        own = ~reading[stays] if low <= layer_index else torch.ones_like(stays, dtype=torch.bool)
                        mixed[:, stays[own]] = main[:, own]
                    hidden = residual + mixed
                    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                staying = int(stay.sum())
                if index > 0:  # a block's representative key per attention layer: [rows, kv heads, d] before the rotary
                    for layer_index, keys in zip(full, captured):
                        rows = keys[0][stay] if lending and layer_index < high else keys[0]
                        reps[layer_index].append(rows.float().mean(0).to(embeds.dtype))
                    bounds.append((past, past + staying))
                past += staying
        finally:
            for hook in hooks:
                hook.remove()
        return {"opening_k": cache.opening_k, "opening_v": cache.opening_v, "blocks_k": cache.blocks_k,
                "blocks_v": cache.blocks_v, "reps": {i: torch.stack(r) for i, r in reps.items()}, "bounds": bounds,
                "n_init": n_init, "end": int(end), "keep": keep.clone(), "positions": past,
                "linear": {i: (states.layers[i].conv_states.clone(), states.layers[i].recurrent_states.clone())
                           for i in range(layers) if self.linear[i]}}

    @torch.inference_mode()
    def rekv_answer(self, memory: dict, prompt: Prompt, topk: int = REKV_TOPK, max_new_tokens: int = REKV_NEW_TOKENS,
                    late: tuple[int, float] | None = None) -> RunOutput:
        """Retrieve blocks for this question and generate the answer greedily."""
        if late is not None or "cache" in memory:
            raise NotImplementedError("Qwen3.5: ReKV's retrieval only (no FlashVID step, no InfiniPot-V memory)")
        dev, lm = self.device, self.lm
        self._sync()
        tick = time.perf_counter()
        end = memory["end"]
        tail_positions = prompt.position_ids[:, None, end:]
        answering, read_blocks = self._rekv_read(memory, prompt, int(tail_positions[0, 0, 0]), topk)
        states = self._stream_states(memory)
        hidden = self.embed(prompt.input_ids[end:][None])
        hidden = self._through(hidden, lm.rotary_emb(hidden, tail_positions), answering, states)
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
            hidden = self._through(hidden, lm.rotary_emb(hidden, self._positions(prompt.next_position + step, 1)),
                                   answering, states)
            logp = self._logprobs(lm.norm(hidden[:, -1]))[0]
            token = int(logp.argmax())
        self._sync()
        timing["decode_s"] = time.perf_counter() - tick
        text = self.tokenizer.decode([t for t in generated if t not in self.eos_ids], skip_special_tokens=True)
        timing.update(read_blocks=len({int(b) for picked in read_blocks.values() for b in picked}),
                      blocks=len(memory["bounds"]))
        return RunOutput(text=text, token_ids=generated, kept_tokens=int(memory["keep"].shape[-1]),
                         prefix_len=answering.length(min(answering.keys)), timing=timing, logprob=float(sum(values)),
                         token_logprobs=values)

    def _rekv_read(self, memory: dict, prompt: Prompt, start: int, topk: int) -> tuple[ReadCache, dict]:
        """Assemble the per-layer memory used by this question."""
        dev, lm = self.device, self.lm
        question = self.tokenizer(prompt.query, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        positions = self._positions(start, question.shape[1])  # where the prompt after the video starts
        hidden = self.embed(question)
        rotary = lm.rotary_emb(hidden, positions)
        states = self._stream_states(memory)  # Answer each question from the same saved recurrent state.
        reading, read_blocks = ReadCache({}, {}, store=False), {}
        for index, layer in enumerate(lm.layers):
            if self.linear[index]:
                hidden = layer(hidden, position_embeddings=rotary, attention_mask=None, past_key_values=states)
                continue
            attn = layer.self_attn
            normed = layer.input_layernorm(hidden)
            query = attn.q_proj(normed).view(*normed.shape[:-1], -1, attn.head_dim * 2).chunk(2, dim=-1)[0]
            query = attn.q_norm(query)  # [1, n, heads, d]
            picked = retrieve(block_scores(memory["reps"][index], query[0].float().mean(0)), topk)
            read_blocks[index] = picked
            fetch = lambda part: torch.cat([memory[f"opening_{part}"][index]]  # noqa: E731
                                           + [memory[f"blocks_{part}"][index][b].to(dev) for b in picked.tolist()], dim=-2)
            reading.keys[index], reading.values[index] = fetch("k"), fetch("v")
            held = reading.length(index)
            hidden = layer(hidden, position_embeddings=rotary, past_key_values=reading,
                           attention_mask=_causal(held, hidden.shape[1], hidden.dtype, dev))
        return ReadCache(reading.keys, reading.values, store=True), read_blocks

    def _through(self, hidden: torch.Tensor, rotary, reading: ReadCache, states) -> torch.Tensor:
        """``hidden`` [1, n, D] through every layer on top of a question's caches: the attention layers read ``reading``,
        the linear-attention layers continue ``states``."""
        for index, layer in enumerate(self.lm.layers):
            if self.linear[index]:
                hidden = layer(hidden, position_embeddings=rotary, attention_mask=None, past_key_values=states)
            else:
                held = reading.length(index)
                hidden = layer(hidden, position_embeddings=rotary, past_key_values=reading,
                               attention_mask=_causal(held, hidden.shape[1], hidden.dtype, self.device))
        return hidden

    def _stream_states(self, memory: dict):
        """A cache holding a copy of the stream's linear-attention states after the video (``memory["linear"]``)."""
        from transformers import DynamicCache

        states = DynamicCache(config=self.lm.config)
        for i, (conv, recurrent) in memory["linear"].items():
            states.update_conv_state(conv, i)  # copied into the cache's own tensors
            states.update_recurrent_state(recurrent, i)
        return states

    def infinipot_memory(self, *args, **kwargs):
        raise NotImplementedError("Qwen3.5: no InfiniPot-V (its linear-attention layers keep no per-position cache to cut)")

    def infinipot_rekv_memory(self, *args, **kwargs):
        raise NotImplementedError("Qwen3.5: no InfiniPot-V (its linear-attention layers keep no per-position cache to cut)")
