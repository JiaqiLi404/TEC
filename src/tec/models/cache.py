"""Cache storage and attention used in the precision and latency experiments."""

import torch


def host_cache(capacity: int):
    """Keep inactive layers in host memory until needed."""
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer

    class HostCache(DynamicCache):
        def __init__(self):
            super().__init__()
            self.buffers = {}  # layer -> (keys, values) in pinned host memory

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            while len(self.layers) <= layer_idx:
                self.layers.append(DynamicLayer())
            layer = self.layers[layer_idx]
            if not layer.is_initialized:
                layer.lazy_initialization(key_states)
                shape = (*key_states.shape[:2], max(int(capacity), key_states.shape[-2]), key_states.shape[-1])
                self.buffers[layer_idx] = tuple(torch.empty(shape, dtype=key_states.dtype, pin_memory=True) for _ in "kv")
            held, new = layer.keys.shape[-2] if layer.keys.dim() == 4 else 0, key_states.shape[-2]
            host_k, host_v = self.buffers[layer_idx]
            if held + new > host_k.shape[-2]:
                raise RuntimeError("stream_memory: the host cache is full")
            dev = key_states.device
            keys = torch.cat([host_k[:, :, :held].to(dev, non_blocking=True), key_states], dim=-2)
            values = torch.cat([host_v[:, :, :held].to(dev, non_blocking=True), value_states], dim=-2)
            host_k[:, :, held:held + new].copy_(key_states, non_blocking=True)
            host_v[:, :, held:held + new].copy_(value_states, non_blocking=True)
            layer.keys, layer.values = host_k[:, :, :held + new], host_v[:, :, :held + new]
            return keys, values

    return HostCache()


def rounded_cache(bits: int):
    """Round new entries on insertion to evaluate reduced-precision accuracy."""
    from transformers import DynamicCache

    from .qattn import fake_quantize

    class FakeQuantCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            return super().update(fake_quantize(key_states, bits), fake_quantize(value_states, bits), layer_idx,
                                  cache_kwargs)

    return FakeQuantCache()


PACKED_ATTENTION = "tec_packed_attention"  # the attention of stream_memory(triton=True) and of its memory's answers


def packed_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Apply the stream's visibility rules while reading its packed cache."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from .qattn import QuantKV, attention, dequantize

    bits = key.bits if isinstance(key, QuantKV) else 16
    if not query.is_cuda:
        if bits != 16:
            key, value = dequantize(key, query.dtype), dequantize(value, query.dtype)
        if attention_mask is not None:
            return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                          **kwargs)
        count, available = query.shape[2], key.shape[2]
        mask = torch.ones(count, available, dtype=torch.bool, device=query.device).tril(available - count)
        out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling,
                                                               enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None
    return attention(query, key, value, scaling, bits), None


def packed_cache(bits: int):
    """Append encoded entries while preserving the attention layout."""
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer

    from .qattn import empty, quantize_into

    def cut(q, index):
        return q._replace(codes=q.codes[:, :, index], scale=q.scale[:, :, index],
                          low=None if q.low is None else q.low[:, :, index])

    class QuantConcatCache(DynamicCache):
        def __init__(self):
            super().__init__()
            self.parts = {}  # layer -> (keys, values) as QuantKV

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            while len(self.layers) <= layer_idx:
                self.layers.append(DynamicLayer())
            if not self.layers[layer_idx].is_initialized:
                self.layers[layer_idx].lazy_initialization(key_states)
            old = self.parts.get(layer_idx)
            held = 0 if old is None else old[0].codes.shape[2]
            grown = []
            for i, states in enumerate((key_states, value_states)):
                parts = empty(states, held + states.shape[-2], bits)
                if old is not None:
                    for part, before in zip(parts[:3], old[i][:3]):
                        if part is not None:
                            part[:, :, :held].copy_(before)
                quantize_into(states, parts, held)
                grown.append(parts)
            self.parts[layer_idx] = tuple(grown)
            self._expose(layer_idx)
            return self.parts[layer_idx]

        def _expose(self, index: int) -> None:
            keys, values = self.parts[index]
            self.layers[index].keys, self.layers[index].values = keys.codes, values.codes

        def drop(self, layers, gone: torch.Tensor) -> None:  # an index copy, as the masked stream evicts
            stay = (~gone).nonzero(as_tuple=True)[0]
            for index in layers:
                self.parts[index] = tuple(cut(q, stay) for q in self.parts[index])
                self._expose(index)

        def crop(self, max_length: int):
            for index, (keys, _) in list(self.parts.items()):
                if keys.codes.shape[2] > max_length:
                    self.parts[index] = tuple(cut(q, slice(0, int(max_length))) for q in self.parts[index])
                    self._expose(index)

        def nbytes(self) -> int:
            return sum(part.numel() * part.element_size() for pair in self.parts.values() for q in pair for part in q[:3]
                       if part is not None)

    return QuantConcatCache()
