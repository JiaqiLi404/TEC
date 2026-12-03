"""Store language-model linear weights in INT8 with one scale per output channel."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_KERNEL = None


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def matmul(X, W, S, Y, M, N, K, sx_m, sw_n, sy_m,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pn, pm = tl.program_id(0), tl.program_id(1)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        scale = tl.load(S + rn, mask=rn < N, other=0.0)
        for k0 in range(0, K, BLOCK_K):  # K is a whole number of blocks (asserted by the caller)
            a = tl.load(X + rm[:, None] * sx_m + (k0 + rk)[None, :], mask=rm[:, None] < M, other=0.0)
            b = tl.load(W + rn[None, :] * sw_n + (k0 + rk)[:, None], mask=rn[None, :] < N, other=0)
            # dequantised in registers (a converted 8-bit operand would be read from shared memory slowly)
            acc += tl.dot(a, (b.to(tl.float32) * scale[None, :]).to(a.dtype))
        tl.store(Y + rm[:, None] * sy_m + rn[None, :], acc.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))

    return matmul


def int8_matmul(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, config: dict | None = None) -> torch.Tensor:
    """``x`` [m, k] times the dequantised ``codes`` [n, k] (int8) x ``scale`` [n], transposed: [m, n] in ``x``'s dtype."""
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _kernel()
    m, k = x.shape
    n = codes.shape[0]
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    cfg = {"block_n": 32 if n >= 8192 else 16, "block_k": 128, "warps": 4, "stages": 4, **(config or {})}
    if -(-m // block_m) * -(-n // cfg["block_n"]) >= 4 * sms and cfg["block_n"] < 64:  # many rows: wider blocks
        cfg["block_n"] = 64
    if k % cfg["block_k"]:
        raise ValueError("int8_matmul: the inner size is a whole number of blocks")
    x = x.contiguous()
    y = torch.empty(m, n, dtype=x.dtype, device=x.device)
    grid = (-(-n // cfg["block_n"]), -(-m // block_m))
    _KERNEL[grid](x, codes, scale, y, m, n, k, x.stride(0), codes.stride(0), y.stride(0), BLOCK_M=block_m,
                  BLOCK_N=cfg["block_n"], BLOCK_K=cfg["block_k"], num_warps=cfg["warps"], num_stages=cfg["stages"])
    return y


class Int8Linear(torch.nn.Module):
    """A linear layer whose weight is stored as INT8 codes (per output channel) and a FP32 scale a row."""

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        w = linear.weight.detach()
        scale = (w.float().abs().amax(dim=1) / 127).clamp_min(1e-8)
        self.register_buffer("codes", (w.float() / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale)
        self.bias = linear.bias
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        if flat.is_cuda:
            out = int8_matmul(flat, self.codes, self.scale)
        else:  # Use the same dequantized weights for the CPU path.
            out = F.linear(flat, (self.codes.float() * self.scale[:, None]).to(x.dtype))
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*x.shape[:-1], self.out_features)


def quantize_weights(lm) -> int:
    """Every linear layer of the language model's decoder layers (attention projections, MLP) replaced by an
    ``Int8Linear``, in place; returns how many."""
    count = 0
    for layer in lm.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(parent, name, Int8Linear(child))
                    count += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return count
