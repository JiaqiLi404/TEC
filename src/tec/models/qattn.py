"""Read BF16, INT8 or grouped INT4 cache entries directly in the attention kernel."""

from __future__ import annotations

from typing import NamedTuple

import torch

GROUP4 = 32  # channels per scale and minimum at 4 bits
HALF = 64  # a head's two halves (head_dim 128)


class QuantKV(NamedTuple):
    """Store cache codes and scales at the chosen precision."""
    codes: torch.Tensor
    scale: torch.Tensor
    low: torch.Tensor | None
    bits: int

    @property
    def shape(self):  # the keys' or values' shape as a cache reports it: [b, h, n, head_dim]
        b, h, n, width = self.codes.shape
        return torch.Size((b, h, n, width * 8 // self.bits))


def quantize(x: torch.Tensor, bits: int) -> QuantKV:
    """Encode keys or values at the chosen cache precision."""
    if int(bits) == 8:
        scale = (x.float().abs().amax(dim=-1) / 127).clamp_min(1e-8).half()
        codes = (x.float() / scale.float()[..., None]).round_().clamp_(-127, 127).to(torch.int8)
        return QuantKV(codes, scale, None, 8)
    if int(bits) != 4:
        raise ValueError("bits is 8 or 4")
    *lead, width = x.shape
    group = min(GROUP4, width // 2)
    if width % (2 * group):
        raise ValueError("a 4-bit head is a whole number of groups in each half")
    grouped = x.float().reshape(*lead, width // group, group)
    low = grouped.amin(dim=-1).half()
    scale = ((grouped.amax(dim=-1) - low.float()) / 15).clamp_min(1e-8).half()
    codes = ((grouped - low.float()[..., None]) / scale.float()[..., None]).round_().clamp_(0, 15).to(torch.uint8)
    codes = codes.reshape(*lead, width)
    return QuantKV(codes[..., :width // 2] | (codes[..., width // 2:] << 4), scale, low, 4)


def empty(x: torch.Tensor, n: int, bits: int) -> QuantKV:
    """Uninitialised parts (codes, scales, minima) for ``n`` positions of keys or values shaped like ``x`` [b, h, *, d],
    quantised to ``bits`` - what ``quantize_into`` writes into."""
    b, h, _, width = x.shape
    if int(bits) == 8:
        return QuantKV(x.new_empty((b, h, n, width), dtype=torch.int8), x.new_empty((b, h, n), dtype=torch.float16), None, 8)
    groups = width // min(GROUP4, width // 2)
    return QuantKV(x.new_empty((b, h, n, width // 2), dtype=torch.uint8),
                   x.new_empty((b, h, n, groups), dtype=torch.float16), x.new_empty((b, h, n, groups), dtype=torch.float16), 4)


def dequantize(q: QuantKV, dtype=torch.float32) -> torch.Tensor:
    """``quantize``'s inverse: [b, h, n, d] in ``dtype``."""
    if q.bits == 8:
        return (q.codes.float() * q.scale.float()[..., None]).to(dtype)
    codes = torch.cat([q.codes & 0x0F, q.codes >> 4], dim=-1).float()
    *lead, width = codes.shape
    groups = q.scale.shape[-1]
    grouped = codes.reshape(*lead, groups, width // groups) * q.scale.float()[..., None] + q.low.float()[..., None]
    return grouped.reshape(*lead, width).to(dtype)


def fake_quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    """``x`` quantised to ``bits`` and back, in its dtype: what attention reads from such a cache."""
    return dequantize(quantize(x, bits), x.dtype)


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def partial(Q, K, V, KS, KL, VS, VL, Acc, Mx, Lx, sq_h, sq_m, sk_h, sk_n, sv_h, sv_n, sks_h, sks_n, svs_h, svs_n,
                N, M, rows, rows_pad, split_len, qk_scale,
                GQA: tl.constexpr, BITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                H2: tl.constexpr, F16: tl.constexpr):
        kvh, mb, sp = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        r = mb * BLOCK_M + tl.arange(0, BLOCK_M)  # packed rows: query r // GQA of head kvh * GQA + r % GQA
        qi = r // GQA
        valid = r < rows
        d = tl.arange(0, H2)
        qp = Q + (kvh * GQA + r % GQA)[:, None] * sq_h + qi[:, None] * sq_m + d[None, :]
        q_lo = tl.load(qp, mask=valid[:, None], other=0.0)
        q_hi = tl.load(qp + H2, mask=valid[:, None], other=0.0)
        if F16:  # the quantised caches: FP16 products (an 8-bit code converts to FP16 in one instruction)
            q_lo = q_lo.to(tl.float16)
            q_hi = q_hi.to(tl.float16)
        start = sp * split_len
        end = tl.minimum(start + split_len, N)
        last = N - M + qi  # the last key a row reads (the new positions are causal among themselves)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc_lo = tl.zeros([BLOCK_M, H2], tl.float32)
        acc_hi = tl.zeros([BLOCK_M, H2], tl.float32)
        for n0 in range(start, end, BLOCK_N):
            n = n0 + tl.arange(0, BLOCK_N)
            inside = n < end
            # keys read transposed, [half of a head, keys]: the converted codes feed the product as its second operand
            kp = K + kvh * sk_h + n[None, :] * sk_n + d[:, None]
            if BITS == 16:
                k_lo = tl.load(kp, mask=inside[None, :], other=0.0)
                k_hi = tl.load(kp + H2, mask=inside[None, :], other=0.0)
                s = tl.dot(q_lo, k_lo) + tl.dot(q_hi, k_hi)
            elif BITS == 8:  # dequantised in registers (a converted 8-bit operand would be read from shared memory slowly)
                ks = tl.load(KS + kvh * sks_h + n * sks_n, mask=inside, other=0.0).to(tl.float32)
                k_lo = (tl.load(kp, mask=inside[None, :], other=0).to(tl.float32) * ks[None, :]).to(q_lo.dtype)
                k_hi = (tl.load(kp + H2, mask=inside[None, :], other=0).to(tl.float32) * ks[None, :]).to(q_lo.dtype)
                s = tl.dot(q_lo, k_lo) + tl.dot(q_hi, k_hi)
            else:
                packed = tl.load(kp, mask=inside[None, :], other=0)
                gp = KS + kvh * sks_h + n * sks_n
                lp = KL + kvh * sks_h + n * sks_n
                first = d[:, None] < 32
                s_lo = tl.where(first, tl.load(gp, mask=inside, other=0.0)[None, :],
                                tl.load(gp + 1, mask=inside, other=0.0)[None, :]).to(tl.float32)
                s_hi = tl.where(first, tl.load(gp + 2, mask=inside, other=0.0)[None, :],
                                tl.load(gp + 3, mask=inside, other=0.0)[None, :]).to(tl.float32)
                z_lo = tl.where(first, tl.load(lp, mask=inside, other=0.0)[None, :],
                                tl.load(lp + 1, mask=inside, other=0.0)[None, :]).to(tl.float32)
                z_hi = tl.where(first, tl.load(lp + 2, mask=inside, other=0.0)[None, :],
                                tl.load(lp + 3, mask=inside, other=0.0)[None, :]).to(tl.float32)
                k_lo = ((packed & 15).to(tl.float32) * s_lo + z_lo).to(q_lo.dtype)
                k_hi = ((packed >> 4).to(tl.float32) * s_hi + z_hi).to(q_lo.dtype)
                s = tl.dot(q_lo, k_lo) + tl.dot(q_hi, k_hi)
            s = s * qk_scale
            s = tl.where(inside[None, :] & (n[None, :] <= last[:, None]), s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc_lo = acc_lo * alpha[:, None]
            acc_hi = acc_hi * alpha[:, None]
            if BITS == 16:
                vp = V + kvh * sv_h + n[:, None] * sv_n + d[None, :]
                v_lo = tl.load(vp, mask=inside[:, None], other=0.0)
                v_hi = tl.load(vp + H2, mask=inside[:, None], other=0.0)
            elif BITS == 8:
                vp = V + kvh * sv_h + n[:, None] * sv_n + d[None, :]
                vs = tl.load(VS + kvh * svs_h + n * svs_n, mask=inside, other=0.0).to(tl.float32)
                v_lo = (tl.load(vp, mask=inside[:, None], other=0).to(tl.float32) * vs[:, None]).to(q_lo.dtype)
                v_hi = (tl.load(vp + H2, mask=inside[:, None], other=0).to(tl.float32) * vs[:, None]).to(q_lo.dtype)
            else:
                packed = tl.load(V + kvh * sv_h + n[:, None] * sv_n + d[None, :], mask=inside[:, None], other=0)
                gp = VS + kvh * svs_h + n * svs_n
                lp = VL + kvh * svs_h + n * svs_n
                first = d[None, :] < 32
                s_lo = tl.where(first, tl.load(gp, mask=inside, other=0.0)[:, None],
                                tl.load(gp + 1, mask=inside, other=0.0)[:, None]).to(tl.float32)
                s_hi = tl.where(first, tl.load(gp + 2, mask=inside, other=0.0)[:, None],
                                tl.load(gp + 3, mask=inside, other=0.0)[:, None]).to(tl.float32)
                z_lo = tl.where(first, tl.load(lp, mask=inside, other=0.0)[:, None],
                                tl.load(lp + 1, mask=inside, other=0.0)[:, None]).to(tl.float32)
                z_hi = tl.where(first, tl.load(lp + 2, mask=inside, other=0.0)[:, None],
                                tl.load(lp + 3, mask=inside, other=0.0)[:, None]).to(tl.float32)
                v_lo = ((packed & 15).to(tl.float32) * s_lo + z_lo).to(q_lo.dtype)
                v_hi = ((packed >> 4).to(tl.float32) * s_hi + z_hi).to(q_lo.dtype)
            pb = p.to(q_lo.dtype)
            acc_lo += tl.dot(pb, v_lo)
            acc_hi += tl.dot(pb, v_hi)
            m_i = m_new
        at = (kvh * tl.num_programs(2) + sp) * rows_pad + r
        tl.store(Mx + at, m_i, mask=valid)
        tl.store(Lx + at, l_i, mask=valid)
        tl.store(Acc + at[:, None] * (2 * H2) + d[None, :], acc_lo, mask=valid[:, None])
        tl.store(Acc + at[:, None] * (2 * H2) + H2 + d[None, :], acc_hi, mask=valid[:, None])

    @triton.jit
    def combine(Acc, Mx, Lx, Out, so_m, so_h, rows, rows_pad, splits,
                GQA: tl.constexpr, BLOCK_R: tl.constexpr, D: tl.constexpr):
        kvh, rb = tl.program_id(0), tl.program_id(1)
        r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
        valid = r < rows
        d = tl.arange(0, D)
        m = tl.full([BLOCK_R], float("-inf"), tl.float32)
        for sp in range(0, splits):
            m = tl.maximum(m, tl.load(Mx + (kvh * splits + sp) * rows_pad + r, mask=valid, other=float("-inf")))
        m = tl.where(m == float("-inf"), 0.0, m)
        num = tl.zeros([BLOCK_R, D], tl.float32)
        den = tl.zeros([BLOCK_R], tl.float32)
        for sp in range(0, splits):
            at = (kvh * splits + sp) * rows_pad + r
            w = tl.exp2(tl.load(Mx + at, mask=valid, other=float("-inf")) - m)
            den += w * tl.load(Lx + at, mask=valid, other=0.0)
            num += w[:, None] * tl.load(Acc + at[:, None] * D + d[None, :], mask=valid[:, None], other=0.0)
        out = num / den[:, None]
        tl.store(Out + (r // GQA)[:, None] * so_m + (kvh * GQA + r % GQA)[:, None] * so_h + d[None, :],
                 out.to(Out.dtype.element_ty), mask=valid[:, None])

    @triton.jit
    def quantize_into(X, C, S, Z, sx_h, sx_n, sc_h, sc_n, ss_h, ss_n, start, BITS: tl.constexpr, H2: tl.constexpr):
        h, i = tl.program_id(0), tl.program_id(1)  # one token of one key-value head
        d = tl.arange(0, H2)
        x_lo = tl.load(X + h * sx_h + i * sx_n + d).to(tl.float32)
        x_hi = tl.load(X + h * sx_h + i * sx_n + H2 + d).to(tl.float32)
        out = C + h * sc_h + (start + i) * sc_n
        sp = S + h * ss_h + (start + i) * ss_n
        if BITS == 8:  # as quantize: the scale rounded to FP16 first, the codes from it
            amax = tl.maximum(tl.max(tl.abs(x_lo), 0), tl.max(tl.abs(x_hi), 0))
            scale = tl.maximum(amax / 127.0, 1e-8).to(tl.float16)
            sf = scale.to(tl.float32)
            tl.store(out + d, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(x_lo / sf), -127.0), 127.0).to(tl.int8))
            tl.store(out + H2 + d, tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(x_hi / sf), -127.0), 127.0).to(tl.int8))
            tl.store(sp, scale)
        else:  # groups of 32 channels: two in each half; the minimum rounded to FP16 first, then the step, then the codes
            g_lo = tl.reshape(x_lo, [2, 32])
            g_hi = tl.reshape(x_hi, [2, 32])
            low_lo = tl.min(g_lo, 1).to(tl.float16)
            low_hi = tl.min(g_hi, 1).to(tl.float16)
            step_lo = tl.maximum((tl.max(g_lo, 1) - low_lo.to(tl.float32)) / 15.0, 1e-8).to(tl.float16)
            step_hi = tl.maximum((tl.max(g_hi, 1) - low_hi.to(tl.float32)) / 15.0, 1e-8).to(tl.float16)
            c_lo = tl.extra.cuda.libdevice.rint((g_lo - low_lo.to(tl.float32)[:, None]) / step_lo.to(tl.float32)[:, None])
            c_hi = tl.extra.cuda.libdevice.rint((g_hi - low_hi.to(tl.float32)[:, None]) / step_hi.to(tl.float32)[:, None])
            c_lo = tl.reshape(tl.minimum(tl.maximum(c_lo, 0.0), 15.0).to(tl.uint8), [H2])
            c_hi = tl.reshape(tl.minimum(tl.maximum(c_hi, 0.0), 15.0).to(tl.uint8), [H2])
            tl.store(out + d, c_lo | (c_hi << 4))
            two = tl.arange(0, 2)
            zp = Z + h * ss_h + (start + i) * ss_n
            tl.store(sp + two, step_lo)
            tl.store(sp + 2 + two, step_hi)
            tl.store(zp + two, low_lo)
            tl.store(zp + 2 + two, low_hi)

    return partial, combine, quantize_into


_KERNELS = None
_SMS = {}


def quantize_into(x: torch.Tensor, buffer: QuantKV, start: int) -> None:
    """``quantize(x)`` [1, h, n, 128] written into the cache ``buffer`` at positions ``start``.. (its codes, scales and
    minima), in one kernel on a GPU."""
    if not x.is_cuda:
        rows = quantize(x, buffer.bits)
        for part, written in zip(buffer[:3], rows[:3]):
            if part is not None:
                part[:, :, start:start + x.shape[2]].copy_(written)
        return
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _kernels()
    _, heads, count, width = x.shape
    if width != 2 * HALF:
        raise ValueError("quantize_into: head_dim 128")
    low = buffer.low if buffer.bits == 4 else buffer.scale
    _KERNELS[2][(heads, count)](x, buffer.codes, buffer.scale, low, x.stride(1), x.stride(2), buffer.codes.stride(1),
                                buffer.codes.stride(2), buffer.scale.stride(1), buffer.scale.stride(2), int(start),
                                BITS=int(buffer.bits), H2=HALF, num_warps=1)


def attention(query: torch.Tensor, key, value, scaling: float, bits: int, config: dict | None = None) -> torch.Tensor:
    """Compute attention over packed cache entries."""
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _kernels()
    partial, combine = _KERNELS[:2]
    _, heads, count, width = query.shape
    k = key if bits == 16 else key.codes
    v = value if bits == 16 else value.codes
    kv_heads, seen = k.shape[1], k.shape[2]
    if width != 2 * HALF or heads % kv_heads or k.shape[0] != 1:
        raise ValueError("attention: batch 1, head_dim 128, query heads a multiple of the key-value heads")
    gqa = heads // kv_heads
    rows = count * gqa
    ctas = 4 if seen >= 100_000 else 8 if rows > 64 else 2
    cfg = {"block_m": 64, "block_n": 64, "warps": 4, "stages": 2, "f16": bits != 16, "ctas": ctas, **(config or {})}
    block_m = 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else int(cfg["block_m"])
    blocks_m = -(-rows // block_m)
    block_n = int(cfg["block_n"])
    if query.device not in _SMS:
        _SMS[query.device] = torch.cuda.get_device_properties(query.device).multi_processor_count
    sms = _SMS[query.device]
    splits = max(1, min(-(-seen // block_n), -(-int(cfg["ctas"]) * sms // (kv_heads * blocks_m))))
    split_len = -(-(-(-seen // splits)) // block_n) * block_n
    splits = -(-seen // split_len)
    rows_pad = blocks_m * block_m
    acc = torch.empty(kv_heads, splits, rows_pad, width, dtype=torch.float32, device=query.device)
    mx = torch.empty(kv_heads, splits, rows_pad, dtype=torch.float32, device=query.device)
    lx = torch.empty_like(mx)
    if bits == 16:
        ks = kl = vs = vl = k  # unused
        sks = svs = (0, 0, 0)
    else:
        ks, kl, vs, vl = key.scale, key.low if bits == 4 else key.scale, value.scale, value.low if bits == 4 else value.scale
        sks, svs = key.scale.stride()[:3], value.scale.stride()[:3]
    partial[(kv_heads, blocks_m, splits)](
        query, k, v, ks, kl, vs, vl, acc, mx, lx, query.stride(1), query.stride(2), k.stride(1), k.stride(2),
        v.stride(1), v.stride(2), sks[1], sks[2], svs[1], svs[2], seen, count, rows, rows_pad, split_len,
        float(scaling) * 1.4426950408889634, GQA=gqa, BITS=int(bits), BLOCK_M=block_m, BLOCK_N=block_n, H2=HALF,
        F16=bool(cfg["f16"]) and bits != 16, num_warps=int(cfg["warps"]), num_stages=int(cfg["stages"]))
    out = torch.empty(1, count, heads, width, dtype=query.dtype, device=query.device)
    combine[(kv_heads, -(-rows // 32))](acc, mx, lx, out, out.stride(1), out.stride(2), rows, rows_pad, splits, GQA=gqa,
                                        BLOCK_R=32, D=width, num_warps=4)
    return out
