# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton latent KV attention kernels for SM120 (RTX 5090, vLLM v0.35.0)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, tldevice, triton

MLA_INT4_STRIDE_BYTES = 256
MLA_INT4_BF16_WIDTH = 128
MLA_INT4_FP8_WIDTH = 256
MLA_SCALE_VISIT_STRIDE = 32

_SHEAR_TILE = tl.constexpr(128)
_CACHED_NUM_SMS: int | None = None


def _get_num_sms() -> int:
    global _CACHED_NUM_SMS
    if _CACHED_NUM_SMS is None:
        if torch.cuda.is_available():
            _CACHED_NUM_SMS = int(
                torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            )
        else:
            _CACHED_NUM_SMS = 170
    return _CACHED_NUM_SMS


def plan_mla_decode_splits(
    num_reqs: int, max_query_len: int, block_m: int = 32, num_heads: int = 24
) -> int:
    """Select Split-KV split count based on batch shape (CUDA-graph safe)."""
    m_tiles = triton.cdiv(max_query_len * num_heads, block_m)
    base_ctas = max(1, num_reqs * m_tiles)
    num_sms = _get_num_sms()
    eff_waves = 1 if base_ctas <= 4 else 2
    target_ctas = num_sms * eff_waves
    splits = max(2, target_ctas // base_ctas)
    return max(1, min(splits, num_sms))


# ---------------------------------------------------------------------------
# 0. Shared Self-Contained Kernels: Split-KV Combine & Chunked Prefill GQA
# ---------------------------------------------------------------------------


@triton.jit
def _mla_decode_combine_kernel(
    OPart,
    LsePart,
    OutLat,
    LseOut,
    stride_op_s,
    stride_op_t,
    stride_op_h,
    stride_lp_s,
    stride_lp_t,
    stride_ol_t,
    stride_ol_h,
    stride_lo_t,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d_tile = tl.program_id(2)

    splits = tl.arange(0, BLOCK_S)
    s_mask = splits < NUM_SPLITS
    lse_s = tl.load(
        LsePart + splits.to(tl.int64) * stride_lp_s + tok * stride_lp_t + head,
        mask=s_mask,
        other=float("-inf"),
    )
    m = tl.max(lse_s, axis=0)
    empty = m == float("-inf")
    m_safe = tl.where(empty, 0.0, m)
    w = tl.where(s_mask & (lse_s > float("-inf")), tl.exp2(lse_s - m_safe), 0.0)
    w_sum = tl.sum(w, axis=0)
    lse_final = tl.where(
        empty | (w_sum == 0.0),
        float("-inf"),
        (m_safe + tl.log2(tl.where(w_sum > 0.0, w_sum, 1.0))) * 0.6931471805599453,
    )
    if d_tile == 0:
        tl.store(LseOut + tok * stride_lo_t + head, lse_final)

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    w_norm = w / tl.where(w_sum > 0.0, w_sum, 1.0)
    o_ptrs = (
        OPart
        + splits.to(tl.int64)[:, None] * stride_op_s
        + tok * stride_op_t
        + head * stride_op_h
        + offs_d[None, :]
    )
    o_vals = tl.load(o_ptrs, mask=s_mask[:, None], other=0.0)
    o_merged = tl.sum(o_vals * w_norm[:, None], axis=0)
    tl.store(
        OutLat + tok * stride_ol_t + head * stride_ol_h + offs_d,
        o_merged.to(OutLat.dtype.element_ty),
    )


@triton.jit
def _mla_prefill_chunk_kernel(
    Q,
    K,
    V,
    Rel,
    SeqLenPtr,
    Out,
    Lse,
    softmax_scale,
    q_len,
    k0,
    klen,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_rel_t,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_REL: tl.constexpr,
    UPDATE: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634

    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return

    seqlen_k = tl.load(SeqLenPtr)
    past = seqlen_k - q_len
    eff_klen = tl.maximum(tl.minimum(klen, seqlen_k - k0), 0)

    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    if (pos_hi < k0) or (eff_klen <= 0):
        if not UPDATE:
            rows = tl.arange(0, BLOCK_M)
            tok = first_tok + rows // G
            row_valid = (rows < TOKENS * G) & (tok < q_len)
            head = kv_head * G + rows % G
            offs_d = tl.arange(0, D)
            tl.store(
                Out
                + tok.to(tl.int64)[:, None] * stride_out_t
                + head[:, None] * stride_out_h
                + offs_d[None, :],
                tl.zeros([BLOCK_M, D], tl.float32),
                mask=row_valid[:, None],
            )
            tl.store(
                Lse + head * stride_lse_h + tok.to(tl.int64) * stride_lse_t,
                tl.full([BLOCK_M], float("-inf"), tl.float32),
                mask=row_valid,
            )
        return

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = tok.to(tl.int64)
    pos = past + tok

    k_max = tl.minimum(eff_klen, pos_hi - k0 + 1)
    num_iters = (k_max + BLOCK_N - 1) // BLOCK_N

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    if HAS_REL:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    k_base = K + kv_head * stride_k_h
    v_base = V + kv_head * stride_v_h

    if HAS_REL:
        n_fast_hi = tl.maximum(pos_lo + 1 - E - k0, 0) // BLOCK_N
        num_fast = tl.minimum(num_iters, n_fast_hi)
    else:
        num_fast = tl.minimum(
            num_iters,
            tl.maximum(tl.minimum(eff_klen, pos_lo + 1 - k0), 0) // BLOCK_N,
        )

    for i in range(num_fast):
        local_k = (i * BLOCK_N + offs_n).to(tl.int64)
        k = tl.trans(
            tl.load(k_base + local_k[:, None] * stride_k_t + offs_d[None, :]).to(q.dtype)
        )
        s = tl.dot(q, k) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + local_k[:, None] * stride_v_t + offs_d[None, :]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for i in range(num_fast, num_iters):
        local_k = i * BLOCK_N + offs_n
        key_valid = local_k < eff_klen
        keys = k0 + local_k
        k = tl.trans(
            tl.load(
                k_base + local_k.to(tl.int64)[:, None] * stride_k_t + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        )
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if HAS_REL:
            in_extent = visible & (dist < E) & row_valid[:, None]
            bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            v_base + local_k.to(tl.int64)[:, None] * stride_v_t + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse_new = tl.where(
        empty,
        float("-inf"),
        (m_i + tl.log2(tl.where(empty, 1.0, l_i))) * 0.6931471805599453,
    )

    out_ptrs = (
        Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :]
    )
    lse_ptrs = Lse + head * stride_lse_h + token * stride_lse_t

    if UPDATE:
        lse_old = tl.load(lse_ptrs, mask=row_valid, other=float("-inf"))
        o_old = tl.load(out_ptrs, mask=row_valid[:, None], other=0.0)
        m_comb = tl.maximum(lse_old, lse_new)
        both_empty = m_comb == float("-inf")
        m_safe = tl.where(both_empty, 0.0, m_comb)
        w_old = tl.where(lse_old > float("-inf"), tl.exp2((lse_old - m_safe) * LOG2E), 0.0)
        w_new = tl.where(lse_new > float("-inf"), tl.exp2((lse_new - m_safe) * LOG2E), 0.0)
        denom = w_old + w_new
        inv_d = 1.0 / tl.where(denom > 0.0, denom, 1.0)
        o_comb = o_old * (w_old * inv_d)[:, None] + o * (w_new * inv_d)[:, None]
        lse_comb = tl.where(
            both_empty | (denom == 0.0),
            float("-inf"),
            m_safe + tl.log2(tl.where(denom > 0.0, denom, 1.0)) * 0.6931471805599453,
        )
        tl.store(out_ptrs, o_comb, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse_comb, mask=row_valid)
    else:
        tl.store(out_ptrs, o, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse_new, mask=row_valid)


def mla_compress_decompress_kv_pages(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    w_dkv: torch.Tensor,
    w_ukv: torch.Tensor,
) -> None:
    """Reference fallback for uncompressed KV pages."""
    valid = slot_mapping >= 0
    if not valid.any():
        return
    slots = slot_mapping[valid]
    page = key_cache.shape[1]
    blk = slots // page
    off = slots % page
    orig_dtype = key_cache.dtype
    k = key_cache[blk, off].to(torch.bfloat16)
    v = value_cache[blk, off].to(torch.bfloat16)
    kv = torch.cat([k.flatten(1), v.flatten(1)], dim=-1)
    kv_rec = F.linear(F.linear(kv, w_dkv), w_ukv)
    half = kv_rec.shape[-1] // 2
    key_cache[blk, off] = kv_rec[:, :half].view_as(k).to(orig_dtype)
    value_cache[blk, off] = kv_rec[:, half:].view_as(v).to(orig_dtype)


# ---------------------------------------------------------------------------
# 1. Quantize & Pack [T, 512] BF16 -> Cache_u8 [B, PAGE, 256] + Scale_u8 [B, PAGE, 256]
#    (Hardware SM120 native `tl.float8e4nv` scale encoding!)
# ---------------------------------------------------------------------------


@triton.jit
def _mla_int4_write_kernel(
    C_in,           # [T, 512] bf16
    Cache_u8,       # [NumBlocks, PAGE, 256] uint8
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8 (visit v owns [v*32 .. v*32+7])
    SlotMap,        # [T] int64
    visit_idx,      # int32 in 0..7
    stride_in_t,
    stride_c_blk,
    stride_c_slot,
    stride_s_blk,
    stride_s_slot,
    PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)  # group 0..7 (64 dims -> 32 packed bytes + 1 fp8 scale)
    slot = tl.load(SlotMap + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // PAGE
    off = slot % PAGE
    dst_c = Cache_u8 + blk * stride_c_blk + off * stride_c_slot
    dst_s = Scale_u8 + blk * stride_s_blk + off * stride_s_slot + visit_idx * 32

    src_g = C_in + t * stride_in_t + g * 64
    idx32 = tl.arange(0, 32)
    x_lo = tl.load(src_g + idx32 * 2).to(tl.float32)
    x_hi = tl.load(src_g + idx32 * 2 + 1).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    amax = tl.maximum(amax, 1e-6)
    sc_raw = tl.minimum(tl.maximum(tl.div_rn(amax, 7.0), 0.001953125), 448.0)
    sc_fp8 = sc_raw.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    sc_f32 = tl.maximum(sc_fp8.to(tl.float32), 1e-6)

    q_lo = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_lo, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    q_hi = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_hi, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    packed = ((q_lo & 0xF) | ((q_hi & 0xF) << 4)).to(tl.uint8)

    tl.store(dst_c + g * 32 + idx32, packed)
    tl.store(dst_s + g, sc_fp8.to(tl.uint8, bitcast=True))


def mla_int4_write_cache(
    c_in: torch.Tensor,         # [T, 512] bf16
    cache_raw: torch.Tensor,    # [NumBlocks, PAGE, 128] bf16 OR [NumBlocks, PAGE, 256] uint8
    scale_raw: torch.Tensor,    # [NumBlocks, PAGE, 128] bf16 OR [NumBlocks, PAGE, 256] uint8
    slot_mapping: torch.Tensor, # [T] int64/int32
    visit_idx: int,
) -> None:
    T = c_in.shape[0]
    if T == 0:
        return
    assert c_in.shape[1] == 512 and 0 <= visit_idx < 8
    cache_u8 = cache_raw.view(torch.uint8)
    scale_u8 = scale_raw.view(torch.uint8)
    assert cache_u8.shape[2] == MLA_INT4_STRIDE_BYTES and scale_u8.shape[2] == MLA_INT4_STRIDE_BYTES
    _mla_int4_write_kernel[(T, 8)](
        c_in,
        cache_u8,
        scale_u8,
        slot_mapping,
        visit_idx,
        c_in.stride(0),
        cache_u8.stride(0),
        cache_u8.stride(1),
        scale_u8.stride(0),
        scale_u8.stride(1),
        PAGE=cache_u8.shape[1],
        num_warps=2,
    )


# ---------------------------------------------------------------------------
# 2. Gather & Dequantize Chunk [k0 : k0 + klen] -> BF16 [klen, 512] (Prefill)
# ---------------------------------------------------------------------------


@triton.jit
def _mla_int4_gather_dequant_kernel(
    Cache_u8,
    Scale_u8,
    BlockTableReq,
    C_out,
    visit_idx,
    k0,
    klen,
    stride_c_blk,
    stride_c_slot,
    stride_s_blk,
    stride_s_slot,
    stride_out_t,
    PAGE: tl.constexpr,
):
    local_t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    if local_t >= klen:
        return
    gpos = k0 + local_t
    page = tl.load(BlockTableReq + gpos // PAGE).to(tl.int64)
    slot = gpos % PAGE
    src_c = Cache_u8 + page * stride_c_blk + slot * stride_c_slot
    src_s = Scale_u8 + page * stride_s_blk + slot * stride_s_slot + visit_idx * 32

    idx32 = tl.arange(0, 32)
    packed = tl.load(src_c + g * 32 + idx32).to(tl.int32)
    sc = tl.load(src_s + g).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    q_lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    q_hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc

    dst_g = C_out + local_t * stride_out_t + g * 64
    tl.store(dst_g + idx32 * 2, q_lo.to(tl.bfloat16))
    tl.store(dst_g + idx32 * 2 + 1, q_hi.to(tl.bfloat16))


def mla_int4_gather_chunk(
    cache_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    block_table_req: torch.Tensor,
    c_out: torch.Tensor,
    visit_idx: int,
    k0: int,
    klen: int,
) -> None:
    cache_u8 = cache_raw.view(torch.uint8)
    scale_u8 = scale_raw.view(torch.uint8)
    _mla_int4_gather_dequant_kernel[(klen, 8)](
        cache_u8,
        scale_u8,
        block_table_req,
        c_out,
        visit_idx,
        k0,
        klen,
        cache_u8.stride(0),
        cache_u8.stride(1),
        scale_u8.stride(0),
        scale_u8.stride(1),
        c_out.stride(0),
        PAGE=cache_u8.shape[1],
        num_warps=2,
    )


def mla_int4_prefill_chunked_attention(
    q: torch.Tensor,
    cache_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_ukv: torch.Tensor,
    rel_logits: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    query_lens_cpu,
    seq_lens_cpu,
    softmax_scale: float,
) -> None:
    """Chunked prefill over split-scale INT4-G64 latent cache on SM120."""
    _, H, D = q.shape
    num_kv_heads = w_ukv.shape[0] // (2 * D)
    G = H // num_kv_heads
    extent = rel_logits.shape[2] - 256
    chunk_size = 32768

    max_seq = int(max(seq_lens_cpu)) if len(seq_lens_cpu) > 0 else 0
    buf_len = min(chunk_size, max(max_seq, 1))
    c_buf = torch.empty((buf_len, 512), dtype=torch.bfloat16, device=q.device)

    q_offset = 0
    for r in range(len(query_lens_cpu)):
        q_len = int(query_lens_cpu[r])
        seqlen_k_ub = int(seq_lens_cpu[r])
        if q_len <= 0:
            continue
        past_ub = seqlen_k_ub - q_len
        q_req = q[q_offset : q_offset + q_len]
        rel_req = rel_logits[q_offset : q_offset + q_len + 128]
        out_req = out[q_offset : q_offset + q_len]
        lse_req = lse[:, q_offset : q_offset + q_len]
        bt_req = block_table[r]
        seq_ptr = cache_seqlens[r : r + 1]

        block_m, num_warps = (128, 8) if q_len >= 128 else (64, 4)
        block_n = 64
        tokens_per_tile = block_m // G
        grid = (triton.cdiv(q_len, tokens_per_tile), num_kv_heads)

        for k0 in range(0, seqlen_k_ub, chunk_size):
            klen = min(chunk_size, seqlen_k_ub - k0)
            c_slice = c_buf[:klen]
            mla_int4_gather_chunk(cache_raw, scale_raw, bt_req, c_slice, visit_idx, k0, klen)
            kv_chunk = F.linear(c_slice, w_ukv).view(klen, 2, num_kv_heads, D)
            k_chunk = kv_chunk[:, 0]
            v_chunk = kv_chunk[:, 1]
            has_rel = (k0 + klen) > (past_ub - extent - 32)
            stages = 2 if (block_m == 128 and has_rel) else 3
            _mla_prefill_chunk_kernel[grid](
                q_req,
                k_chunk,
                v_chunk,
                rel_req,
                seq_ptr,
                out_req,
                lse_req,
                softmax_scale,
                q_len,
                k0,
                klen,
                q_req.stride(0),
                q_req.stride(1),
                k_chunk.stride(0),
                k_chunk.stride(1),
                v_chunk.stride(0),
                v_chunk.stride(1),
                rel_req.stride(0),
                out_req.stride(0),
                out_req.stride(1),
                lse_req.stride(0),
                lse_req.stride(1),
                G=G,
                D=D,
                E=extent,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HAS_REL=has_rel,
                UPDATE=(k0 > 0),
                num_warps=num_warps,
                num_stages=stages,
            )
        q_offset += q_len

    if q_offset < out.shape[0]:
        out[q_offset:].zero_()
        lse[:, q_offset:].zero_()


# ---------------------------------------------------------------------------
# 3. Exact Absorbed Split-KV Decode Kernel over Split-Scale INT4-G64 (R512)
# ---------------------------------------------------------------------------


@triton.jit
def _load_int4_g64_tile_128(
    Cache_u8,
    Scale_u8,
    c_offsets,      # [BLOCK_N] int64 byte offset in Cache_u8
    s_offsets,      # [BLOCK_N] int64 byte offset in Scale_u8 (already + visit_idx*32)
    quad_idx,       # 0..3 -> dims [quad*128 : quad*128 + 128] (2 groups of 64!)
    mask,           # [BLOCK_N] bool
    dtype: tl.constexpr,
):
    """Unpack 128 BF16 elements (2 groups of 64) for BLOCK_N tokens using native SM120 FP8 scales."""
    byte_off = tl.arange(0, 64)       # 64 bytes -> 128 nibbles
    base_b = quad_idx * 64
    base_g = quad_idx * 2

    packed = tl.load(
        Cache_u8 + c_offsets[:, None] + base_b + byte_off[None, :],
        mask=mask[:, None],
        other=0x88,
    ).to(tl.int32)

    sc0 = tl.load(Scale_u8 + s_offsets + base_g, mask=mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc1 = tl.load(Scale_u8 + s_offsets + base_g + 1, mask=mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.where(byte_off[None, :] < 32, sc0[:, None], sc1[:, None])

    lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc
    return tl.interleave(lo.to(dtype), hi.to(dtype))  # [BLOCK_N, 128]


@triton.jit
def _mla_int4_absorbed_decode_kernel(
    Q_lat,          # [T, H, 512] bf16
    Cache_u8,       # [NumBlocks, PAGE, 256] uint8
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8
    Rel,            # [T+128, H, E+256] bf16 (sheared!)
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,            # [T, H, 512] bf16 (SINGLE_SPLIT) OR [S, T, H, 512] fp32
    Lse,            # [T, H] fp32 (SINGLE_SPLIT) OR [S, T_pad, H] fp32
    softmax_scale,
    visit_idx,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_c_blk,
    stride_c_slot,
    stride_s_blk,
    stride_s_slot,
    stride_rel_t,
    stride_bt,
    stride_out_s,
    stride_out_t,
    stride_out_h,
    stride_lse_s,
    stride_lse_t,
    H: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
):
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    TILES_PER_PAGE: tl.constexpr = PAGE // BLOCK_N

    m_tile = tl.program_id(0)
    split = tl.program_id(1)
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    total_rows = q_len * H
    first_row = m_tile * BLOCK_M
    if first_row >= total_rows:
        return

    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = first_row + tl.arange(0, BLOCK_M)
    row_valid = rows < total_rows
    tok = tl.minimum(rows // H, q_len - 1)
    head = rows % H
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_row // H
    pos_hi = past + tl.minimum((first_row + BLOCK_M - 1) // H, q_len - 1)

    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - split + num_splits - 1, 0) // num_splits

    d128 = tl.arange(0, 128)
    offs_n = tl.arange(0, BLOCK_N)
    visit_off = visit_idx * 32

    q_base = Q_lat + token[:, None] * stride_q_t + head[:, None] * stride_q_h

    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    a0 = tl.zeros([BLOCK_M, 128], tl.float32)
    a1 = tl.zeros([BLOCK_M, 128], tl.float32)
    a2 = tl.zeros([BLOCK_M, 128], tl.float32)
    a3 = tl.zeros([BLOCK_M, 128], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt

    n_fast_hi = tl.maximum(pos_lo + 1 - E, 0) // BLOCK_N
    num_fast = tl.minimum(
        num_iters,
        tl.maximum(n_fast_hi - split + num_splits - 1, 0) // num_splits,
    )

    for i in range(num_fast):
        n = split + i * num_splits
        if TILES_PER_PAGE >= 1:
            page = tl.load(block_table + n // TILES_PER_PAGE).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            keys = n * BLOCK_N + offs_n
            page = tl.load(block_table + keys // PAGE).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        c_ptrs = page * stride_c_blk + slot * stride_c_slot
        s_ptrs = page * stride_s_blk + slot * stride_s_slot + visit_off
        all_true = offs_n >= 0

        s = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in range(4):
            qk = tl.load(q_base + (k * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, k, all_true, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        s = s * qk_scale

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(Q_lat.dtype.element_ty)

        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 0, all_true, p_cast.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 1, all_true, p_cast.dtype)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 2, all_true, p_cast.dtype)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 3, all_true, p_cast.dtype)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c)
        m_i = m_new

    for i in range(num_fast, num_iters):
        n = split + i * num_splits
        n_start = n * BLOCK_N
        keys = n_start + offs_n
        key_valid = keys < seqlen_k
        if TILES_PER_PAGE >= 1:
            page = tl.load(
                block_table + n // TILES_PER_PAGE, mask=n_start < seqlen_k, other=0
            ).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        c_ptrs = page * stride_c_blk + slot * stride_c_slot
        s_ptrs = page * stride_s_blk + slot * stride_s_slot + visit_off

        s = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in range(4):
            qk = tl.load(q_base + (k * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, k, key_valid, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        s = s * qk_scale

        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(Q_lat.dtype.element_ty)

        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 0, key_valid, p_cast.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 1, key_valid, p_cast.dtype)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 2, key_valid, p_cast.dtype)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 3, key_valid, p_cast.dtype)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)
    o0 = a0 * inv_l[:, None]
    o1 = a1 * inv_l[:, None]
    o2 = a2 * inv_l[:, None]
    o3 = a3 * inv_l[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))

    if SINGLE_SPLIT:
        out_base = Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(out_base + (0 + d128)[None, :], o0.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (384 + d128)[None, :], o3.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(Lse + token * stride_lse_t + head, lse2 * 0.6931471805599453, mask=row_valid)
    else:
        out_base = (
            Out
            + split.to(tl.int64) * stride_out_s
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
        )
        tl.store(out_base + (0 + d128)[None, :], o0, mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1, mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2, mask=row_valid[:, None])
        tl.store(out_base + (384 + d128)[None, :], o3, mask=row_valid[:, None])
        tl.store(
            Lse + split.to(tl.int64) * stride_lse_s + token * stride_lse_t + head,
            lse2,
            mask=row_valid,
        )


def mla_int4_absorbed_decode_attention(
    q: torch.Tensor,
    cache_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_uk: torch.Tensor,          # [Hkv, D, 512]
    w_uv: torch.Tensor,          # [Hkv, 512, D]
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    output: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
) -> None:
    """Exact vLLM-contract SM120 split-scale INT4-G64 absorbed decode + gate_sink."""
    from .attention import gate_sink

    T, H, D = q.shape
    num_kv_heads = w_uk.shape[0]
    G = H // num_kv_heads
    d_c = w_uk.shape[2]
    assert d_c == 512 and D == 128 and num_kv_heads == 8 and G == 3
    cache_u8 = cache_raw.view(torch.uint8)
    scale_u8 = scale_raw.view(torch.uint8)
    page = cache_u8.shape[1]
    extent = rel_logits.shape[2] - 256
    num_reqs = cache_seqlens.shape[0]

    q_act = q[:num_actual_tokens]
    q_g = (
        q_act.view(num_actual_tokens, num_kv_heads, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, D)
    )
    q_lat = (
        torch.bmm(q_g, w_uk)
        .view(num_kv_heads, num_actual_tokens, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, d_c)
        .contiguous()
    )

    block_m, block_n, num_warps, num_stages = 32, 64, 4, 1
    num_splits = plan_mla_decode_splits(num_reqs, max_query_len, block_m=block_m, num_heads=H)
    m_tiles = triton.cdiv(max_query_len * H, block_m)
    grid = (m_tiles, num_splits, num_reqs)

    o_lat = torch.empty((num_actual_tokens, H, d_c), dtype=q.dtype, device=q.device)
    lse = torch.empty((num_actual_tokens, H), dtype=torch.float32, device=q.device)

    if num_splits == 1:
        _mla_int4_absorbed_decode_kernel[grid](
            q_lat,
            cache_u8,
            scale_u8,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_lat,
            lse,
            softmax_scale,
            visit_idx,
            num_actual_tokens,
            1,
            q_lat.stride(0),
            q_lat.stride(1),
            cache_u8.stride(0),
            cache_u8.stride(1),
            scale_u8.stride(0),
            scale_u8.stride(1),
            rel_logits.stride(0),
            block_table.stride(0),
            0,
            o_lat.stride(0),
            o_lat.stride(1),
            0,
            lse.stride(0),
            H=H,
            E=extent,
            PAGE=page,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=True,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        lse_t_pad = (num_actual_tokens + 1) & ~1
        o_part = torch.empty(
            (num_splits, num_actual_tokens, H, d_c), dtype=torch.float32, device=q.device
        )
        lse_part = torch.empty(
            (num_splits, lse_t_pad, H), dtype=torch.float32, device=q.device
        )
        _mla_int4_absorbed_decode_kernel[grid](
            q_lat,
            cache_u8,
            scale_u8,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_part,
            lse_part,
            softmax_scale,
            visit_idx,
            num_actual_tokens,
            num_splits,
            q_lat.stride(0),
            q_lat.stride(1),
            cache_u8.stride(0),
            cache_u8.stride(1),
            scale_u8.stride(0),
            scale_u8.stride(1),
            rel_logits.stride(0),
            block_table.stride(0),
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            H=H,
            E=extent,
            PAGE=page,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        block_s = triton.next_power_of_2(num_splits)
        block_d = 32 if num_splits > 128 else (64 if num_splits > 64 else 128)
        _mla_decode_combine_kernel[(num_actual_tokens, H, d_c // block_d)](
            o_part,
            lse_part,
            o_lat,
            lse,
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            o_lat.stride(0),
            o_lat.stride(1),
            lse.stride(0),
            NUM_SPLITS=num_splits,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            num_warps=4,
        )

    o_g = (
        o_lat.view(num_actual_tokens, num_kv_heads, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, d_c)
    )
    o_act = (
        torch.bmm(o_g, w_uv)
        .view(num_kv_heads, num_actual_tokens, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, D)
        .float()
    )
    gate_sink(
        o_act,
        gate[:num_actual_tokens],
        lse,
        sinks[:num_actual_tokens],
        output[:num_actual_tokens],
    )
    if num_actual_tokens < T:
        output[num_actual_tokens:].zero_()


# ---------------------------------------------------------------------------
# 4. Dual-Half FP8 Kernels, group-64 FP8 scales (SM120 native FP8, optional)
# ---------------------------------------------------------------------------


@triton.jit
def _mla_fp8_g64_write_kernel(
    C_in,
    CacheLo_u8,
    CacheHi_u8,
    Scale_u8,
    SlotMap,
    visit_idx,
    stride_in_t,
    stride_c_blk,
    stride_c_slot,
    stride_h_blk,
    stride_h_slot,
    stride_s_blk,
    stride_s_slot,
    PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    slot = tl.load(SlotMap + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // PAGE
    off = slot % PAGE
    dst_s = Scale_u8 + blk * stride_s_blk + off * stride_s_slot + visit_idx * 32

    src_g = C_in + t * stride_in_t + g * 64
    idx64 = tl.arange(0, 64)
    x = tl.load(src_g + idx64).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-6)
    sc_raw = tl.minimum(tl.maximum(tl.div_rn(amax, 448.0), 0.001953125), 448.0)
    sc_fp8 = sc_raw.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    sc_f32 = tl.maximum(sc_fp8.to(tl.float32), 1e-6)
    q_u8 = tl.minimum(tl.maximum(tl.div_rn(x, sc_f32), -448.0), 448.0).to(
        tl.float8e4nv, fp_downcast_rounding="rtne"
    ).to(tl.uint8, bitcast=True)

    if g < 4:
        dst_lo = CacheLo_u8 + blk * stride_c_blk + off * stride_c_slot
        tl.store(dst_lo + g * 64 + idx64, q_u8)
    else:
        dst_hi = CacheHi_u8 + blk * stride_h_blk + off * stride_h_slot
        tl.store(dst_hi + (g - 4) * 64 + idx64, q_u8)
    tl.store(dst_s + g, sc_fp8.to(tl.uint8, bitcast=True))


def mla_fp8_g64_write_cache(
    c_in: torch.Tensor,
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    visit_idx: int,
) -> None:
    T = c_in.shape[0]
    if T == 0:
        return
    assert c_in.shape[1] == 512 and 0 <= visit_idx < 8
    lo_u8 = cache_lo_raw.view(torch.uint8)
    hi_u8 = cache_hi_raw.view(torch.uint8)
    sc_u8 = scale_raw.view(torch.uint8)
    _mla_fp8_g64_write_kernel[(T, 8)](
        c_in,
        lo_u8,
        hi_u8,
        sc_u8,
        slot_mapping,
        visit_idx,
        c_in.stride(0),
        lo_u8.stride(0),
        lo_u8.stride(1),
        hi_u8.stride(0),
        hi_u8.stride(1),
        sc_u8.stride(0),
        sc_u8.stride(1),
        PAGE=lo_u8.shape[1],
        num_warps=2,
    )


@triton.jit
def _mla_fp8_g64_gather_dequant_kernel(
    CacheLo_u8,
    CacheHi_u8,
    Scale_u8,
    BlockTableReq,
    C_out,
    visit_idx,
    k0,
    klen,
    stride_c_blk,
    stride_c_slot,
    stride_h_blk,
    stride_h_slot,
    stride_s_blk,
    stride_s_slot,
    stride_out_t,
    PAGE: tl.constexpr,
):
    local_t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    if local_t >= klen:
        return
    gpos = k0 + local_t
    page = tl.load(BlockTableReq + gpos // PAGE).to(tl.int64)
    slot = gpos % PAGE
    src_s = Scale_u8 + page * stride_s_blk + slot * stride_s_slot + visit_idx * 32
    sc = tl.load(src_s + g).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    idx64 = tl.arange(0, 64)
    if g < 4:
        src_lo = CacheLo_u8 + page * stride_c_blk + slot * stride_c_slot
        q = tl.load(src_lo + g * 64 + idx64).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    else:
        src_hi = CacheHi_u8 + page * stride_h_blk + slot * stride_h_slot
        q = tl.load(src_hi + (g - 4) * 64 + idx64).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    dst_g = C_out + local_t * stride_out_t + g * 64
    tl.store(dst_g + idx64, (q * sc).to(tl.bfloat16))


def mla_fp8_g64_gather_chunk(
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    block_table_req: torch.Tensor,
    c_out: torch.Tensor,
    visit_idx: int,
    k0: int,
    klen: int,
) -> None:
    lo_u8 = cache_lo_raw.view(torch.uint8)
    hi_u8 = cache_hi_raw.view(torch.uint8)
    sc_u8 = scale_raw.view(torch.uint8)
    _mla_fp8_g64_gather_dequant_kernel[(klen, 8)](
        lo_u8,
        hi_u8,
        sc_u8,
        block_table_req,
        c_out,
        visit_idx,
        k0,
        klen,
        lo_u8.stride(0),
        lo_u8.stride(1),
        hi_u8.stride(0),
        hi_u8.stride(1),
        sc_u8.stride(0),
        sc_u8.stride(1),
        c_out.stride(0),
        PAGE=lo_u8.shape[1],
        num_warps=2,
    )


def mla_fp8_g64_prefill_chunked_attention(
    q: torch.Tensor,
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_ukv: torch.Tensor,
    rel_logits: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    query_lens_cpu,
    seq_lens_cpu,
    softmax_scale: float,
) -> None:
    _, H, D = q.shape
    num_kv_heads = w_ukv.shape[0] // (2 * D)
    G = H // num_kv_heads
    extent = rel_logits.shape[2] - 256
    chunk_size = 32768

    max_seq = int(max(seq_lens_cpu)) if len(seq_lens_cpu) > 0 else 0
    buf_len = min(chunk_size, max(max_seq, 1))
    c_buf = torch.empty((buf_len, 512), dtype=torch.bfloat16, device=q.device)

    q_offset = 0
    for r in range(len(query_lens_cpu)):
        q_len = int(query_lens_cpu[r])
        seqlen_k_ub = int(seq_lens_cpu[r])
        if q_len <= 0:
            continue
        past_ub = seqlen_k_ub - q_len
        q_req = q[q_offset : q_offset + q_len]
        rel_req = rel_logits[q_offset : q_offset + q_len + 128]
        out_req = out[q_offset : q_offset + q_len]
        lse_req = lse[:, q_offset : q_offset + q_len]
        bt_req = block_table[r]
        seq_ptr = cache_seqlens[r : r + 1]

        block_m, num_warps = (128, 8) if q_len >= 128 else (64, 4)
        block_n = 64
        tokens_per_tile = block_m // G
        grid = (triton.cdiv(q_len, tokens_per_tile), num_kv_heads)

        for k0 in range(0, seqlen_k_ub, chunk_size):
            klen = min(chunk_size, seqlen_k_ub - k0)
            c_slice = c_buf[:klen]
            mla_fp8_g64_gather_chunk(
                cache_lo_raw, cache_hi_raw, scale_raw, bt_req, c_slice, visit_idx, k0, klen
            )
            kv_chunk = F.linear(c_slice, w_ukv).view(klen, 2, num_kv_heads, D)
            k_chunk = kv_chunk[:, 0]
            v_chunk = kv_chunk[:, 1]
            has_rel = (k0 + klen) > (past_ub - extent - 32)
            stages = 2 if (block_m == 128 and has_rel) else 3
            _mla_prefill_chunk_kernel[grid](
                q_req,
                k_chunk,
                v_chunk,
                rel_req,
                seq_ptr,
                out_req,
                lse_req,
                softmax_scale,
                q_len,
                k0,
                klen,
                q_req.stride(0),
                q_req.stride(1),
                k_chunk.stride(0),
                k_chunk.stride(1),
                v_chunk.stride(0),
                v_chunk.stride(1),
                rel_req.stride(0),
                out_req.stride(0),
                out_req.stride(1),
                lse_req.stride(0),
                lse_req.stride(1),
                G=G,
                D=D,
                E=extent,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HAS_REL=has_rel,
                UPDATE=(k0 > 0),
                num_warps=num_warps,
                num_stages=stages,
            )
        q_offset += q_len

    if q_offset < out.shape[0]:
        out[q_offset:].zero_()
        lse[:, q_offset:].zero_()


@triton.jit
def _load_fp8_g64_tile_128(
    CacheHalf_u8,
    Scale_u8,
    c_offsets,
    s_offsets,
    half_quad_idx,
    base_g,
    mask,
    dtype: tl.constexpr,
):
    d128 = tl.arange(0, 128)
    q = (
        tl.load(
            CacheHalf_u8 + c_offsets[:, None] + half_quad_idx * 128 + d128[None, :],
            mask=mask[:, None],
            other=0,
        )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    sc0 = tl.load(Scale_u8 + s_offsets + base_g, mask=mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc1 = tl.load(Scale_u8 + s_offsets + base_g + 1, mask=mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.where(d128[None, :] < 64, sc0[:, None], sc1[:, None])
    return (q * sc).to(dtype)


@triton.jit
def _mla_fp8_g64_absorbed_decode_kernel(
    Q_lat,
    CacheLo_u8,
    CacheHi_u8,
    Scale_u8,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    softmax_scale,
    visit_idx,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_c_blk,
    stride_c_slot,
    stride_h_blk,
    stride_h_slot,
    stride_s_blk,
    stride_s_slot,
    stride_rel_t,
    stride_bt,
    stride_out_s,
    stride_out_t,
    stride_out_h,
    stride_lse_s,
    stride_lse_t,
    H: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
):
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    TILES_PER_PAGE: tl.constexpr = PAGE // BLOCK_N

    m_tile = tl.program_id(0)
    split = tl.program_id(1)
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    total_rows = q_len * H
    first_row = m_tile * BLOCK_M
    if first_row >= total_rows:
        return

    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = first_row + tl.arange(0, BLOCK_M)
    row_valid = rows < total_rows
    tok = tl.minimum(rows // H, q_len - 1)
    head = rows % H
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_row // H
    pos_hi = past + tl.minimum((first_row + BLOCK_M - 1) // H, q_len - 1)

    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - split + num_splits - 1, 0) // num_splits

    d128 = tl.arange(0, 128)
    offs_n = tl.arange(0, BLOCK_N)
    visit_off = visit_idx * 32

    q_base = Q_lat + token[:, None] * stride_q_t + head[:, None] * stride_q_h

    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    a0 = tl.zeros([BLOCK_M, 128], tl.float32)
    a1 = tl.zeros([BLOCK_M, 128], tl.float32)
    a2 = tl.zeros([BLOCK_M, 128], tl.float32)
    a3 = tl.zeros([BLOCK_M, 128], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt

    n_fast_hi = tl.maximum(pos_lo + 1 - E, 0) // BLOCK_N
    num_fast = tl.minimum(
        num_iters,
        tl.maximum(n_fast_hi - split + num_splits - 1, 0) // num_splits,
    )

    for i in range(num_fast):
        n = split + i * num_splits
        if TILES_PER_PAGE >= 1:
            page = tl.load(block_table + n // TILES_PER_PAGE).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            keys = n * BLOCK_N + offs_n
            page = tl.load(block_table + keys // PAGE).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        lo_ptrs = page * stride_c_blk + slot * stride_c_slot
        hi_ptrs = page * stride_h_blk + slot * stride_h_slot
        s_ptrs = page * stride_s_blk + slot * stride_s_slot + visit_off
        all_true = offs_n >= 0

        s = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in range(2):
            qk = tl.load(q_base + (k * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_fp8_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_ptrs, k, k * 2, all_true, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        for k in range(2):
            qk = tl.load(q_base + ((k + 2) * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_fp8_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_ptrs, k, 4 + k * 2, all_true, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        s = s * qk_scale

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(Q_lat.dtype.element_ty)

        c = _load_fp8_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_ptrs, 0, 0, all_true, p_cast.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_fp8_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_ptrs, 1, 2, all_true, p_cast.dtype)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_fp8_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_ptrs, 0, 4, all_true, p_cast.dtype)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_fp8_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_ptrs, 1, 6, all_true, p_cast.dtype)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c)
        m_i = m_new

    for i in range(num_fast, num_iters):
        n = split + i * num_splits
        n_start = n * BLOCK_N
        keys = n_start + offs_n
        key_valid = keys < seqlen_k
        if TILES_PER_PAGE >= 1:
            page = tl.load(
                block_table + n // TILES_PER_PAGE, mask=n_start < seqlen_k, other=0
            ).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        lo_ptrs = page * stride_c_blk + slot * stride_c_slot
        hi_ptrs = page * stride_h_blk + slot * stride_h_slot
        s_ptrs = page * stride_s_blk + slot * stride_s_slot + visit_off

        s = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in range(2):
            qk = tl.load(q_base + (k * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_fp8_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_ptrs, k, k * 2, key_valid, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        for k in range(2):
            qk = tl.load(q_base + ((k + 2) * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_fp8_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_ptrs, k, 4 + k * 2, key_valid, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        s = s * qk_scale

        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(Q_lat.dtype.element_ty)

        c = _load_fp8_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_ptrs, 0, 0, key_valid, p_cast.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_fp8_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_ptrs, 1, 2, key_valid, p_cast.dtype)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_fp8_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_ptrs, 0, 4, key_valid, p_cast.dtype)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_fp8_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_ptrs, 1, 6, key_valid, p_cast.dtype)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)
    o0 = a0 * inv_l[:, None]
    o1 = a1 * inv_l[:, None]
    o2 = a2 * inv_l[:, None]
    o3 = a3 * inv_l[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))

    if SINGLE_SPLIT:
        out_base = Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(out_base + (0 + d128)[None, :], o0.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (384 + d128)[None, :], o3.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(Lse + token * stride_lse_t + head, lse2 * 0.6931471805599453, mask=row_valid)
    else:
        out_base = (
            Out
            + split.to(tl.int64) * stride_out_s
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
        )
        tl.store(out_base + (0 + d128)[None, :], o0, mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1, mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2, mask=row_valid[:, None])
        tl.store(out_base + (384 + d128)[None, :], o3, mask=row_valid[:, None])
        tl.store(
            Lse + split.to(tl.int64) * stride_lse_s + token * stride_lse_t + head,
            lse2,
            mask=row_valid,
        )


def mla_fp8_g64_absorbed_decode_attention(
    q: torch.Tensor,
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    output: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
) -> None:
    from .attention import gate_sink

    T, H, D = q.shape
    num_kv_heads = w_uk.shape[0]
    G = H // num_kv_heads
    d_c = w_uk.shape[2]
    assert d_c == 512 and D == 128 and num_kv_heads == 8 and G == 3
    lo_u8 = cache_lo_raw.view(torch.uint8)
    hi_u8 = cache_hi_raw.view(torch.uint8)
    sc_u8 = scale_raw.view(torch.uint8)
    page = lo_u8.shape[1]
    extent = rel_logits.shape[2] - 256
    num_reqs = cache_seqlens.shape[0]

    q_act = q[:num_actual_tokens]
    q_g = (
        q_act.view(num_actual_tokens, num_kv_heads, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, D)
    )
    q_lat = (
        torch.bmm(q_g, w_uk)
        .view(num_kv_heads, num_actual_tokens, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, d_c)
        .contiguous()
    )

    block_m, block_n, num_warps, num_stages = 32, 64, 4, 1
    num_splits = plan_mla_decode_splits(num_reqs, max_query_len, block_m=block_m, num_heads=H)
    m_tiles = triton.cdiv(max_query_len * H, block_m)
    grid = (m_tiles, num_splits, num_reqs)

    o_lat = torch.empty((num_actual_tokens, H, d_c), dtype=q.dtype, device=q.device)
    lse = torch.empty((num_actual_tokens, H), dtype=torch.float32, device=q.device)

    if num_splits == 1:
        _mla_fp8_g64_absorbed_decode_kernel[grid](
            q_lat,
            lo_u8,
            hi_u8,
            sc_u8,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_lat,
            lse,
            softmax_scale,
            visit_idx,
            num_actual_tokens,
            1,
            q_lat.stride(0),
            q_lat.stride(1),
            lo_u8.stride(0),
            lo_u8.stride(1),
            hi_u8.stride(0),
            hi_u8.stride(1),
            sc_u8.stride(0),
            sc_u8.stride(1),
            rel_logits.stride(0),
            block_table.stride(0),
            0,
            o_lat.stride(0),
            o_lat.stride(1),
            0,
            lse.stride(0),
            H=H,
            E=extent,
            PAGE=page,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=True,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        lse_t_pad = (num_actual_tokens + 1) & ~1
        o_part = torch.empty(
            (num_splits, num_actual_tokens, H, d_c), dtype=torch.float32, device=q.device
        )
        lse_part = torch.empty(
            (num_splits, lse_t_pad, H), dtype=torch.float32, device=q.device
        )
        _mla_fp8_g64_absorbed_decode_kernel[grid](
            q_lat,
            lo_u8,
            hi_u8,
            sc_u8,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_part,
            lse_part,
            softmax_scale,
            visit_idx,
            num_actual_tokens,
            num_splits,
            q_lat.stride(0),
            q_lat.stride(1),
            lo_u8.stride(0),
            lo_u8.stride(1),
            hi_u8.stride(0),
            hi_u8.stride(1),
            sc_u8.stride(0),
            sc_u8.stride(1),
            rel_logits.stride(0),
            block_table.stride(0),
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            H=H,
            E=extent,
            PAGE=page,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        block_s = triton.next_power_of_2(num_splits)
        block_d = 32 if num_splits > 128 else (64 if num_splits > 64 else 128)
        _mla_decode_combine_kernel[(num_actual_tokens, H, d_c // block_d)](
            o_part,
            lse_part,
            o_lat,
            lse,
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            o_lat.stride(0),
            o_lat.stride(1),
            lse.stride(0),
            NUM_SPLITS=num_splits,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            num_warps=4,
        )

    o_g = (
        o_lat.view(num_actual_tokens, num_kv_heads, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, d_c)
    )
    o_act = (
        torch.bmm(o_g, w_uv)
        .view(num_kv_heads, num_actual_tokens, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, D)
        .float()
    )
    gate_sink(
        o_act,
        gate[:num_actual_tokens],
        lse,
        sinks[:num_actual_tokens],
        output[:num_actual_tokens],
    )
    if num_actual_tokens < T:
        output[num_actual_tokens:].zero_()


# ---------------------------------------------------------------------------
# 5. Dual-Half Rank-1024 Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _mla_r1024_int4_write_kernel(
    C_in,           # [T, 1024] bf16
    CacheLo_u8,     # [NumBlocks, PAGE, 256] uint8 (dims 0..511, groups 0..7)
    CacheHi_u8,     # [NumBlocks, PAGE, 256] uint8 (dims 512..1023, groups 8..15)
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8 (visit v owns [v*32 .. v*32+15])
    SlotMap,        # [T] int64
    visit_idx,      # int32 in 0..7
    stride_in_t,
    stride_c_blk,
    stride_c_slot,
    stride_h_blk,
    stride_h_slot,
    stride_s_blk,
    stride_s_slot,
    PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)  # group 0..15 (64 dims -> 32 packed bytes + 1 fp8 scale)
    slot = tl.load(SlotMap + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // PAGE
    off = slot % PAGE
    dst_s = Scale_u8 + blk * stride_s_blk + off * stride_s_slot + visit_idx * 32

    src_g = C_in + t * stride_in_t + g * 64
    idx32 = tl.arange(0, 32)
    x_lo = tl.load(src_g + idx32 * 2).to(tl.float32)
    x_hi = tl.load(src_g + idx32 * 2 + 1).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    amax = tl.maximum(amax, 1e-6)
    sc_raw = tl.minimum(tl.maximum(tl.div_rn(amax, 7.0), 0.001953125), 448.0)
    sc_fp8 = sc_raw.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    sc_f32 = tl.maximum(sc_fp8.to(tl.float32), 1e-6)

    q_lo = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_lo, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    q_hi = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_hi, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    packed = ((q_lo & 0xF) | ((q_hi & 0xF) << 4)).to(tl.uint8)

    if g < 8:
        dst_c = CacheLo_u8 + blk * stride_c_blk + off * stride_c_slot
        tl.store(dst_c + g * 32 + idx32, packed)
    else:
        dst_h = CacheHi_u8 + blk * stride_h_blk + off * stride_h_slot
        tl.store(dst_h + (g - 8) * 32 + idx32, packed)
    tl.store(dst_s + g, sc_fp8.to(tl.uint8, bitcast=True))


def mla_r1024_int4_write_cache(
    c_in: torch.Tensor,
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    visit_idx: int,
) -> None:
    T = c_in.shape[0]
    if T == 0:
        return
    assert c_in.shape[1] == 1024 and 0 <= visit_idx < 8
    lo_u8 = cache_lo_raw.view(torch.uint8)
    hi_u8 = cache_hi_raw.view(torch.uint8)
    sc_u8 = scale_raw.view(torch.uint8)
    _mla_r1024_int4_write_kernel[(T, 16)](
        c_in,
        lo_u8,
        hi_u8,
        sc_u8,
        slot_mapping,
        visit_idx,
        c_in.stride(0),
        lo_u8.stride(0),
        lo_u8.stride(1),
        hi_u8.stride(0),
        hi_u8.stride(1),
        sc_u8.stride(0),
        sc_u8.stride(1),
        PAGE=lo_u8.shape[1],
        num_warps=2,
    )


@triton.jit
def _mla_r1024_int4_gather_dequant_kernel(
    CacheLo_u8,
    CacheHi_u8,
    Scale_u8,
    BlockTableReq,
    C_out,          # [klen, 1024] bf16
    visit_idx,
    k0,
    klen,
    stride_c_blk,
    stride_c_slot,
    stride_h_blk,
    stride_h_slot,
    stride_s_blk,
    stride_s_slot,
    stride_out_t,
    PAGE: tl.constexpr,
):
    local_t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)  # 0..15
    if local_t >= klen:
        return
    gpos = k0 + local_t
    page = tl.load(BlockTableReq + gpos // PAGE).to(tl.int64)
    slot = gpos % PAGE
    src_s = Scale_u8 + page * stride_s_blk + slot * stride_s_slot + visit_idx * 32
    sc = tl.load(src_s + g).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    idx32 = tl.arange(0, 32)
    if g < 8:
        src_c = CacheLo_u8 + page * stride_c_blk + slot * stride_c_slot
        packed = tl.load(src_c + g * 32 + idx32).to(tl.int32)
    else:
        src_h = CacheHi_u8 + page * stride_h_blk + slot * stride_h_slot
        packed = tl.load(src_h + (g - 8) * 32 + idx32).to(tl.int32)

    q_lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    q_hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc
    dst_g = C_out + local_t * stride_out_t + g * 64
    tl.store(dst_g + idx32 * 2, q_lo.to(tl.bfloat16))
    tl.store(dst_g + idx32 * 2 + 1, q_hi.to(tl.bfloat16))


def mla_r1024_int4_gather_chunk(
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    block_table_req: torch.Tensor,
    c_out: torch.Tensor,
    visit_idx: int,
    k0: int,
    klen: int,
) -> None:
    lo_u8 = cache_lo_raw.view(torch.uint8)
    hi_u8 = cache_hi_raw.view(torch.uint8)
    sc_u8 = scale_raw.view(torch.uint8)
    _mla_r1024_int4_gather_dequant_kernel[(klen, 16)](
        lo_u8,
        hi_u8,
        sc_u8,
        block_table_req,
        c_out,
        visit_idx,
        k0,
        klen,
        lo_u8.stride(0),
        lo_u8.stride(1),
        hi_u8.stride(0),
        hi_u8.stride(1),
        sc_u8.stride(0),
        sc_u8.stride(1),
        c_out.stride(0),
        PAGE=lo_u8.shape[1],
        num_warps=2,
    )


def mla_r1024_int4_prefill_chunked_attention(
    q: torch.Tensor,
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_ukv: torch.Tensor,       # [2048, 1024] bf16
    rel_logits: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    query_lens_cpu,
    seq_lens_cpu,
    softmax_scale: float,
) -> None:
    """Chunked prefill over dual-half Rank-1024 INT4-G64 latent cache on SM120."""
    _, H, D = q.shape
    num_kv_heads = w_ukv.shape[0] // (2 * D)
    G = H // num_kv_heads
    extent = rel_logits.shape[2] - 256
    chunk_size = 32768

    max_seq = int(max(seq_lens_cpu)) if len(seq_lens_cpu) > 0 else 0
    buf_len = min(chunk_size, max(max_seq, 1))
    c_buf = torch.empty((buf_len, 1024), dtype=torch.bfloat16, device=q.device)

    q_offset = 0
    for r in range(len(query_lens_cpu)):
        q_len = int(query_lens_cpu[r])
        seqlen_k_ub = int(seq_lens_cpu[r])
        if q_len <= 0:
            continue
        past_ub = seqlen_k_ub - q_len
        q_req = q[q_offset : q_offset + q_len]
        rel_req = rel_logits[q_offset : q_offset + q_len + 128]
        out_req = out[q_offset : q_offset + q_len]
        lse_req = lse[:, q_offset : q_offset + q_len]
        bt_req = block_table[r]
        seq_ptr = cache_seqlens[r : r + 1]

        block_m, num_warps = (128, 8) if q_len >= 128 else (64, 4)
        block_n = 64
        tokens_per_tile = block_m // G
        grid = (triton.cdiv(q_len, tokens_per_tile), num_kv_heads)

        for k0 in range(0, seqlen_k_ub, chunk_size):
            klen = min(chunk_size, seqlen_k_ub - k0)
            c_slice = c_buf[:klen]
            mla_r1024_int4_gather_chunk(
                cache_lo_raw, cache_hi_raw, scale_raw, bt_req, c_slice, visit_idx, k0, klen
            )
            kv_chunk = F.linear(c_slice, w_ukv).view(klen, 2, num_kv_heads, D)
            k_chunk = kv_chunk[:, 0]
            v_chunk = kv_chunk[:, 1]
            has_rel = (k0 + klen) > (past_ub - extent - 32)
            stages = 2 if (block_m == 128 and has_rel) else 3
            _mla_prefill_chunk_kernel[grid](
                q_req,
                k_chunk,
                v_chunk,
                rel_req,
                seq_ptr,
                out_req,
                lse_req,
                softmax_scale,
                q_len,
                k0,
                klen,
                q_req.stride(0),
                q_req.stride(1),
                k_chunk.stride(0),
                k_chunk.stride(1),
                v_chunk.stride(0),
                v_chunk.stride(1),
                rel_req.stride(0),
                out_req.stride(0),
                out_req.stride(1),
                lse_req.stride(0),
                lse_req.stride(1),
                G=G,
                D=D,
                E=extent,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HAS_REL=has_rel,
                UPDATE=(k0 > 0),
                num_warps=num_warps,
                num_stages=stages,
            )
        q_offset += q_len

    if q_offset < out.shape[0]:
        out[q_offset:].zero_()
        lse[:, q_offset:].zero_()


@triton.jit
def _mla_r1024_int4_absorbed_decode_kernel(
    Q_lat,          # [T, H, 1024] bf16
    CacheLo_u8,     # [NumBlocks, PAGE, 256] uint8 (dims 0..511)
    CacheHi_u8,     # [NumBlocks, PAGE, 256] uint8 (dims 512..1023)
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8 (visit v owns [v*32 .. v*32+15])
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,            # [T, H, 1024] bf16 OR [S, T, H, 1024] fp32
    Lse,
    softmax_scale,
    visit_idx,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_c_blk,
    stride_c_slot,
    stride_h_blk,
    stride_h_slot,
    stride_s_blk,
    stride_s_slot,
    stride_rel_t,
    stride_bt,
    stride_out_s,
    stride_out_t,
    stride_out_h,
    stride_lse_s,
    stride_lse_t,
    H: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
):
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    TILES_PER_PAGE: tl.constexpr = PAGE // BLOCK_N

    m_tile = tl.program_id(0)
    split = tl.program_id(1)
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    total_rows = q_len * H
    first_row = m_tile * BLOCK_M
    if first_row >= total_rows:
        return

    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = first_row + tl.arange(0, BLOCK_M)
    row_valid = rows < total_rows
    tok = tl.minimum(rows // H, q_len - 1)
    head = rows % H
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_row // H
    pos_hi = past + tl.minimum((first_row + BLOCK_M - 1) // H, q_len - 1)

    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - split + num_splits - 1, 0) // num_splits

    d128 = tl.arange(0, 128)
    offs_n = tl.arange(0, BLOCK_N)
    visit_off = visit_idx * 32

    q_base = Q_lat + token[:, None] * stride_q_t + head[:, None] * stride_q_h

    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    a0 = tl.zeros([BLOCK_M, 128], tl.float32)
    a1 = tl.zeros([BLOCK_M, 128], tl.float32)
    a2 = tl.zeros([BLOCK_M, 128], tl.float32)
    a3 = tl.zeros([BLOCK_M, 128], tl.float32)
    a4 = tl.zeros([BLOCK_M, 128], tl.float32)
    a5 = tl.zeros([BLOCK_M, 128], tl.float32)
    a6 = tl.zeros([BLOCK_M, 128], tl.float32)
    a7 = tl.zeros([BLOCK_M, 128], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt

    n_fast_hi = tl.maximum(pos_lo + 1 - E, 0) // BLOCK_N
    num_fast = tl.minimum(
        num_iters,
        tl.maximum(n_fast_hi - split + num_splits - 1, 0) // num_splits,
    )

    for i in range(num_fast):
        n = split + i * num_splits
        if TILES_PER_PAGE >= 1:
            page = tl.load(block_table + n // TILES_PER_PAGE).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            keys = n * BLOCK_N + offs_n
            page = tl.load(block_table + keys // PAGE).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        lo_ptrs = page * stride_c_blk + slot * stride_c_slot
        hi_ptrs = page * stride_h_blk + slot * stride_h_slot
        s_lo_ptrs = page * stride_s_blk + slot * stride_s_slot + visit_off
        s_hi_ptrs = s_lo_ptrs + 8
        all_true = offs_n >= 0

        s = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in range(4):
            qk = tl.load(q_base + (k * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, k, all_true, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        for k in range(4):
            qk = tl.load(q_base + ((k + 4) * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, k, all_true, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        s = s * qk_scale

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(Q_lat.dtype.element_ty)

        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 0, all_true, p_cast.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 1, all_true, p_cast.dtype)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 2, all_true, p_cast.dtype)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 3, all_true, p_cast.dtype)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 0, all_true, p_cast.dtype)
        a4 = a4 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 1, all_true, p_cast.dtype)
        a5 = a5 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 2, all_true, p_cast.dtype)
        a6 = a6 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 3, all_true, p_cast.dtype)
        a7 = a7 * alpha[:, None] + tl.dot(p_cast, c)
        m_i = m_new

    for i in range(num_fast, num_iters):
        n = split + i * num_splits
        n_start = n * BLOCK_N
        keys = n_start + offs_n
        key_valid = keys < seqlen_k
        if TILES_PER_PAGE >= 1:
            page = tl.load(
                block_table + n // TILES_PER_PAGE, mask=n_start < seqlen_k, other=0
            ).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        lo_ptrs = page * stride_c_blk + slot * stride_c_slot
        hi_ptrs = page * stride_h_blk + slot * stride_h_slot
        s_lo_ptrs = page * stride_s_blk + slot * stride_s_slot + visit_off
        s_hi_ptrs = s_lo_ptrs + 8

        s = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k in range(4):
            qk = tl.load(q_base + (k * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, k, key_valid, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        for k in range(4):
            qk = tl.load(q_base + ((k + 4) * 128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
            c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, k, key_valid, qk.dtype)
            s += tl.dot(qk, tl.trans(c))
        s = s * qk_scale

        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(Q_lat.dtype.element_ty)

        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 0, key_valid, p_cast.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 1, key_valid, p_cast.dtype)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 2, key_valid, p_cast.dtype)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheLo_u8, Scale_u8, lo_ptrs, s_lo_ptrs, 3, key_valid, p_cast.dtype)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 0, key_valid, p_cast.dtype)
        a4 = a4 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 1, key_valid, p_cast.dtype)
        a5 = a5 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 2, key_valid, p_cast.dtype)
        a6 = a6 * alpha[:, None] + tl.dot(p_cast, c)
        c = _load_int4_g64_tile_128(CacheHi_u8, Scale_u8, hi_ptrs, s_hi_ptrs, 3, key_valid, p_cast.dtype)
        a7 = a7 * alpha[:, None] + tl.dot(p_cast, c)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)
    o0, o1 = a0 * inv_l[:, None], a1 * inv_l[:, None]
    o2, o3 = a2 * inv_l[:, None], a3 * inv_l[:, None]
    o4, o5 = a4 * inv_l[:, None], a5 * inv_l[:, None]
    o6, o7 = a6 * inv_l[:, None], a7 * inv_l[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))

    if SINGLE_SPLIT:
        out_base = Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(out_base + (0 + d128)[None, :], o0.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (384 + d128)[None, :], o3.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (512 + d128)[None, :], o4.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (640 + d128)[None, :], o5.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (768 + d128)[None, :], o6.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (896 + d128)[None, :], o7.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(Lse + token * stride_lse_t + head, lse2 * 0.6931471805599453, mask=row_valid)
    else:
        out_base = (
            Out
            + split.to(tl.int64) * stride_out_s
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
        )
        tl.store(out_base + (0 + d128)[None, :], o0, mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1, mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2, mask=row_valid[:, None])
        tl.store(out_base + (384 + d128)[None, :], o3, mask=row_valid[:, None])
        tl.store(out_base + (512 + d128)[None, :], o4, mask=row_valid[:, None])
        tl.store(out_base + (640 + d128)[None, :], o5, mask=row_valid[:, None])
        tl.store(out_base + (768 + d128)[None, :], o6, mask=row_valid[:, None])
        tl.store(out_base + (896 + d128)[None, :], o7, mask=row_valid[:, None])
        tl.store(
            Lse + split.to(tl.int64) * stride_lse_s + token * stride_lse_t + head,
            lse2,
            mask=row_valid,
        )


def mla_r1024_int4_absorbed_decode_attention(
    q: torch.Tensor,
    cache_lo_raw: torch.Tensor,
    cache_hi_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_uk: torch.Tensor,          # [Hkv, D, 1024]
    w_uv: torch.Tensor,          # [Hkv, 1024, D]
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    output: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
) -> None:
    """Exact vLLM-contract SM120 dual-half Rank-1024 INT4-G64 absorbed decode + gate_sink."""
    from .attention import gate_sink

    T, H, D = q.shape
    num_kv_heads = w_uk.shape[0]
    G = H // num_kv_heads
    d_c = w_uk.shape[2]
    assert d_c == 1024 and D == 128 and num_kv_heads == 8 and G == 3
    lo_u8 = cache_lo_raw.view(torch.uint8)
    hi_u8 = cache_hi_raw.view(torch.uint8)
    sc_u8 = scale_raw.view(torch.uint8)
    page = lo_u8.shape[1]
    extent = rel_logits.shape[2] - 256
    num_reqs = cache_seqlens.shape[0]

    q_act = q[:num_actual_tokens]
    q_g = (
        q_act.view(num_actual_tokens, num_kv_heads, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, D)
    )
    q_lat = (
        torch.bmm(q_g, w_uk)
        .view(num_kv_heads, num_actual_tokens, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, d_c)
        .contiguous()
    )

    block_m, block_n, num_warps, num_stages = 32, 64, 4, 1
    num_splits = plan_mla_decode_splits(num_reqs, max_query_len, block_m=block_m, num_heads=H)
    m_tiles = triton.cdiv(max_query_len * H, block_m)
    grid = (m_tiles, num_splits, num_reqs)

    o_lat = torch.empty((num_actual_tokens, H, d_c), dtype=q.dtype, device=q.device)
    lse = torch.empty((num_actual_tokens, H), dtype=torch.float32, device=q.device)

    if num_splits == 1:
        _mla_r1024_int4_absorbed_decode_kernel[grid](
            q_lat,
            lo_u8,
            hi_u8,
            sc_u8,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_lat,
            lse,
            softmax_scale,
            visit_idx,
            num_actual_tokens,
            1,
            q_lat.stride(0),
            q_lat.stride(1),
            lo_u8.stride(0),
            lo_u8.stride(1),
            hi_u8.stride(0),
            hi_u8.stride(1),
            sc_u8.stride(0),
            sc_u8.stride(1),
            rel_logits.stride(0),
            block_table.stride(0),
            0,
            o_lat.stride(0),
            o_lat.stride(1),
            0,
            lse.stride(0),
            H=H,
            E=extent,
            PAGE=page,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=True,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        lse_t_pad = (num_actual_tokens + 1) & ~1
        o_part = torch.empty(
            (num_splits, num_actual_tokens, H, d_c), dtype=torch.float32, device=q.device
        )
        lse_part = torch.empty(
            (num_splits, lse_t_pad, H), dtype=torch.float32, device=q.device
        )
        _mla_r1024_int4_absorbed_decode_kernel[grid](
            q_lat,
            lo_u8,
            hi_u8,
            sc_u8,
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_part,
            lse_part,
            softmax_scale,
            visit_idx,
            num_actual_tokens,
            num_splits,
            q_lat.stride(0),
            q_lat.stride(1),
            lo_u8.stride(0),
            lo_u8.stride(1),
            hi_u8.stride(0),
            hi_u8.stride(1),
            sc_u8.stride(0),
            sc_u8.stride(1),
            rel_logits.stride(0),
            block_table.stride(0),
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            H=H,
            E=extent,
            PAGE=page,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        block_s = triton.next_power_of_2(num_splits)
        block_d = 32 if num_splits > 128 else (64 if num_splits > 64 else 128)
        _mla_decode_combine_kernel[(num_actual_tokens, H, d_c // block_d)](
            o_part,
            lse_part,
            o_lat,
            lse,
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            o_lat.stride(0),
            o_lat.stride(1),
            lse.stride(0),
            NUM_SPLITS=num_splits,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            num_warps=4,
        )

    o_g = (
        o_lat.view(num_actual_tokens, num_kv_heads, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, d_c)
    )
    o_act = (
        torch.bmm(o_g, w_uv)
        .view(num_kv_heads, num_actual_tokens, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, D)
        .float()
    )
    gate_sink(
        o_act,
        gate[:num_actual_tokens],
        lse,
        sinks[:num_actual_tokens],
        output[:num_actual_tokens],
    )
    if num_actual_tokens < T:
        output[num_actual_tokens:].zero_()
