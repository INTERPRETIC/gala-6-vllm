# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared Triton latent KV attention helpers for SM86 (RTX 3090)."""

from __future__ import annotations


import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton

from .e4m3 import _NATIVE_E4M3, _e4m3_f16, cast_store, e4m3_arg, e4m3_f16_scaled, from_e4m3

_U8_KV_SCALE = tl.constexpr(256.0)
_SHEAR_TILE = tl.constexpr(128)
_LN2 = 0.6931471805599453
_LOG2E = 1.4426950408889634


@triton.jit
def _load_fp8_slice(ptr, row_offsets, col_base, mask, dtype: tl.constexpr, D: tl.constexpr):
    """Load [BLOCK_N, D] slice starting at column `col_base` from FP8/u8 latent cache."""
    if ptr.dtype.element_ty == tl.uint8:
        codes = tl.load(
            ptr + row_offsets[:, None] + (col_base + tl.arange(0, D))[None, :],
            mask=mask[:, None],
            other=0,
        )
        return e4m3_f16_scaled(codes)
    half = tl.arange(0, D // 2)
    pair = tl.load(
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of((row_offsets + col_base) // 2, D // 2)[:, None]
        + half[None, :],
        mask=mask[:, None],
        other=0,
    )
    if _NATIVE_E4M3:
        lo, hi = tl.inline_asm_elementwise(
            "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
            "=h,=h,h",
            [pair],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=1,
        )
    else:
        lo = _e4m3_f16(pair & 0xFF).to(tl.float16, bitcast=True)
        hi = _e4m3_f16(pair >> 8).to(tl.float16, bitcast=True)
    return tl.interleave(lo, hi).to(dtype)


# ---------------------------------------------------------------------------
# 1. Write compressed latent c_kv [T, D_LAT] into paged latent_cache [B, PAGE, D_LAT]
# ---------------------------------------------------------------------------


@triton.jit
def _mla_write_latent_kernel(
    C_in,
    Cache,
    SlotMap,
    stride_in_t,
    stride_c_blk,
    stride_c_slot,
    PAGE: tl.constexpr,
    D_LAT: tl.constexpr,
):
    t = tl.program_id(0)
    slot = tl.load(SlotMap + t).to(tl.int64)
    if slot < 0:
        return
    offs_d = tl.arange(0, D_LAT)
    val = tl.load(C_in + t.to(tl.int64) * stride_in_t + offs_d)
    blk = slot // PAGE
    off = slot % PAGE
    dst = Cache + blk * stride_c_blk + off * stride_c_slot + offs_d
    tl.store(dst, cast_store(val, Cache.dtype.element_ty))


def mla_write_latent_cache(
    c_kv: torch.Tensor,
    latent_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write `c_kv` [T, D_LAT] (bf16) into `latent_cache` [num_blocks, PAGE, D_LAT]."""
    T, d_lat = c_kv.shape
    if T == 0:
        return
    page = latent_cache.shape[1]
    assert latent_cache.shape[2] == d_lat and latent_cache.stride(2) == 1
    assert c_kv.stride(1) == 1
    _mla_write_latent_kernel[(T,)](
        c_kv,
        e4m3_arg(latent_cache),
        slot_mapping,
        c_kv.stride(0),
        latent_cache.stride(0),
        latent_cache.stride(1),
        PAGE=page,
        D_LAT=d_lat,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 2. Gather & dequantize latent chunk [k0 : k0 + klen] -> bf16 [klen, D_LAT]
# ---------------------------------------------------------------------------


@triton.jit
def _mla_gather_latent_kernel(
    Cache,
    BlockTableReq,
    Out,
    k0,
    klen,
    stride_c_blk,
    stride_c_slot,
    stride_out_t,
    PAGE: tl.constexpr,
    D_LAT: tl.constexpr,
    BT: tl.constexpr,
):
    tile = tl.program_id(0)
    local_t = tile * BT + tl.arange(0, BT)
    mask = local_t < klen
    gpos = (k0 + local_t).to(tl.int64)
    page_idx = gpos // PAGE
    slot = gpos % PAGE
    page = tl.load(BlockTableReq + page_idx, mask=mask, other=0).to(tl.int64)
    offs_d = tl.arange(0, D_LAT)
    ptrs = Cache + page[:, None] * stride_c_blk + slot[:, None] * stride_c_slot + offs_d[None, :]
    if Cache.dtype.element_ty == tl.uint8:
        codes = tl.load(ptrs, mask=mask[:, None], other=0)
        vals = from_e4m3(codes).to(tl.bfloat16)
    else:
        vals = tl.load(ptrs, mask=mask[:, None], other=0.0).to(tl.bfloat16)
    tl.store(
        Out + local_t.to(tl.int64)[:, None] * stride_out_t + offs_d[None, :],
        vals,
        mask=mask[:, None],
    )


def mla_gather_latent_chunk(
    latent_cache: torch.Tensor,
    block_table_req: torch.Tensor,
    k0: int,
    klen: int,
    out_bf16: torch.Tensor,
) -> None:
    """Gather `klen` latent rows starting at global pos `k0` into `out_bf16` [klen, D_LAT]."""
    page, d_lat = latent_cache.shape[1], latent_cache.shape[2]
    bt = 8
    _mla_gather_latent_kernel[(triton.cdiv(klen, bt),)](
        e4m3_arg(latent_cache),
        block_table_req,
        out_bf16,
        k0,
        klen,
        latent_cache.stride(0),
        latent_cache.stride(1),
        out_bf16.stride(0),
        PAGE=page,
        D_LAT=d_lat,
        BT=bt,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 3. Absorbed-MLA Split-KV Decode Attention (H_q=24, H_kv=1, D_LAT=512)
# ---------------------------------------------------------------------------


@triton.jit
def _mla_absorbed_decode_kernel(
    Q,
    C,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_c_blk,
    stride_c_slot,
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
    D_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
):
    """4x128-slice Absorbed-MLA Split-KV decode kernel tuned for SM86 (RTX 3090).

    Verified 0.318 ms @ 256K (422 GB/s) and 1.232 ms @ 1M (436 GB/s) with
    BM=32, BN=64, num_warps=8, num_stages=2 (zero SMEM/register spill).
    """
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    TILES_PER_PAGE: tl.constexpr = PAGE // BLOCK_N
    D_SLICE: tl.constexpr = D_HALF // 2  # 128 for d_lat=512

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

    d = tl.arange(0, D_SLICE)
    offs_n = tl.arange(0, BLOCK_N)
    q_base = Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h
    q0 = tl.load(q_base + (0 * D_SLICE + d)[None, :], mask=row_valid[:, None], other=0.0)
    q1 = tl.load(q_base + (1 * D_SLICE + d)[None, :], mask=row_valid[:, None], other=0.0)
    q2 = tl.load(q_base + (2 * D_SLICE + d)[None, :], mask=row_valid[:, None], other=0.0)
    q3 = tl.load(q_base + (3 * D_SLICE + d)[None, :], mask=row_valid[:, None], other=0.0)

    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    U8_KV: tl.constexpr = C.dtype.element_ty == tl.uint8
    if U8_KV:
        q0 = q0.to(tl.float16)
        q1 = q1.to(tl.float16)
        q2 = q2.to(tl.float16)
        q3 = q3.to(tl.float16)
        qk_scale = qk_scale * _U8_KV_SCALE

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    a0 = tl.zeros([BLOCK_M, D_SLICE], tl.float32)
    a1 = tl.zeros([BLOCK_M, D_SLICE], tl.float32)
    a2 = tl.zeros([BLOCK_M, D_SLICE], tl.float32)
    a3 = tl.zeros([BLOCK_M, D_SLICE], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt

    # Branchless interior fast loop strictly outside relative-bias extent E and causal diagonal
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
            c_ptrs = page * stride_c_blk + slot * stride_c_slot
        else:
            keys = n * BLOCK_N + offs_n
            page = tl.load(block_table + keys // PAGE).to(tl.int64)
            c_ptrs = page * stride_c_blk + (keys % PAGE).to(tl.int64) * stride_c_slot
        all_true = offs_n >= 0
        # Stream each [BN, 128] slice for QK and reload from L1 for PV to cut
        # register spills on SM86 (verified faster across all q=1..8 and 8K..1M).
        if C.dtype.element_ty.primitive_bitwidth == 8:
            c_t = _load_fp8_slice(C, c_ptrs, 0 * D_SLICE, all_true, q0.dtype, D_SLICE)
            s = tl.dot(q0, tl.trans(c_t))
            c_t = _load_fp8_slice(C, c_ptrs, 1 * D_SLICE, all_true, q1.dtype, D_SLICE)
            s += tl.dot(q1, tl.trans(c_t))
            c_t = _load_fp8_slice(C, c_ptrs, 2 * D_SLICE, all_true, q2.dtype, D_SLICE)
            s += tl.dot(q2, tl.trans(c_t))
            c_t = _load_fp8_slice(C, c_ptrs, 3 * D_SLICE, all_true, q3.dtype, D_SLICE)
            s = (s + tl.dot(q3, tl.trans(c_t))) * qk_scale
        else:
            c_t = tl.load(C + c_ptrs[:, None] + (0 * D_SLICE + d)[None, :]).to(q0.dtype)
            s = tl.dot(q0, tl.trans(c_t))
            c_t = tl.load(C + c_ptrs[:, None] + (1 * D_SLICE + d)[None, :]).to(q1.dtype)
            s += tl.dot(q1, tl.trans(c_t))
            c_t = tl.load(C + c_ptrs[:, None] + (2 * D_SLICE + d)[None, :]).to(q2.dtype)
            s += tl.dot(q2, tl.trans(c_t))
            c_t = tl.load(C + c_ptrs[:, None] + (3 * D_SLICE + d)[None, :]).to(q3.dtype)
            s = (s + tl.dot(q3, tl.trans(c_t))) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(q0.dtype)
        if C.dtype.element_ty.primitive_bitwidth == 8:
            c_t = _load_fp8_slice(C, c_ptrs, 0 * D_SLICE, all_true, q0.dtype, D_SLICE)
            a0 = a0 * alpha[:, None] + tl.dot(p_cast, c_t)
            c_t = _load_fp8_slice(C, c_ptrs, 1 * D_SLICE, all_true, q1.dtype, D_SLICE)
            a1 = a1 * alpha[:, None] + tl.dot(p_cast, c_t)
            c_t = _load_fp8_slice(C, c_ptrs, 2 * D_SLICE, all_true, q2.dtype, D_SLICE)
            a2 = a2 * alpha[:, None] + tl.dot(p_cast, c_t)
            c_t = _load_fp8_slice(C, c_ptrs, 3 * D_SLICE, all_true, q3.dtype, D_SLICE)
            a3 = a3 * alpha[:, None] + tl.dot(p_cast, c_t)
        else:
            c_t = tl.load(C + c_ptrs[:, None] + (0 * D_SLICE + d)[None, :]).to(q0.dtype)
            a0 = a0 * alpha[:, None] + tl.dot(p_cast, c_t)
            c_t = tl.load(C + c_ptrs[:, None] + (1 * D_SLICE + d)[None, :]).to(q1.dtype)
            a1 = a1 * alpha[:, None] + tl.dot(p_cast, c_t)
            c_t = tl.load(C + c_ptrs[:, None] + (2 * D_SLICE + d)[None, :]).to(q2.dtype)
            a2 = a2 * alpha[:, None] + tl.dot(p_cast, c_t)
            c_t = tl.load(C + c_ptrs[:, None] + (3 * D_SLICE + d)[None, :]).to(q3.dtype)
            a3 = a3 * alpha[:, None] + tl.dot(p_cast, c_t)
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
            c_ptrs = page * stride_c_blk + slot * stride_c_slot
        else:
            page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0).to(tl.int64)
            c_ptrs = page * stride_c_blk + (keys % PAGE).to(tl.int64) * stride_c_slot
        if C.dtype.element_ty.primitive_bitwidth == 8:
            c0 = _load_fp8_slice(C, c_ptrs, 0 * D_SLICE, key_valid, q0.dtype, D_SLICE)
            s = tl.dot(q0, tl.trans(c0))
            c1 = _load_fp8_slice(C, c_ptrs, 1 * D_SLICE, key_valid, q1.dtype, D_SLICE)
            s += tl.dot(q1, tl.trans(c1))
            c2 = _load_fp8_slice(C, c_ptrs, 2 * D_SLICE, key_valid, q2.dtype, D_SLICE)
            s += tl.dot(q2, tl.trans(c2))
            c3 = _load_fp8_slice(C, c_ptrs, 3 * D_SLICE, key_valid, q3.dtype, D_SLICE)
            s = (s + tl.dot(q3, tl.trans(c3))) * qk_scale
        else:
            c0 = tl.load(
                C + c_ptrs[:, None] + (0 * D_SLICE + d)[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q0.dtype)
            s = tl.dot(q0, tl.trans(c0))
            c1 = tl.load(
                C + c_ptrs[:, None] + (1 * D_SLICE + d)[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q1.dtype)
            s += tl.dot(q1, tl.trans(c1))
            c2 = tl.load(
                C + c_ptrs[:, None] + (2 * D_SLICE + d)[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q2.dtype)
            s += tl.dot(q2, tl.trans(c2))
            c3 = tl.load(
                C + c_ptrs[:, None] + (3 * D_SLICE + d)[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q3.dtype)
            s = (s + tl.dot(q3, tl.trans(c3))) * qk_scale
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
        p_cast = p.to(c0.dtype)
        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c0)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c1)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c2)
        a3 = a3 * alpha[:, None] + tl.dot(p_cast, c3)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)
    if U8_KV:
        inv_l = inv_l * _U8_KV_SCALE
    o0 = a0 * inv_l[:, None]
    o1 = a1 * inv_l[:, None]
    o2 = a2 * inv_l[:, None]
    o3 = a3 * inv_l[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))

    if SINGLE_SPLIT:
        out_base = Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(out_base + (0 * D_SLICE + d)[None, :], o0.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (1 * D_SLICE + d)[None, :], o1.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (2 * D_SLICE + d)[None, :], o2.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (3 * D_SLICE + d)[None, :], o3.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(Lse + token * stride_lse_t + head, lse2 * 0.6931471805599453, mask=row_valid)
    else:
        out_base = (
            Out
            + split.to(tl.int64) * stride_out_s
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
        )
        tl.store(out_base + (0 * D_SLICE + d)[None, :], o0, mask=row_valid[:, None])
        tl.store(out_base + (1 * D_SLICE + d)[None, :], o1, mask=row_valid[:, None])
        tl.store(out_base + (2 * D_SLICE + d)[None, :], o2, mask=row_valid[:, None])
        tl.store(out_base + (3 * D_SLICE + d)[None, :], o3, mask=row_valid[:, None])
        tl.store(
            Lse + split.to(tl.int64) * stride_lse_s + token * stride_lse_t + head,
            lse2,
            mask=row_valid,
        )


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
    lse_final = tl.where(empty | (w_sum == 0.0), float("-inf"), (m_safe + tl.log2(tl.where(w_sum > 0.0, w_sum, 1.0))) * 0.6931471805599453)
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


def plan_mla_decode_splits(
    num_reqs: int, max_query_len: int, block_m: int = 32, num_heads: int = 24
) -> int:
    """Choose Split-KV split count based on batch shape (CUDA-graph safe)."""
    m_tiles = triton.cdiv(max_query_len * num_heads, block_m)
    base_ctas = max(1, num_reqs * m_tiles)
    num_sms = 82
    eff_waves = 1 if base_ctas <= 4 else 2
    target_ctas = num_sms * eff_waves
    splits = max(2, target_ctas // base_ctas)
    return max(1, min(splits, num_sms))


def mla_absorbed_decode_attention(
    q: torch.Tensor,
    latent_cache: torch.Tensor,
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
    max_seqlen_hint: int = 0,
) -> None:
    """Exact absorbed Pure-MLA decode/verify attention + gate_sink into `output` [T, H*D].

    Args:
        q: [T, 24, 128] bf16 (clipped & tau-scaled queries)
        latent_cache: [num_blocks, PAGE, 512] uint8(E4M3)/fp8/bf16
        w_uk: [8, 128, 512] bf16 (W_UK^T per KV head)
        w_uv: [8, 512, 128] bf16 (W_UV^T per KV head)
        rel_logits: [T + 128, 24, E_PAD] bf16 (sheared relative logits)
        gate: [T, 24 * 128] bf16
        sinks: [T, 24] bf16
        output: [T, 24 * 128] bf16
    """
    from .attention import gate_sink

    T, H, D = q.shape
    num_kv_heads = w_uk.shape[0]
    G = H // num_kv_heads
    d_lat = w_uk.shape[2]
    assert d_lat == 512 and D == 128 and num_kv_heads == 8 and G == 3
    page = latent_cache.shape[1]
    extent = rel_logits.shape[2] - 256
    num_reqs = cache_seqlens.shape[0]

    # 1. Absorb W_uk into Q: [T, 8, 3, 128] x [8, 128, 512] -> [T, 24, 512]
    q_act = q[:num_actual_tokens]
    q_g = q_act.view(num_actual_tokens, num_kv_heads, G, D).permute(1, 0, 2, 3).reshape(
        num_kv_heads, num_actual_tokens * G, D
    )
    q_abs = (
        torch.bmm(q_g, w_uk)
        .view(num_kv_heads, num_actual_tokens, G, d_lat)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, d_lat)
    )

    block_m, block_n, num_warps, num_stages = 32, 64, 8, 1

    # Batch-shape-only wave-exact split count (safe for CUDAGraphMode.FULL capture/replay).
    num_splits = plan_mla_decode_splits(num_reqs, max_query_len, block_m=block_m, num_heads=H)

    m_tiles = triton.cdiv(max_query_len * H, block_m)
    grid = (m_tiles, num_splits, num_reqs)

    o_lat = torch.empty((num_actual_tokens, H, d_lat), dtype=q.dtype, device=q.device)
    lse = torch.empty((num_actual_tokens, H), dtype=torch.float32, device=q.device)

    if num_splits == 1:
        _mla_absorbed_decode_kernel[grid](
            q_abs,
            e4m3_arg(latent_cache),
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_lat,
            lse,
            softmax_scale,
            num_actual_tokens,
            1,
            q_abs.stride(0),
            q_abs.stride(1),
            latent_cache.stride(0),
            latent_cache.stride(1),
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
            D_HALF=d_lat // 2,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=True,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        o_part = torch.empty(
            (num_splits, num_actual_tokens, H, d_lat), dtype=torch.float32, device=q.device
        )
        lse_part = torch.empty(
            (num_splits, num_actual_tokens, H), dtype=torch.float32, device=q.device
        )
        _mla_absorbed_decode_kernel[grid](
            q_abs,
            e4m3_arg(latent_cache),
            rel_logits,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            o_part,
            lse_part,
            softmax_scale,
            num_actual_tokens,
            num_splits,
            q_abs.stride(0),
            q_abs.stride(1),
            latent_cache.stride(0),
            latent_cache.stride(1),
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
            D_HALF=d_lat // 2,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            SINGLE_SPLIT=False,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        block_d = 64 if num_splits > 64 else 128
        _mla_decode_combine_kernel[(num_actual_tokens, H, d_lat // block_d)](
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
            BLOCK_S=triton.next_power_of_2(num_splits),
            BLOCK_D=block_d,
            num_warps=4,
        )

    # 2. Project latent output back to head_dim=128 via W_uv: [T, 8, 3, 512] x [8, 512, 128]
    o_g = o_lat.view(num_actual_tokens, num_kv_heads, G, d_lat).permute(1, 0, 2, 3).reshape(
        num_kv_heads, num_actual_tokens * G, d_lat
    )
    o_128 = (
        torch.bmm(o_g, w_uv)
        .view(num_kv_heads, num_actual_tokens, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, D)
        .to(torch.float32)
    )
    gate_sink(
        o_128,
        gate[:num_actual_tokens],
        lse,
        sinks[:num_actual_tokens],
        output[:num_actual_tokens],
    )
    if num_actual_tokens < T:
        output[num_actual_tokens:].zero_()


# ---------------------------------------------------------------------------
# 4. Chunked-Decompress Prefill GQA Attention (D=128, online O/LSE merge)
# ---------------------------------------------------------------------------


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
                Out + tok.to(tl.int64)[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :],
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
        k = tl.trans(tl.load(k_base + local_k[:, None] * stride_k_t + offs_d[None, :]).to(q.dtype))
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
    lse_new = tl.where(empty, float("-inf"), (m_i + tl.log2(tl.where(empty, 1.0, l_i))) * 0.6931471805599453)

    out_ptrs = Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :]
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
        lse_comb = tl.where(both_empty | (denom == 0.0), float("-inf"), m_safe + tl.log2(tl.where(denom > 0.0, denom, 1.0)) * 0.6931471805599453)
        tl.store(out_ptrs, o_comb, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse_comb, mask=row_valid)
    else:
        tl.store(out_ptrs, o, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse_new, mask=row_valid)


def mla_prefill_chunked_attention(
    q: torch.Tensor,
    latent_cache: torch.Tensor,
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
    w_uk: torch.Tensor | None = None,
) -> None:
    """Chunked latent-gather + decompression + GQA prefill for SM86."""
    num_tokens, H, D = q.shape
    num_kv_heads = 8
    G = H // num_kv_heads
    d_lat = latent_cache.shape[2]
    page = latent_cache.shape[1]
    extent = rel_logits.shape[2] - 256
    chunk_size = 32768

    max_seq = int(max(seq_lens_cpu)) if len(seq_lens_cpu) > 0 else 0
    buf_len = min(chunk_size, max(max_seq, 1))
    c_buf = torch.empty((buf_len, d_lat), dtype=torch.bfloat16, device=q.device)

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
            mla_gather_latent_chunk(latent_cache, bt_req, k0, klen, c_slice)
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
