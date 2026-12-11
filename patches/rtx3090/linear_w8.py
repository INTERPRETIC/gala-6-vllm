# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8A16 linear helpers for SM86."""

import torch

from vllm.triton_utils import tl, triton

GROUP = 128
_CUBLAS_MIN_M = 512


def quantize_int8(weight: torch.Tensor):
    """bf16 `[N, K]` -> int8 codes `[N, K]` and bf16 scales `[N, K / GROUP]`."""
    g = weight.float().unflatten(1, (-1, GROUP))
    scale = (g.abs().amax(-1) / 127.0).clamp_min(1e-10).to(torch.bfloat16)
    q = (g / scale.float()[..., None]).round().clamp(-127, 127)
    return q.flatten(1).to(torch.int8), scale


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (q.float().unflatten(1, (-1, GROUP)) * scale.float()[..., None]).flatten(1)


@triton.jit
def _dequant_w8_bf16_kernel(
    W, S, Out, N, K, SW, SS, SO,
    BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    rows = pid_n * BN + tl.arange(0, BN)
    row_ok = rows < N
    ks = pid_g * BK + tl.arange(0, BK)
    w = tl.load(
        W + rows[:, None].to(tl.int64) * SW + ks[None, :],
        mask=row_ok[:, None],
        other=0,
    )
    s = tl.load(S + rows.to(tl.int64) * SS + pid_g, mask=row_ok, other=0).to(tl.float32)
    y = (w.to(tl.float32) * s[:, None]).to(tl.bfloat16)
    tl.store(
        Out + rows[:, None].to(tl.int64) * SO + ks[None, :],
        y,
        mask=row_ok[:, None],
    )


def dequantize_int8_bf16(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    out = torch.empty((n, k), dtype=torch.bfloat16, device=q.device)
    bn = 64
    grid = (triton.cdiv(n, bn), k // GROUP)
    _dequant_w8_bf16_kernel[grid](
        q, scale, out, n, k,
        q.stride(0), scale.stride(0), out.stride(0),
        BN=bn, BK=GROUP, num_warps=4, num_stages=2,
    )  # fmt: skip
    return out


@triton.jit
def _w8_kernel(
    X, W, S, Y, M, N, K, SX, SW, SS, SY,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    col_ok = cols < N
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(0, tl.cdiv(K, BK)):
        ks = g * BK + tl.arange(0, BK)
        w = tl.load(
            W + cols[None, :].to(tl.int64) * SW + ks[:, None],
            col_ok[None, :],
            other=0,
        )
        x = tl.load(
            X + rows[:, None].to(tl.int64) * SX + ks[None, :],
            rows[:, None] < M,
            other=0,
        )
        s = tl.load(S + cols.to(tl.int64) * SS + g, col_ok, other=0).to(tl.float32)
        acc += tl.dot(x, w.to(tl.bfloat16)) * s[None, :]
    tl.store(
        Y + rows[:, None].to(tl.int64) * SY + cols[None, :],
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & col_ok[None, :],
    )


def w8_matmul(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`x [M, K] bf16 @ dequant(q, scale).T` -> `[M, N]` bf16."""
    m, k = x.shape
    n = q.shape[0]
    assert k % GROUP == 0 and q.shape[1] == k and x.stride(1) == 1
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    if (
        _CUBLAS_MIN_M > 0
        and m >= _CUBLAS_MIN_M
        and n < 32768
        and x.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
    ):
        w_bf16 = dequantize_int8_bf16(q, scale)
        torch.matmul(x, w_bf16.t(), out=out)
        return out
    size = 0 if n <= 1024 else 1 if n < 4096 else 2 if n < 32768 else 3
    if m == 1:
        tiles = ((16, 16, 2, 4), (16, 16, 2, 4), (16, 32, 4, 3), (16, 128, 8, 5))
    elif m <= 12:
        tiles = ((16, 32, 4, 4), (16, 32, 4, 4), (16, 32, 4, 3), (16, 128, 8, 5))
    elif m <= 32:
        tiles = ((16, 32, 4, 3), (16, 64, 8, 3), (32, 128, 8, 3), (32, 64, 4, 2))
    elif m <= 64:
        tiles = ((32, 32, 8, 3), (32, 64, 4, 3), (32, 128, 4, 3), (64, 128, 4, 2))
    elif m <= 128:
        tiles = ((32, 64, 4, 3), (32, 128, 8, 3), (64, 256, 8, 3), (128, 128, 8, 2))
    else:
        tiles = ((64, 256, 8, 3),) * 4
    bm, bn, warps, stages = tiles[size]
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm))
    _w8_kernel[grid](
        x, q, scale, out, m, n, k,
        x.stride(0), q.stride(0), scale.stride(0), out.stride(0),
        BM=bm, BN=bn, BK=GROUP, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out


class W8Linear:
    """`x @ weight.T` for a bf16 `weight [N, K]`, as int8 W8A16."""

    def __init__(self, weight: torch.Tensor) -> None:
        self.size_n, self.size_k = weight.shape
        self.q, self.scale = quantize_int8(weight)

    def __call__(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return w8_matmul(x.contiguous(), self.q, self.scale, out)

    def multi(
        self, inputs: list[torch.Tensor], col_ranges: list[tuple[int, int]]
    ) -> list[torch.Tensor]:
        """`inputs[i] @ weight[col_ranges[i]].T` for each i, reading the weight
        once when the stacked rows fit one decode tile, else one launch each."""
        rows = [x.shape[0] for x in inputs]
        if sum(rows) <= 32:
            y = w8_matmul(torch.cat(inputs), self.q, self.scale)
            out, start = [], 0
            for r, (lo, hi) in zip(rows, col_ranges):
                out.append(y[start : start + r, lo:hi])
                start += r
            return out
        return [
            w8_matmul(x.contiguous(), self.q[lo:hi], self.scale[lo:hi])
            for x, (lo, hi) in zip(inputs, col_ranges)
        ]
