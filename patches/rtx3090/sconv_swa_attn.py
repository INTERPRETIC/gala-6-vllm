# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling short-conv state managed as a sliding-window KV cache.

Each decoder layer owns one `InklingConvState` (an `AttentionLayerBase`) that
emits a single sliding-window KV cache for the layer's 4 sconv streams (K, V,
attn-output, mlp-output), packed head-major into one block:

    H = num_kv_heads (per-rank), N = block_size = sconv_kernel_size,
    D = head_dim(K) + head_dim(V) + hidden/H(attn) + hidden/H(mlp)

`D` is TP-invariant; per rank we store `H/TP` heads of width `D`. The conv
reads/writes this cache out-of-band via a custom backend; the (smaller) conv page
is padded up to the uniform attention page by `unify_kv_cache_spec_page_size`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    ManagerConfig,
)
from vllm.v1.request import Request

from .ops.sconv import sconv_seq_metadata

# Stream order within the per-head packed D (== contiguous sub-ranges).
_K, _V, _ATTN, _MLP = 0, 1, 2, 3


class SconvStateManager(DFlashSlidingWindowManager):
    """Conv-state cache that backs only each step's tail.

    The conv reads cached taps only for the first `W - 1` tokens of a step
    (later taps come from the step's own inputs), so a step needs real blocks
    just for its last tokens: the window, the drafts in flight that may be
    rejected, and one hit alignment so that a prefix hit at the aligned
    position below the step's end finds its window. The rest of a prefill
    chunk is null, except the window below the request's shared-prefix
    junction, where requests with the same prefix resume. Hits use the plain
    sliding-window rule (`h` needs the window before `h`): they land where a
    step ended or at a junction.
    """

    @dataclass(frozen=True, slots=True)
    class Params(DFlashSlidingWindowManager.Params):
        hit_alignment_tokens: int = 0

        @property
        def tail_tokens(self) -> int:
            # Sparse alignment-boundary backing: keep only the live step tail
            # (`W + num_spec * max_in_flight_steps`); the single alignment
            # boundary window below `num_tokens_main_model` is backed sparsely
            # inside the null run, avoiding 63 unreachable dead blocks per 512-tok
            # alignment window while preserving 100% identical prefix-hit behavior.
            return (
                self.sliding_window
                + self.num_speculative_tokens * self.max_in_flight_steps
            )

    find_longest_cache_hit = SlidingWindowManager.__dict__["find_longest_cache_hit"]
    reachable_block_mask = SlidingWindowManager.__dict__["reachable_block_mask"]

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        params = self.manager_config.params
        assert isinstance(params, SconvStateManager.Params)
        assert self.cache_hit_alignment_tokens <= params.hit_alignment_tokens, (
            "conv-state tails shorter than the prefix-hit alignment"
        )
        # req_id -> block range of the window below its shared-prefix junction.
        self._junction_blocks: dict[str, range] = {}

    @classmethod
    def max_admission_blocks(
        cls,
        config: ManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int | None:
        # Each in-flight step backs its live tail plus at most one alignment
        # boundary window; plus the shared-prefix junction window per request.
        params = config.params
        assert isinstance(params, SconvStateManager.Params)
        window_blocks = SlidingWindowManager.max_admission_blocks(
            config,
            block_size,
            max_in_flight_tokens + params.num_lookahead_tokens,
            max_model_len,
        )
        assert window_blocks is not None
        tail_blocks = (
            cdiv(
                params.tail_tokens
                + params.extra_retained_tokens
                + params.num_lookahead_tokens,
                block_size,
            )
            + 1
        )
        need_win = cdiv(params.sliding_window - 1, block_size)
        align_blocks = need_win if params.hit_alignment_tokens > 0 else 0
        return (
            min(
                window_blocks,
                (params.max_in_flight_steps + 1) * (tail_blocks + align_blocks),
            )
            + need_win
        )

    def note_shared_prefix(self, request: Request) -> None:
        # The junction, floored as `reachable_block_mask` floors it.
        align = self.cache_hit_alignment_tokens
        end = request.shared_prefix_boundary // align * align // self.block_size
        if self.enable_caching and end > 0:
            window = self.manager_config.params.sliding_window
            need = cdiv(window - 1, self.block_size)
            self._junction_blocks[request.request_id] = range(max(end - need, 0), end)
        else:
            self._junction_blocks.pop(request.request_id, None)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._junction_blocks.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    def _junction_in(self, request_id: str, start: int, stop: int) -> list[int]:
        blocks = self._junction_blocks.get(request_id, ())
        return [i for i in blocks if start <= i < stop]

    def _extra_backed_in(
        self,
        request_id: str,
        start: int,
        stop: int,
        num_tokens_main_model: int,
    ) -> list[int]:
        indices = set(self._junction_in(request_id, start, stop))
        align = self.cache_hit_alignment_tokens
        if self.enable_caching and align > 0 and num_tokens_main_model >= align:
            end = (num_tokens_main_model // align) * align // self.block_size
            need = cdiv(self.manager_config.params.sliding_window - 1, self.block_size)
            for i in range(max(end - need, 0), end):
                if start <= i < stop:
                    indices.add(i)
        return sorted(indices)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        num_blocks = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        # The junction and alignment-boundary blocks that this step's null run covers.
        start = len(self.req_to_blocks.get(request_id, ())) + len(new_computed_blocks)
        stop = self._num_unbacked_leading_blocks(num_tokens_main_model)
        return num_blocks + len(
            self._extra_backed_in(request_id, start, stop, num_tokens_main_model)
        )

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        start = len(self.req_to_blocks[request_id])
        new = super().allocate_new_blocks(request_id, num_tokens, num_tokens_main_model)
        # `new` starts with this step's null run, at block `start`.
        stop = self._num_unbacked_leading_blocks(num_tokens_main_model)
        blocks = self.req_to_blocks[request_id]
        for i in self._extra_backed_in(request_id, start, stop, num_tokens_main_model):
            assert blocks[i].is_null and new[i - start].is_null
            (block,) = self.block_pool.get_new_blocks(1)
            blocks[i] = new[i - start] = block
            if self._record_new_block_ids:
                self.new_block_ids.append(block.block_id)
        return new


@dataclass
class InklingSconvMetadata(AttentionMetadata):
    block_table: torch.Tensor  # [num_reqs, max_blocks] physical blocks per req
    slot_mapping: torch.Tensor  # [T] int64 flat slot of each token (-1 => skip)
    seq_idx: torch.Tensor  # [T] int32 token -> batch request
    query_start: torch.Tensor  # [T] int32 first x-row of each token's request


class InklingSconvMetadataBuilder(AttentionMetadataBuilder[InklingSconvMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        assert isinstance(kv_cache_spec, AttentionSpec)
        # Persistent per-token buffers for CUDA graph capture.
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.seq_idx_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )
        self.query_start_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
        num_padded_tokens = common_attn_metadata.slot_mapping.shape[0]
        assert num_padded_tokens >= num_actual_tokens

        # Per-token seq_idx (owning request) and query_start (first x-row of
        # that request; the fused kernel uses it to tell same-forward taps,
        # read from x, from pre-forward taps, read from cache) in one launch.
        sconv_seq_metadata(
            common_attn_metadata.query_start_loc,
            num_reqs,
            num_actual_tokens,
            self.seq_idx_buffer,
            self.query_start_buffer,
            num_padded_tokens,
        )

        return InklingSconvMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping[:num_padded_tokens],
            seq_idx=self.seq_idx_buffer[:num_padded_tokens],
            query_start=self.query_start_buffer[:num_padded_tokens],
        )


class InklingSconvBackend(AttentionBackend):
    """Custom dummy backend for the sconv sliding-window cache management."""

    @staticmethod
    def get_name() -> str:
        return "INKLING_SCONV_SWA"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError(
            "InklingSconvBackend has no attention impl; the conv runs out-of-band."
        )

    @staticmethod
    def get_builder_cls() -> type[InklingSconvMetadataBuilder]:
        return InklingSconvMetadataBuilder


class InklingConvState(nn.Module, AttentionLayerBase):
    """Per-decoder-layer owner emitting one sliding-window conv-state spec."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        kernel_size: int,
        prefix: str,
        replicate_hidden: bool = False,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Bound to the manager-allocated paged cache by bind_kv_cache; a
        # placeholder until then. Read out-of-band by InklingShortConv.
        self.kv_cache = torch.tensor([])
        tp_size = get_tensor_model_parallel_world_size()
        # Guardrails for the conv-state layout below; only these are exercised.
        # tp_size <= num_kv_heads keeps >=1 whole KV head per rank (no
        # replication/clamping).
        assert tp_size <= num_kv_heads, (
            f"sconv SWA cache supports tp_size <= num_kv_heads ({num_kv_heads}), "
            f"got {tp_size}"
        )
        # By default the attn-/mlp-output sconv streams are hidden-sharded:
        # each rank owns its H/tp chunk (the sublayer outputs are
        # reduce-scattered / all-gathered around the conv), so D is
        # TP-invariant. With ``replicate_hidden``, each rank spreads the full
        # hidden width over its local heads, so D grows with TP.
        self.num_kv_heads = num_kv_heads // tp_size
        hidden_per_head = hidden_size // (
            self.num_kv_heads if replicate_hidden else num_kv_heads
        )
        # Packed per-head width: K + V + attn-output chunk + mlp-output chunk,
        # padded to a power of two so every layer's conv page is the same size.
        # The page unifier may still scale the logical conv block size up to
        # match a larger attention page; index the bound cache with its runtime
        # token dim (``cache_block_size``), not this kernel window size.
        raw_head_size = 2 * head_dim + 2 * hidden_per_head
        self.head_size = 1 << (raw_head_size - 1).bit_length()
        self.sliding_window = kernel_size
        self.block_size = kernel_size
        # Per-head D-sub-range (offset, width) for each stream. Streams share
        # the cache; each writes/reads its own width across all H heads.
        self.stream_ranges: tuple[tuple[int, int], ...] = (
            (0, head_dim),  # _K
            (head_dim, head_dim),  # _V
            (2 * head_dim, hidden_per_head),  # _ATTN
            (2 * head_dim + hidden_per_head, hidden_per_head),  # _MLP
        )
        vllm_config = get_current_vllm_config()
        self._dtype = vllm_config.model_config.dtype
        assert self._dtype == torch.bfloat16, (
            f"sconv SWA cache supports bfloat16 only, got {self._dtype}"
        )
        # Register in the forward context so the runner enumerates this owner as
        # an attention-like layer (get_kv_cache_config / get_attn_backend).
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def forward(self): ...

    @property
    def cache_block_size(self) -> int:
        """Return the block size used by cache metadata and physical indexing."""
        if self.kv_cache.numel() > 0:
            return self.kv_cache.shape[2]
        return self.block_size

    def get_attn_backend(self) -> type[AttentionBackend]:
        return InklingSconvBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,  # all 4 streams packed into head_size
            dtype=self._dtype,
        )
        text_cfg = vllm_config.model_config.hf_config.get_text_config()
        ckv = getattr(text_cfg, "kv_compression", None)
        has_compressed_kv = (
            int(getattr(text_cfg, "mla_d_c", 0) or 0) == 512
            and isinstance(ckv, dict)
            and "int4" in str(ckv.get("kv_quant_mode", ""))
        )
        mla_d_c = (
            256
            if has_compressed_kv
            else int(getattr(text_cfg, "mla_d_c", 0) or 0)
        )
        full_kv_dim = 2 * text_cfg.num_key_value_heads * text_cfg.head_dim
        mla_ratio = (
            full_kv_dim // mla_d_c
            if (mla_d_c > 0 and full_kv_dim % mla_d_c == 0)
            else 1
        )
        return SconvStateManager.layer_config(
            spec,
            sliding_window=self.sliding_window,
            num_speculative_tokens=vllm_config.num_speculative_tokens,
            max_in_flight_steps=vllm_config.max_concurrent_batches,
            num_lookahead_tokens=vllm_config.num_lookahead_tokens,
            hit_alignment_tokens=vllm_config.cache_config.block_size * mla_ratio,
        )
