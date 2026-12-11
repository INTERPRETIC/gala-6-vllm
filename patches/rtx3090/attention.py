# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 attention patch for SM86 (RTX 3090)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import partial
from typing import cast

import numpy as np
import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling.nvidia.ops.fa4_rel_attention import bucket_max_seqlen_q
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from ..configs import Inkling2ModelConfig
from .lora import add_linear_lora
from .ops import is_sm8x, use_sm12x_path, use_sm100_kernels
from .ops.attention import (
    _INKLING2_FA4_REL_ATTENTION_KERNEL,
    gate_sink,
    plan_attention,
    plan_decode_attention,
    rel_decode_attention,
)
from .ops.attention_sm90 import MODE_OUT_LSE, rel_attention
from .ops.linear import linear
from .ops.linear_w8 import W8Linear
from .ops.ll_gemm_sm120 import qkv_bmm, use_qkv_bmm
from .ops.mla_attention_sm86 import (
    mla_absorbed_decode_attention,
    mla_prefill_chunked_attention,
    mla_write_latent_cache,
)
from .ops.mla_int4_sm86 import (
    MLA_INT4_STRIDE_BYTES,
    mla_fp8_g64_absorbed_decode_attention,
    mla_fp8_g64_prefill_chunked_attention,
    mla_fp8_g64_write_cache,
    mla_int4_absorbed_decode_attention,
    mla_int4_prefill_chunked_attention,
    mla_int4_write_cache,
    mla_r1024_int4_absorbed_decode_attention,
    mla_r1024_int4_prefill_chunked_attention,
    mla_r1024_int4_write_cache,
)
from .ops.sconv import attention_prologue, shift_rel_proj
from .sconv import K_STREAM, V_STREAM, Inkling2ShortConv, conv_metadata


@dataclass
class Inkling2AttentionMetadata(FlashAttentionMetadata):
    # Host copies for planning FA4 splits (exact for prefill requests).
    query_lens_cpu: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    seq_lens_cpu: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))


class Inkling2AttentionMetadataBuilder(FlashAttentionMetadataBuilder):
    """Orders decode/verify requests first and records the split, so that a
    mixed batch runs its decode part on `rel_decode_attention`."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Inkling2AttentionMetadata:
        cm = common_attn_metadata
        assert cm.seq_lens_cpu_upper_bound is not None
        md = Inkling2AttentionMetadata(
            **vars(super().build(common_prefix_len, cm, fast_build)),
            query_lens_cpu=cm.query_start_loc_cpu.diff().numpy(),
            seq_lens_cpu=cm.seq_lens_cpu_upper_bound.numpy(),
        )
        assert self.reorder_batch_threshold is not None
        (
            md.num_decode_reqs,
            md.num_prefill_reqs,
            md.num_decode_tokens,
            md.num_prefill_tokens,
        ) = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.reorder_batch_threshold
        )
        return md


class Inkling2AttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[FlashAttentionMetadataBuilder]:
        return Inkling2AttentionMetadataBuilder


def _kv_cache_layer_config(
    vllm_config: VllmConfig,
    num_kv_heads: int,
    head_dim: int,
    sliding_window: int | None,
    mla_d_c: int = 0,
) -> KVCacheLayerConfig:
    kv_dtype = kv_cache_dtype_str_to_dtype(
        vllm_config.cache_config.cache_dtype, vllm_config.model_config
    )
    if mla_d_c > 0 and sliding_window is None:
        assert mla_d_c % 2 == 0
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=mla_d_c // 2,
            head_size_v=mla_d_c // 2,
            dtype=kv_dtype,
        )
        return FullAttentionManager.layer_config(spec)
    spec = AttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=kv_dtype,
    )
    if sliding_window is not None:
        return SlidingWindowManager.layer_config(spec, sliding_window=sliding_window)
    return FullAttentionManager.layer_config(spec)


class Inkling2AttentionPassCache(nn.Module, AttentionLayerBase):
    """The KV cache of one extra loop pass (or split-scale / dual-half auxiliary cache)."""

    def __init__(
        self,
        prefix: str,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: int | None,
        mla_d_c: int = 0,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.mla_d_c = mla_d_c
        self.kv_cache = torch.tensor([])
        forward_context = get_current_vllm_config().compilation_config
        if prefix in forward_context.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        forward_context.static_forward_context[prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2AttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return _kv_cache_layer_config(
            vllm_config,
            self.num_kv_heads,
            self.head_dim,
            self.sliding_window,
            mla_d_c=self.mla_d_c,
        )


class Inkling2Attention(nn.Module, AttentionLayerBase):
    """Inkling2 attention for one decoder layer."""

    def __init__(
        self,
        config: Inkling2ModelConfig,
        is_local: bool,
        conv_state: InklingConvState,
        prefix: str,
        pass_conv_states: tuple[InklingConvState, ...] = (),
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.is_local = is_local
        num_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        num_kv_heads = (
            config.swa_num_key_value_heads if is_local else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        self.d_rel = config.d_rel
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        assert num_heads % tp_size == 0 and num_kv_heads % tp_size == 0
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = num_kv_heads // tp_size
        self.scaling = self.head_dim**-0.5
        self.sliding_window = config.sliding_window_size
        self.rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.window_size = (config.sliding_window_size - 1, 0) if is_local else (-1, -1)
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps
        assert config.use_value_norm_no_gamma

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.split_sizes = [
            q_size,
            self.num_heads * self.d_rel,
            q_size,
            self.num_heads,
            kv_size,
            kv_size,
        ]
        q_side = sum(self.split_sizes[:4])
        self.q_side_splits = [*self.split_sizes[:4], -q_side % 8]
        pad_size = -sum(self.split_sizes) % 8
        if pad_size:
            self.split_sizes.append(pad_size)
        self.qkvr = MergedColumnParallelLinear(
            config.hidden_size,
            [size * tp_size for size in self.split_sizes],
            bias=False,
            prefix=f"{prefix}.qkvr",
        )
        self.wo_ud = RowParallelLinear(
            q_size * tp_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            prefix=f"{prefix}.wo_ud",
        )
        self.rel_logits_proj = nn.Parameter(
            torch.empty(self.d_rel, self.rel_extent), requires_grad=False
        )
        self.q_scale = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim), requires_grad=False
        )
        self.r_scale = nn.Parameter(
            torch.empty(self.num_heads, self.d_rel), requires_grad=False
        )
        for param in (self.q_scale, self.r_scale):
            set_weight_attrs(
                param,
                {
                    "weight_loader": lambda p, w: p.data.copy_(
                        w.narrow(0, tp_rank * p.shape[0], p.shape[0])
                    )
                },
            )

        vllm_config = get_current_vllm_config()
        kv_dtype = kv_cache_dtype_str_to_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.model_config
        )

        self.conv_state = conv_state
        self.conv_states = (conv_state, *pass_conv_states)
        self.mla_d_c = 0 if is_local else int(getattr(config, "mla_d_c", 0) or 0)
        ckv = getattr(config, "kv_compression", None)
        self.mla_packed_int4 = (
            self.mla_d_c == 512
            and isinstance(ckv, dict)
            and "int4" in str(ckv.get("kv_quant_mode", ""))
        )
        self.mla_fp8_visits: set[int] = set(getattr(config, "mla_fp8_visits", ()) or ())
        self.mla_r1024_visits: set[int] = set(getattr(config, "mla_r1024_visits", ()) or ())
        self.cache_latent_width = (
            MLA_INT4_STRIDE_BYTES // kv_dtype.itemsize
            if self.mla_packed_int4
            else self.mla_d_c
        )

        _m_lid_init = re.search(r"layers\.(\d+)\.attn$", prefix)
        self._mla_layer_id = int(_m_lid_init.group(1)) if _m_lid_init else -1
        self.unroll_qo = (
            (not is_local)
            and len(self.conv_states) > 1
            and self._mla_layer_id in set(getattr(config, "unroll_qo_layers", ()) or ())
        )
        self.pass_wq_du: nn.ParameterList | None = None
        self.pass_wo_ud: nn.ParameterList | None = None
        self._pass_qside_w: list[torch.Tensor] = []
        self._pass_qside_w8: list[W8Linear] = []
        self._pass_wo_w8: list[W8Linear] = []
        if self.unroll_qo:
            assert tp_size == 1, "Per-Pass Q/O unroll overlay expects TP=1"
            self.pass_wq_du = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.empty(q_size, config.hidden_size, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    for _ in range(len(self.conv_states) - 1)
                ]
            )
            self.pass_wo_ud = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.empty(config.hidden_size, q_size, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    for _ in range(len(self.conv_states) - 1)
                ]
            )

        self.mla_fp8_hi_caches: nn.ModuleDict = nn.ModuleDict()
        if self.mla_d_c > 0:
            assert tp_size == 1, "Compressed KV attention expects TP=1"
            num_passes = len(self.conv_states)
            kv_flat = 2 * kv_size
            self.mla_pass_d_c = [
                (1024 if self._mla_visit_idx(p) in self.mla_r1024_visits else self.mla_d_c)
                for p in range(num_passes)
            ]
            self.mla_w_dkv = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.empty(self.mla_pass_d_c[p], kv_flat, dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    for p in range(num_passes)
                ]
            )
            self.mla_w_ukv = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.empty(kv_flat, self.mla_pass_d_c[p], dtype=torch.bfloat16),
                        requires_grad=False,
                    )
                    for p in range(num_passes)
                ]
            )
            self.mla_w_uk: list[torch.Tensor] = []
            self.mla_w_uv: list[torch.Tensor] = []
            self.is_mla_scale_owner = self.mla_packed_int4 and bool(
                re.search(r"(?:^|\.)layers\.5\.attn$", prefix)
            )
            self.mla_scale_prefix = (
                re.sub(r"layers\.\d+\.attn$", "layers.5.attn", prefix)
                if self.mla_packed_int4
                else ""
            )
            self._mla_scale_mod: Inkling2AttentionPassCache | None = None
            if self.is_mla_scale_owner:
                self.mla_scale_cache = Inkling2AttentionPassCache(
                    f"{prefix}.mla_scales",
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    None,
                    mla_d_c=self.cache_latent_width,
                )
            dual_half_visits = self.mla_fp8_visits | self.mla_r1024_visits
            if self.mla_packed_int4 and dual_half_visits:
                for p in range(num_passes):
                    v_id = self._mla_visit_idx(p)
                    if v_id in dual_half_visits:
                        hi_pref = f"{prefix}.fp8hi" if p == 0 else f"{prefix}.pass{p}.fp8hi"
                        self.mla_fp8_hi_caches[str(p)] = Inkling2AttentionPassCache(
                            hi_pref,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            None,
                            mla_d_c=self.cache_latent_width,
                        )

        self.pass_caches = nn.ModuleList(
            Inkling2AttentionPassCache(
                f"{prefix}.pass{p}",
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.sliding_window if is_local else None,
                mla_d_c=0 if is_local else self.cache_latent_width,
            )
            for p in range(1, 1 if config.loop_share_cache else len(self.conv_states))
        )
        self.k_sconv, self.v_sconv = (
            Inkling2ShortConv(
                kv_size,
                config.sconv_kernel_size,
                conv_state,
                stream,
                dynamic_input_size=None if is_local else config.hidden_size,
                num_heads=self.num_kv_heads,
            )
            for stream in (K_STREAM, V_STREAM)
        )

        self.max_decode_query_len = max_decode_query_len(vllm_config)
        cache_dtype = vllm_config.cache_config.cache_dtype
        supported: tuple[str, ...] = ("auto", "bfloat16")
        if use_sm12x_path():
            supported += ("float16", "fp8", "fp8_e4m3")
        if cache_dtype not in supported:
            raise ValueError(f"Inkling2 KV cache dtype must be one of {supported}")
        self.fp8_kv = cache_dtype in ("fp8", "fp8_e4m3")
        if cache_dtype == "float16" and vllm_config.speculative_config is not None:
            raise ValueError("Inkling2 FP16 KV requires speculative decoding disabled")
        self.kv_cache = torch.tensor([])
        self.w8: dict[str, W8Linear] | None = None
        forward_context = vllm_config.compilation_config.static_forward_context
        self._static_forward_context = forward_context
        if prefix in forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        forward_context[prefix] = self
        if vllm_config.kernel_config.enable_jit_warmup and use_sm100_kernels():
            _INKLING2_FA4_REL_ATTENTION_KERNEL.register_warmup()

    def process_weights_after_loading(self) -> None:
        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)
        use_w8 = False
        self._pass_qside_w = []
        self._pass_qside_w8 = []
        self._pass_wo_w8 = []
        if self.unroll_qo and self.pass_wq_du is not None:
            q_size = self.split_sizes[0]
            q_side = sum(self.split_sizes[:4])
            q_side_end = sum(self.q_side_splits)
            if use_w8:
                tail_w8 = self.qkvr.weight.data[q_size:q_side]
                self._pass_qside_w8 = [
                    W8Linear(torch.cat([pw.data, tail_w8], dim=0).contiguous())
                    for pw in self.pass_wq_du
                ]
                assert self.pass_wo_ud is not None
                self._pass_wo_w8 = [W8Linear(pwo.data) for pwo in self.pass_wo_ud]
                for pw in self.pass_wq_du:
                    pw.data = pw.data.new_empty((0,))
                for pwo in self.pass_wo_ud:
                    pwo.data = pwo.data.new_empty((0,))
            else:
                tail = self.qkvr.weight.data[q_size:q_side_end]
                self._pass_qside_w = [
                    torch.cat([pw.data, tail], dim=0).contiguous()
                    for pw in self.pass_wq_du
                ]

        self.w8 = None
        if use_w8:
            used = sum(self.split_sizes[:6])  # without alignment pad rows
            self.w8 = {
                "qkvr": W8Linear(self.qkvr.weight.data[:used]),
                "wo": W8Linear(self.wo_ud.weight.data),
            }
            for layer in (self.qkvr, self.wo_ud):
                layer.weight.data = layer.weight.data.new_empty((0,))

        if self.mla_d_c > 0:
            kv_size = self.num_kv_heads * self.head_dim
            self.mla_w_uk = []
            self.mla_w_uv = []
            for p_i, w_u in enumerate(self.mla_w_ukv):
                wu = w_u.data
                dc_p = self.mla_pass_d_c[p_i]
                self.mla_w_uk.append(
                    wu[:kv_size].view(self.num_kv_heads, self.head_dim, dc_p).contiguous()
                )
                self.mla_w_uv.append(
                    wu[kv_size:]
                    .view(self.num_kv_heads, self.head_dim, dc_p)
                    .transpose(1, 2)
                    .contiguous()
                )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2AttentionBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        return _kv_cache_layer_config(
            vllm_config,
            self.num_kv_heads,
            self.head_dim,
            self.sliding_window if self.is_local else None,
            mla_d_c=0 if self.is_local else self.cache_latent_width,
        )

    def _pass_cache(self, pass_idx: int) -> tuple[str, torch.Tensor]:
        if pass_idx == 0 or not self.pass_caches:
            return self.prefix, self.kv_cache
        cache = self.pass_caches[pass_idx - 1]
        return cache.prefix, cache.kv_cache

    def _project(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        pass_idx: int = 0,
    ) -> list[torch.Tensor]:
        if self.w8 is not None:
            return self._project_w8(x_q, x_k, x_v, pass_idx=pass_idx)
        weight = self.qkvr.weight
        if x_k is x_q and x_v is x_q and not (pass_idx > 0 and self.unroll_qo):
            projected = linear(x_q, weight)
            add_linear_lora(self.qkvr, projected, x_q, range(6))
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        if not (pass_idx > 0 and self.unroll_qo) and use_qkv_bmm(x_q, x_k, x_v, weight):
            projected = qkv_bmm(x_q, x_k, x_v, weight, q_side, k_end)
            splits = projected.split(self.split_sizes, dim=-1)
            add_linear_lora(self.qkvr, projected, x_q, range(4))
            add_linear_lora(self.qkvr, splits[4], x_k, [4])
            add_linear_lora(self.qkvr, splits[5], x_v, [5])
            return list(splits[:6])
        q_weight = (
            self._pass_qside_w[pass_idx - 1]
            if (pass_idx > 0 and self.unroll_qo)
            else weight[: sum(self.q_side_splits)]
        )
        projected = linear(x_q, q_weight)
        k = linear(x_k, weight[q_side:k_end])
        v = linear(x_v, weight[k_end : k_end + kv_size])
        add_linear_lora(self.qkvr, projected, x_q, range(4))
        add_linear_lora(self.qkvr, k, x_k, [4])
        add_linear_lora(self.qkvr, v, x_v, [5])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    def _project_w8(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        pass_idx: int = 0,
    ) -> list[torch.Tensor]:
        assert self.w8 is not None
        qkvr = self.w8["qkvr"]
        q_side, kv = sum(self.split_sizes[:4]), self.split_sizes[4]
        if pass_idx > 0 and self.unroll_qo and self._pass_qside_w8:
            projected = self._pass_qside_w8[pass_idx - 1](x_q)
            k, v = qkvr.multi(
                [x_k, x_v],
                [(q_side, q_side + kv), (q_side + kv, q_side + 2 * kv)],
            )
            return [*projected.split(self.split_sizes[:4], dim=-1), k, v]
        if x_k is x_q and x_v is x_q:
            return list(qkvr(x_q).split(self.split_sizes[:6], dim=-1))
        projected, k, v = qkvr.multi(
            [x_q, x_k, x_v],
            [(0, q_side), (q_side, q_side + kv), (q_side + kv, q_side + 2 * kv)],
        )
        return [*projected.split(self.split_sizes[:4], dim=-1), k, v]

    def _split_kv_cache(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fp8_kv:
            kv_cache = kv_cache.view(torch.uint8 if is_sm8x() else torch.float8_e4m3fn)
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        return (
            canonicalize_singleton_dim_strides(key_cache),
            canonicalize_singleton_dim_strides(value_cache),
        )

    def forward(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        if self.is_local and x_k is None:
            x_k = x_v = x_q
        assert x_k is not None and x_v is not None
        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v, pass_idx=pass_idx)
        output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
        self._attention(
            positions,
            q,
            r,
            gate,
            sinks,
            k,
            v,
            self.k_sconv.dynamic_taps(x_k),
            self.v_sconv.dynamic_taps(x_v),
            tau,
            output,
            pass_idx,
        )
        if self.w8 is not None:
            if pass_idx > 0 and self.unroll_qo and self._pass_wo_w8:
                return self._pass_wo_w8[pass_idx - 1](output, out)
            return self.w8["wo"](output, out)
        wo_weight = (
            self.pass_wo_ud[pass_idx - 1]
            if (pass_idx > 0 and self.unroll_qo and self.pass_wo_ud is not None)
            else self.wo_ud.weight
        )
        out = linear(output, wo_weight, out)
        add_linear_lora(self.wo_ud, out, output)
        return out

    @eager_break_during_capture
    def _attention(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_dynamic: torch.Tensor | None,
        v_dynamic: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        pass_idx: int = 0,
    ) -> None:
        if self.mla_packed_int4:
            self._mla_int4_attention(
                positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output, pass_idx
            )
            return
        if self.mla_d_c > 0:
            self._mla_attention(
                positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output, pass_idx
            )
            return
        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        attn_metadata = get_forward_context().attn_metadata
        layer_name, kv_cache = self._pass_cache(pass_idx)
        conv_state = self.conv_states[pass_idx]
        md = None
        if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
            md = cast(Inkling2AttentionMetadata, attn_metadata[layer_name])
        num_decodes, num_decode_tokens, decode_splits = 0, 0, 0
        if md is not None:
            num_decodes, num_decode_tokens, decode_splits = self._plan_decode(
                md, num_tokens
            )
        clipped_q = q.new_empty(q.shape)
        rel_logits = q.new_empty(
            (num_tokens + 128, self.num_heads, self.rel_extent + 256)
        )
        if md is not None:
            key_cache, value_cache = self._split_kv_cache(kv_cache)
            conv_md = conv_metadata(conv_state)
            assert conv_md is not None
            attention_prologue(
                q,
                r.view(num_tokens, self.num_heads, self.d_rel),
                k,
                v,
                self.q_scale,
                self.r_scale,
                tau,
                self.rel_proj_shifted,
                self.k_sconv.conv_weight,
                self.v_sconv.conv_weight,
                k_dynamic,
                v_dynamic,
                conv_state.kv_cache,
                positions,
                conv_md.block_table,
                conv_md.seq_idx,
                conv_md.slot_mapping,
                conv_md.query_start,
                key_cache,
                value_cache,
                md.slot_mapping,
                clipped_q,
                rel_logits,
                md.query_start_loc,
                md.seq_lens,
                clip_threshold=self.qk_clip,
                rel_threshold=self.rel_clip,
                norm_eps=self.eps,
            )
        if decode_splits:
            assert md is not None
            self._decode_attention(
                md,
                kv_cache,
                clipped_q[:num_decode_tokens],
                rel_logits,
                gate[:num_decode_tokens],
                sinks[:num_decode_tokens],
                output[:num_decode_tokens],
                decode_splits,
                num_decodes,
            )
        if num_decode_tokens < num_tokens:
            out = q.new_empty(
                (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                dtype=torch.float32,
            )
            lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
            if md is not None:
                if use_sm100_kernels():
                    num_splits, use_scheduler = plan_attention(
                        md.query_lens_cpu[num_decodes:],
                        md.seq_lens_cpu[num_decodes:],
                        num_heads=self.num_heads,
                        num_kv_heads=self.num_kv_heads,
                        window=self.sliding_window if self.is_local else 0,
                    )
                else:
                    num_splits, use_scheduler = 1, False
                self._fa4_attention(
                    md,
                    kv_cache,
                    clipped_q[num_decode_tokens:],
                    rel_logits[num_decode_tokens:],
                    out,
                    lse,
                    num_splits,
                    use_scheduler,
                    num_decodes,
                )
            else:
                out.zero_()
                lse.zero_()
            gate_sink(
                out,
                gate[num_decode_tokens:],
                lse.t(),
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
            )

    def _resolve_mla_scale_cache(self) -> torch.Tensor:
        if self._mla_scale_mod is None:
            self._mla_scale_mod = cast(
                Inkling2AttentionPassCache,
                self._static_forward_context[f"{self.mla_scale_prefix}.mla_scales"],
            )
        c = self._mla_scale_mod.kv_cache
        return c[:, 0, :, :] if c.shape[1] == 1 else c[:, :, 0, :]

    def _mla_visit_idx(self, pass_idx: int) -> int:
        _vmap = {
            (5, 0): 0,
            (11, 0): 1,
            (17, 0): 2,
            (11, 1): 3,
            (17, 1): 4,
            (11, 2): 5,
            (17, 2): 6,
            (23, 0): 7,
        }
        return _vmap[(self._mla_layer_id, pass_idx)]

    def _mla_int4_attention(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_dynamic: torch.Tensor | None,
        v_dynamic: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        pass_idx: int = 0,
    ) -> None:
        """Packed latent KV attention path."""
        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        attn_metadata = get_forward_context().attn_metadata
        layer_name, kv_cache = self._pass_cache(pass_idx)
        conv_state = self.conv_states[pass_idx]
        md = None
        if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
            md = cast(Inkling2AttentionMetadata, attn_metadata[layer_name])
        num_decodes, num_decode_tokens, decode_splits = 0, 0, 0
        if md is not None:
            num_decodes, num_decode_tokens, decode_splits = self._plan_decode(
                md, num_tokens
            )
        clipped_q = q.new_empty(q.shape)
        rel_logits = q.new_empty(
            (num_tokens + 128, self.num_heads, self.rel_extent + 256)
        )
        mla_cache = None
        mla_fp8_hi = None
        mla_scales = None
        visit_idx = self._mla_visit_idx(pass_idx)
        use_r1024 = visit_idx in self.mla_r1024_visits
        use_fp8_g64 = (not use_r1024) and (visit_idx in self.mla_fp8_visits)
        if md is not None:
            conv_md = conv_metadata(conv_state)
            assert conv_md is not None
            mla_cache = (
                kv_cache[:, 0, :, :] if kv_cache.shape[1] == 1 else kv_cache[:, :, 0, :]
            )
            mla_scales = self._resolve_mla_scale_cache()
            if use_r1024 or use_fp8_g64:
                c_hi = cast(
                    Inkling2AttentionPassCache, self.mla_fp8_hi_caches[str(pass_idx)]
                ).kv_cache
                mla_fp8_hi = c_hi[:, 0, :, :] if c_hi.shape[1] == 1 else c_hi[:, :, 0, :]
            kv_tmp = torch.empty(
                (num_tokens, 2, self.num_kv_heads, self.head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            k_tmp = kv_tmp[:, 0:1, :, :]
            v_tmp = kv_tmp[:, 1:2, :, :]
            tok_idx = torch.arange(
                num_tokens,
                dtype=md.slot_mapping.dtype,
                device=md.slot_mapping.device,
            )
            tmp_slots = torch.where(md.slot_mapping >= 0, tok_idx, -1)
            attention_prologue(
                q,
                r.view(num_tokens, self.num_heads, self.d_rel),
                k,
                v,
                self.q_scale,
                self.r_scale,
                tau,
                self.rel_proj_shifted,
                self.k_sconv.conv_weight,
                self.v_sconv.conv_weight,
                k_dynamic,
                v_dynamic,
                conv_state.kv_cache,
                positions,
                conv_md.block_table,
                conv_md.seq_idx,
                conv_md.slot_mapping,
                conv_md.query_start,
                k_tmp,
                v_tmp,
                tmp_slots,
                clipped_q,
                rel_logits,
                md.query_start_loc,
                md.seq_lens,
                clip_threshold=self.qk_clip,
                rel_threshold=self.rel_clip,
                norm_eps=self.eps,
            )
            n_act = md.num_actual_tokens
            if n_act > 0:
                kv_flat = kv_tmp[:n_act].view(n_act, -1)
                c_cur = torch.nn.functional.linear(kv_flat, self.mla_w_dkv[pass_idx])
                if use_r1024:
                    assert mla_fp8_hi is not None
                    mla_r1024_int4_write_cache(
                        c_cur, mla_cache, mla_fp8_hi, mla_scales, md.slot_mapping[:n_act], visit_idx
                    )
                elif use_fp8_g64:
                    assert mla_fp8_hi is not None
                    mla_fp8_g64_write_cache(
                        c_cur, mla_cache, mla_fp8_hi, mla_scales, md.slot_mapping[:n_act], visit_idx
                    )
                else:
                    mla_int4_write_cache(
                        c_cur, mla_cache, mla_scales, md.slot_mapping[:n_act], visit_idx
                    )
        if decode_splits:
            assert md is not None and mla_cache is not None and mla_scales is not None
            mixed = num_decodes < md.seq_lens.shape[0]
            dec_actual = md.num_decode_tokens if mixed else md.num_actual_tokens
            dec_max_q = (
                min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                if mixed
                else md.max_query_len
            )
            if use_r1024:
                assert mla_fp8_hi is not None
                mla_r1024_int4_absorbed_decode_attention(
                    clipped_q[:num_decode_tokens],
                    mla_cache,
                    mla_fp8_hi,
                    mla_scales,
                    visit_idx,
                    self.mla_w_uk[pass_idx],
                    self.mla_w_uv[pass_idx],
                    rel_logits,
                    gate[:num_decode_tokens],
                    sinks[:num_decode_tokens],
                    output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes],
                    cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=dec_max_q,
                    num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling,
                )
            elif use_fp8_g64:
                assert mla_fp8_hi is not None
                mla_fp8_g64_absorbed_decode_attention(
                    clipped_q[:num_decode_tokens],
                    mla_cache,
                    mla_fp8_hi,
                    mla_scales,
                    visit_idx,
                    self.mla_w_uk[pass_idx],
                    self.mla_w_uv[pass_idx],
                    rel_logits,
                    gate[:num_decode_tokens],
                    sinks[:num_decode_tokens],
                    output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes],
                    cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=dec_max_q,
                    num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling,
                )
            else:
                mla_int4_absorbed_decode_attention(
                    clipped_q[:num_decode_tokens],
                    mla_cache,
                    mla_scales,
                    visit_idx,
                    self.mla_w_uk[pass_idx],
                    self.mla_w_uv[pass_idx],
                    rel_logits,
                    gate[:num_decode_tokens],
                    sinks[:num_decode_tokens],
                    output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes],
                    cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=dec_max_q,
                    num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling,
                )
        if num_decode_tokens < num_tokens:
            out = q.new_empty(
                (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                dtype=torch.float32,
            )
            lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
            if md is not None and mla_cache is not None and mla_scales is not None:
                if use_r1024:
                    assert mla_fp8_hi is not None
                    mla_r1024_int4_prefill_chunked_attention(
                        clipped_q[num_decode_tokens:],
                        mla_cache,
                        mla_fp8_hi,
                        mla_scales,
                        visit_idx,
                        self.mla_w_ukv[pass_idx],
                        rel_logits[num_decode_tokens:],
                        out,
                        lse,
                        block_table=md.block_table[num_decodes:],
                        cache_seqlens=md.seq_lens[num_decodes:],
                        query_lens_cpu=md.query_lens_cpu[num_decodes:],
                        seq_lens_cpu=md.seq_lens_cpu[num_decodes:],
                        softmax_scale=self.scaling,
                    )
                elif use_fp8_g64:
                    assert mla_fp8_hi is not None
                    mla_fp8_g64_prefill_chunked_attention(
                        clipped_q[num_decode_tokens:],
                        mla_cache,
                        mla_fp8_hi,
                        mla_scales,
                        visit_idx,
                        self.mla_w_ukv[pass_idx],
                        rel_logits[num_decode_tokens:],
                        out,
                        lse,
                        block_table=md.block_table[num_decodes:],
                        cache_seqlens=md.seq_lens[num_decodes:],
                        query_lens_cpu=md.query_lens_cpu[num_decodes:],
                        seq_lens_cpu=md.seq_lens_cpu[num_decodes:],
                        softmax_scale=self.scaling,
                    )
                else:
                    mla_int4_prefill_chunked_attention(
                        clipped_q[num_decode_tokens:],
                        mla_cache,
                        mla_scales,
                        visit_idx,
                        self.mla_w_ukv[pass_idx],
                        rel_logits[num_decode_tokens:],
                        out,
                        lse,
                        block_table=md.block_table[num_decodes:],
                        cache_seqlens=md.seq_lens[num_decodes:],
                        query_lens_cpu=md.query_lens_cpu[num_decodes:],
                        seq_lens_cpu=md.seq_lens_cpu[num_decodes:],
                        softmax_scale=self.scaling,
                    )
            else:
                out.zero_()
                lse.zero_()
            gate_sink(
                out,
                gate[num_decode_tokens:],
                lse.t(),
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
            )

    def _mla_attention(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_dynamic: torch.Tensor | None,
        v_dynamic: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        pass_idx: int = 0,
    ) -> None:
        """Backward-compatible 4x Pure-MLA (d_c=512 FP8) SM86 path."""
        num_tokens = q.shape[0]
        q = q.view(num_tokens, self.num_heads, self.head_dim)
        attn_metadata = get_forward_context().attn_metadata
        layer_name, kv_cache = self._pass_cache(pass_idx)
        conv_state = self.conv_states[pass_idx]
        md = None
        if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
            md = cast(Inkling2AttentionMetadata, attn_metadata[layer_name])
        num_decodes, num_decode_tokens, decode_splits = 0, 0, 0
        if md is not None:
            num_decodes, num_decode_tokens, decode_splits = self._plan_decode(
                md, num_tokens
            )
        clipped_q = q.new_empty(q.shape)
        rel_logits = q.new_empty(
            (num_tokens + 128, self.num_heads, self.rel_extent + 256)
        )
        latent_cache = None
        if md is not None:
            conv_md = conv_metadata(conv_state)
            assert conv_md is not None
            raw_cache = (
                kv_cache.view(torch.uint8 if is_sm8x() else torch.float8_e4m3fn)
                if self.fp8_kv
                else kv_cache
            )
            latent_cache = (
                raw_cache[:, 0, :, :]
                if raw_cache.shape[1] == 1
                else raw_cache[:, :, 0, :]
            )
            kv_tmp = torch.empty(
                (num_tokens, 2, self.num_kv_heads, self.head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            k_tmp = kv_tmp[:, 0:1, :, :]
            v_tmp = kv_tmp[:, 1:2, :, :]
            tok_idx = torch.arange(
                num_tokens,
                dtype=md.slot_mapping.dtype,
                device=md.slot_mapping.device,
            )
            tmp_slots = torch.where(md.slot_mapping >= 0, tok_idx, -1)
            attention_prologue(
                q,
                r.view(num_tokens, self.num_heads, self.d_rel),
                k,
                v,
                self.q_scale,
                self.r_scale,
                tau,
                self.rel_proj_shifted,
                self.k_sconv.conv_weight,
                self.v_sconv.conv_weight,
                k_dynamic,
                v_dynamic,
                conv_state.kv_cache,
                positions,
                conv_md.block_table,
                conv_md.seq_idx,
                conv_md.slot_mapping,
                conv_md.query_start,
                k_tmp,
                v_tmp,
                tmp_slots,
                clipped_q,
                rel_logits,
                md.query_start_loc,
                md.seq_lens,
                clip_threshold=self.qk_clip,
                rel_threshold=self.rel_clip,
                norm_eps=self.eps,
            )
            n_act = md.num_actual_tokens
            if n_act > 0:
                kv_flat = kv_tmp[:n_act].view(n_act, -1)
                c_kv = torch.nn.functional.linear(kv_flat, self.mla_w_dkv[pass_idx])
                mla_write_latent_cache(c_kv, latent_cache, md.slot_mapping[:n_act])
        if decode_splits:
            assert md is not None and latent_cache is not None
            mixed = num_decodes < md.seq_lens.shape[0]
            dec_actual = md.num_decode_tokens if mixed else md.num_actual_tokens
            dec_max_q = (
                min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                if mixed
                else md.max_query_len
            )
            mla_absorbed_decode_attention(
                clipped_q[:num_decode_tokens],
                latent_cache,
                self.mla_w_uk[pass_idx],
                self.mla_w_uv[pass_idx],
                rel_logits,
                gate[:num_decode_tokens],
                sinks[:num_decode_tokens],
                output[:num_decode_tokens],
                block_table=md.block_table[:num_decodes],
                cache_seqlens=md.seq_lens[:num_decodes],
                cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                max_query_len=dec_max_q,
                num_actual_tokens=dec_actual,
                softmax_scale=self.scaling,
            )
        if num_decode_tokens < num_tokens:
            out = q.new_empty(
                (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                dtype=torch.float32,
            )
            lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
            if md is not None and latent_cache is not None:
                mla_prefill_chunked_attention(
                    clipped_q[num_decode_tokens:],
                    latent_cache,
                    self.mla_w_ukv[pass_idx],
                    rel_logits[num_decode_tokens:],
                    out,
                    lse,
                    block_table=md.block_table[num_decodes:],
                    cache_seqlens=md.seq_lens[num_decodes:],
                    query_lens_cpu=md.query_lens_cpu[num_decodes:],
                    seq_lens_cpu=md.seq_lens_cpu[num_decodes:],
                    softmax_scale=self.scaling,
                    w_uk=self.mla_w_uk[pass_idx],
                )
            else:
                out.zero_()
                lse.zero_()
            gate_sink(
                out,
                gate[num_decode_tokens:],
                lse.t(),
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
            )

    def _plan_decode(
        self, md: FlashAttentionMetadata, num_tokens: int
    ) -> tuple[int, int, int]:
        num_reqs = md.seq_lens.shape[0]
        plan = partial(
            plan_decode_attention,
            self.is_local,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            rel_extent=self.rel_extent,
        )
        num_splits = plan(num_reqs=num_reqs, max_query_len=md.max_query_len)
        if num_splits:
            return num_reqs, num_tokens, num_splits
        num_decodes, num_decode_tokens = md.num_decode_reqs, md.num_decode_tokens
        if not 0 < num_decodes < num_reqs:
            return 0, 0, 0
        max_query_len = min(
            self.max_decode_query_len, num_decode_tokens - num_decodes + 1
        )
        num_splits = plan(num_reqs=num_decodes, max_query_len=max_query_len)
        if not num_splits:
            return 0, 0, 0
        return num_decodes, num_decode_tokens, num_splits

    def _decode_attention(
        self,
        md: FlashAttentionMetadata,
        kv_cache: torch.Tensor,
        q: torch.Tensor,
        rel_logits: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        output: torch.Tensor,
        num_splits: int,
        num_reqs: int,
    ) -> None:
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        mixed = num_reqs < md.seq_lens.shape[0]
        num_tokens = md.num_decode_tokens if mixed else md.num_actual_tokens
        max_query_len = md.max_query_len
        if mixed:
            max_query_len = min(self.max_decode_query_len, num_tokens - num_reqs + 1)
        rel_decode_attention(
            q,
            key_cache,
            value_cache,
            rel_logits,
            gate,
            sinks,
            output,
            block_table=md.block_table[:num_reqs],
            cache_seqlens=md.seq_lens[:num_reqs],
            cu_seqlens_q=md.query_start_loc[: num_reqs + 1],
            max_query_len=max_query_len,
            num_actual_tokens=num_tokens,
            softmax_scale=self.scaling,
            is_local=self.is_local,
            num_splits=num_splits,
        )

    def _fa4_attention(
        self,
        md: FlashAttentionMetadata,
        kv_cache: torch.Tensor,
        q: torch.Tensor,
        rel_logits: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        num_splits: int,
        use_scheduler: bool,
        num_decodes: int,
    ) -> None:
        num_decode_tokens = md.num_decode_tokens if num_decodes else 0
        nt = md.num_actual_tokens - num_decode_tokens
        cu_seqlens_q = md.query_start_loc[num_decodes:]
        if num_decodes:
            cu_seqlens_q = cu_seqlens_q - num_decode_tokens
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        if not use_sm100_kernels():
            rel_attention(
                q[:nt],
                key_cache,
                value_cache,
                out,
                lse,
                rel_logits,
                block_table=md.block_table[num_decodes:],
                cache_seqlens=md.seq_lens[num_decodes:],
                cu_seqlens_q=cu_seqlens_q,
                max_query_len=md.max_query_len,
                softmax_scale=self.scaling,
                window=self.sliding_window if self.is_local else 0,
                num_splits=1,
                mode=MODE_OUT_LSE,
            )
            out[nt:].zero_()
            lse[:, nt:].zero_()
            return
        _INKLING2_FA4_REL_ATTENTION_KERNEL(
            q[:nt],
            key_cache,
            value_cache,
            block_table=md.block_table[num_decodes:],
            cache_seqlens=md.seq_lens[num_decodes:],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=bucket_max_seqlen_q(md.max_query_len),
            softmax_scale=self.scaling,
            window_size=self.window_size,
            sheared_bias=rel_logits[: nt + 128],
            num_splits=num_splits,
            use_scheduler=use_scheduler,
            out=out[:nt],
            lse=lse[:, :nt],
        )
        out[nt:].zero_()
        lse[:, nt:].zero_()
