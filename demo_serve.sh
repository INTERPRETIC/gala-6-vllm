#!/usr/bin/env bash
# Minimal demo launcher for running Gala-6 weights with vLLM on RTX 5090 or RTX 3090.
#
# Usage (direct inside container / Python environment):
#   GPU=rtx5090 MODEL_DIR=/path/to/model bash demo_serve.sh
#   GPU=rtx3090 MODEL_DIR=/path/to/model bash demo_serve.sh
#
# Usage (host Docker with read-only patch bind mounts, no image rebuild):
#   GPU=rtx5090 MODEL_DIR=/path/to/model bash demo_serve.sh --docker
#   GPU=rtx3090 VLLM_IMAGE=<your-hyperinkling-sm86-image> MODEL_DIR=/path/to/model bash demo_serve.sh --docker
#
# Optional parameters:
#   HOST=0.0.0.0  PORT=8000  SERVED_NAME=gala-6  MAX_MODEL_LEN=1048576
#   MAX_NUM_BATCHED_TOKENS=2048  MAX_NUM_SEQS=32 (rtx5090) or 16 (rtx3090)
#   ENABLE_SPEC=1 (set 0 to disable speculative decoding)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU="${GPU:-rtx5090}"
case "${GPU}" in
  5090|rtx5090) GPU="rtx5090"; DEFAULT_MAX_NUM_SEQS=32 ;;
  3090|rtx3090) GPU="rtx3090"; DEFAULT_MAX_NUM_SEQS=16 ;;
  *)
    echo "[ERROR] Unsupported GPU='${GPU}'. Set GPU=rtx5090 or GPU=rtx3090." >&2
    exit 1
    ;;
esac

MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR=/path/to/model}"
MODEL_DIR="$(realpath "${MODEL_DIR}")"
SERVED_NAME="${SERVED_NAME:-gala-6}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-${DEFAULT_MAX_NUM_SEQS}}"
ENABLE_SPEC="${ENABLE_SPEC:-1}"
if [[ "${GPU}" == "rtx5090" ]]; then
  VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}"
fi
PATCH_DIR="${SCRIPT_DIR}/patches/${GPU}"

VLLM_ARGS=(
  serve "${MODEL_DIR}"
  --served-model-name "${SERVED_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --kv-cache-dtype fp8
  --enable-prefix-caching
  --enable-auto-tool-choice
  --tool-call-parser inkling
  --reasoning-parser inkling
)

if [[ "${ENABLE_SPEC}" == "1" ]]; then
  VLLM_ARGS+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7}')
fi

if [[ "${1:-}" == "--docker" ]]; then
  shift
  if [[ "${GPU}" == "rtx3090" && -z "${VLLM_IMAGE:-}" ]]; then
    echo "[ERROR] GPU=rtx3090 needs the HyperInkling SM86 vLLM build (vLLM 0.34.0rc1, commit 53c1d650c);" \
      "the stock vllm/vllm-openai image will not work. Set VLLM_IMAGE to your HyperInkling SM86 image." >&2
    exit 1
  fi
  VLLM_SITE="${VLLM_SITE:-/usr/local/lib/python3.14/dist-packages/vllm}"
  MOUNTS=(
    -v "${MODEL_DIR}:${MODEL_DIR}:ro"
    -v "${PATCH_DIR}/configs.py:${VLLM_SITE}/models/inkling2/configs.py:ro"
    -v "${PATCH_DIR}/model.py:${VLLM_SITE}/models/inkling2/nvidia/model.py:ro"
    -v "${PATCH_DIR}/attention.py:${VLLM_SITE}/models/inkling2/nvidia/attention.py:ro"
    -v "${PATCH_DIR}/attention_sm90.py:${VLLM_SITE}/models/inkling2/nvidia/ops/attention_sm90.py:ro"
    -v "${PATCH_DIR}/dspark.py:${VLLM_SITE}/models/inkling2/nvidia/dspark.py:ro"
    -v "${PATCH_DIR}/sconv_swa_attn.py:${VLLM_SITE}/models/inkling/nvidia/sconv_swa_attn.py:ro"
  )
  if [[ "${GPU}" == "rtx5090" ]]; then
    MOUNTS+=(
      -v "${PATCH_DIR}/speculator_config.py:${VLLM_SITE}/models/inkling2/speculator_config.py:ro"
      -v "${PATCH_DIR}/mla_int4_sm120.py:${VLLM_SITE}/models/inkling2/nvidia/ops/mla_int4_sm120.py:ro"
    )
  else
    MOUNTS+=(
      -v "${PATCH_DIR}/linear_w8.py:${VLLM_SITE}/models/inkling2/nvidia/ops/linear_w8.py:ro"
      -v "${PATCH_DIR}/mla_attention_sm86.py:${VLLM_SITE}/models/inkling2/nvidia/ops/mla_attention_sm86.py:ro"
      -v "${PATCH_DIR}/mla_int4_sm86.py:${VLLM_SITE}/models/inkling2/nvidia/ops/mla_int4_sm86.py:ro"
    )
  fi

  # --entrypoint vllm: the vllm-openai image entrypoint is already "vllm serve", and
  # custom images may use another one, so always run "vllm serve <MODEL_DIR> ...".
  exec docker run --rm --gpus all --ipc=host --entrypoint vllm \
    -p "${PORT}:${PORT}" \
    "${MOUNTS[@]}" \
    "${VLLM_IMAGE}" \
    "${VLLM_ARGS[@]}" "$@"
fi

# Direct in-container / local Python environment mode
bash "${SCRIPT_DIR}/apply_patches.sh" "${GPU}"
exec vllm "${VLLM_ARGS[@]}" "$@"
