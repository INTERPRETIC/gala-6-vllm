#!/usr/bin/env bash
# Install or restore Gala-6 vLLM compatibility patches for RTX 5090 (SM120) or RTX 3090 (SM86).
#
# Usage:
#   bash apply_patches.sh rtx5090 [install|--restore]
#   bash apply_patches.sh rtx3090 [install|--restore]

set -euo pipefail

USAGE="Usage: bash apply_patches.sh <rtx5090|rtx3090> [install|--restore]"

if [[ $# -lt 1 ]]; then
  echo "${USAGE}" >&2
  exit 1
fi

ARCH="$1"
ACTION="${2:-install}"
if [[ "${ACTION}" != "install" && "${ACTION}" != "--restore" ]]; then
  echo "[ERROR] Unknown action '${ACTION}'." >&2
  echo "${USAGE}" >&2
  exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patches/${ARCH}"

if [[ ! -d "${PATCH_DIR}" ]]; then
  echo "[ERROR] Unsupported target '${ARCH}'. Expected 'rtx5090' or 'rtx3090'." >&2
  exit 1
fi

VLLM_ROOT="${VLLM_ROOT:-$(python3 -c 'import vllm, pathlib; print(pathlib.Path(vllm.__file__).resolve().parent)')}"
INK2_DIR="${VLLM_ROOT}/models/inkling2"
SCONV_TARGET="${VLLM_ROOT}/models/inkling/nvidia/sconv_swa_attn.py"
BACKUP_DIR="${BACKUP_DIR:-${INK2_DIR}/.backup_gala6_${ARCH}}"

if [[ "${ARCH}" == "rtx5090" ]]; then
  REPLACE_REL=(
    configs.py
    speculator_config.py
    nvidia/model.py
    nvidia/attention.py
    nvidia/ops/attention_sm90.py
    nvidia/dspark.py
  )
  EXTRA_OPS=(mla_int4_sm120.py)
elif [[ "${ARCH}" == "rtx3090" ]]; then
  REPLACE_REL=(
    configs.py
    nvidia/model.py
    nvidia/attention.py
    nvidia/ops/attention_sm90.py
    nvidia/dspark.py
  )
  EXTRA_OPS=(linear_w8.py mla_attention_sm86.py mla_int4_sm86.py)
else
  echo "[ERROR] Unsupported target '${ARCH}'." >&2
  exit 1
fi

if [[ "${ACTION}" == "--restore" ]]; then
  echo "[gala-6-vllm] Restoring original vLLM files (${ARCH}) from ${BACKUP_DIR}..."
  for rel in "${REPLACE_REL[@]}"; do
    if [[ -f "${BACKUP_DIR}/${rel}" ]]; then
      cp -a "${BACKUP_DIR}/${rel}" "${INK2_DIR}/${rel}"
      echo "  restored ${rel}"
    fi
  done
  if [[ -f "${BACKUP_DIR}/sconv_swa_attn.py" ]]; then
    cp -a "${BACKUP_DIR}/sconv_swa_attn.py" "${SCONV_TARGET}"
    echo "  restored inkling/nvidia/sconv_swa_attn.py"
  fi
  for op in "${EXTRA_OPS[@]}"; do
    if [[ -f "${BACKUP_DIR}/nvidia/ops/${op}" ]]; then
      cp -a "${BACKUP_DIR}/nvidia/ops/${op}" "${INK2_DIR}/nvidia/ops/${op}"
      echo "  restored nvidia/ops/${op}"
    else
      rm -f "${INK2_DIR}/nvidia/ops/${op}"
    fi
  done
  echo "[gala-6-vllm] Restore complete."
  exit 0
fi

echo "[gala-6-vllm] Installing ${ARCH} patches into ${VLLM_ROOT}..."
mkdir -p "${BACKUP_DIR}/nvidia/ops"

for rel in "${REPLACE_REL[@]}"; do
  if [[ -f "${INK2_DIR}/${rel}" && ! -f "${BACKUP_DIR}/${rel}" ]]; then
    cp -a "${INK2_DIR}/${rel}" "${BACKUP_DIR}/${rel}"
  fi
done
if [[ -f "${SCONV_TARGET}" && ! -f "${BACKUP_DIR}/sconv_swa_attn.py" ]]; then
  cp -a "${SCONV_TARGET}" "${BACKUP_DIR}/sconv_swa_attn.py"
fi
for op in "${EXTRA_OPS[@]}"; do
  if [[ -f "${INK2_DIR}/nvidia/ops/${op}" && ! -f "${BACKUP_DIR}/nvidia/ops/${op}" ]]; then
    cp -a "${INK2_DIR}/nvidia/ops/${op}" "${BACKUP_DIR}/nvidia/ops/${op}"
  fi
done

cp "${PATCH_DIR}/configs.py"         "${INK2_DIR}/configs.py"
cp "${PATCH_DIR}/model.py"           "${INK2_DIR}/nvidia/model.py"
cp "${PATCH_DIR}/attention.py"       "${INK2_DIR}/nvidia/attention.py"
cp "${PATCH_DIR}/attention_sm90.py"  "${INK2_DIR}/nvidia/ops/attention_sm90.py"
cp "${PATCH_DIR}/dspark.py"          "${INK2_DIR}/nvidia/dspark.py"
cp "${PATCH_DIR}/sconv_swa_attn.py"  "${SCONV_TARGET}"

COMPILE_LIST=(
  "${INK2_DIR}/configs.py"
  "${INK2_DIR}/nvidia/model.py"
  "${INK2_DIR}/nvidia/attention.py"
  "${INK2_DIR}/nvidia/ops/attention_sm90.py"
  "${INK2_DIR}/nvidia/dspark.py"
  "${SCONV_TARGET}"
)

if [[ "${ARCH}" == "rtx5090" ]]; then
  cp "${PATCH_DIR}/speculator_config.py" "${INK2_DIR}/speculator_config.py"
  COMPILE_LIST+=("${INK2_DIR}/speculator_config.py")
fi

for op in "${EXTRA_OPS[@]}"; do
  cp "${PATCH_DIR}/${op}" "${INK2_DIR}/nvidia/ops/${op}"
  COMPILE_LIST+=("${INK2_DIR}/nvidia/ops/${op}")
done

python3 -m py_compile "${COMPILE_LIST[@]}"
echo "[gala-6-vllm] Installed ${#COMPILE_LIST[@]} patches for ${ARCH} successfully."
