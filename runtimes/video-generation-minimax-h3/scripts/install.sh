#!/usr/bin/env bash
# Install the MiniMax-H3 video generation runtime into its own dedicated CUDA venv.

set -euo pipefail

RUNTIME_NAME="video-generation-minimax-h3"

RUNTIME_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.12"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.13"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
# comfy-kitchen's prebuilt CUDA kernels link against the CUDA 13 runtime; on older torch CUDA
# builds the Comfy-Org quantized tiers fall back to its eager/triton backends.
RUNTIME_DEFAULT_CUDA_TAG="cu130"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu130)

RUNTIME_LAUNCHERS=(
  generate generate
  server server
  doctor doctor
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
  loras loras
)

# diffusers MiniMax-H3 / Pika H3 Flex modular pipelines, comfy-kitchen quantized tiers, torchao
# for locally built tiers and PEFT adapters. torchao ships compiled ops built against one torch
# minor; keep this pair in step with the torchao pin in pyproject.toml (0.18.x <-> torch 2.13).
MINIMAX_H3_TORCH_VERSION="2.13.0"
MINIMAX_H3_TORCHVISION_VERSION="0.28.0"

runtime_validate_host() {
  [[ "$(uname -s)" == "Linux" ]] || {
    echo "cuda profile requires Linux" >&2
    return 64
  }
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "torch==${MINIMAX_H3_TORCH_VERSION}" "torchvision==${MINIMAX_H3_TORCHVISION_VERSION}" || return $?
  installer_venv_pip install "${PACKAGE_ROOT}[inference]" \
    "torch==${MINIMAX_H3_TORCH_VERSION}" "torchvision==${MINIMAX_H3_TORCHVISION_VERSION}" || return $?
}

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/MiniMaxAI/MiniMax-H3","pinned_base_revision":"42ed227ee7df40d41602854ae760620d6eb651fe"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned"
  echo "add a Turbo adapter:         ${BIN_DIR}/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned --turbo-steps 4"
}

source "$(dirname "$0")/install-common.sh"
installer_main "$@"
