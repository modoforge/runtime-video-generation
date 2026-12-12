#!/usr/bin/env bash

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/MiniMaxAI/MiniMax-H3","pinned_base_revision":"42ed227ee7df40d41602854ae760620d6eb651fe"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned"
  echo "add a Turbo adapter:         ${BIN_DIR}/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned --sampler-preset lightx2v-turbo-4step"
}
