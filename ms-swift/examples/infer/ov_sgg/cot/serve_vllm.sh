#!/usr/bin/env bash
# One vLLM OpenAI server per GPU in VLLM_GPUS (default: GPU 0 only).
# Leave the other GPUs for Stage3. VLLM_GPUS=all starts one server on every visible GPU.
# Printed lines are the Stage2 base URLs. Port is FIRST_PORT + GPU id (GPU 0 -> 8991).
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to a Qwen3-VL-Instruct checkpoint}"
: "${MODEL_NAME:=Qwen3-VL-4B-Instruct}"
: "${FIRST_PORT:=8991}"
: "${TP_SIZE:=1}"
: "${VLLM_GPUS:=0}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required" >&2
  exit 1
fi

GPU_IDS=()
if [[ "$VLLM_GPUS" == "all" ]]; then
  GPU_COUNT="$(nvidia-smi -L | wc -l)"
  for ((i = 0; i < GPU_COUNT; i++)); do
    GPU_IDS+=("$i")
  done
else
  IFS=',' read -ra GPU_IDS <<< "$VLLM_GPUS"
fi

if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPUs in VLLM_GPUS=$VLLM_GPUS" >&2
  exit 1
fi

for id in "${GPU_IDS[@]}"; do
  id="${id// /}"
  if [[ ! "$id" =~ ^[0-9]+$ ]]; then
    echo "Bad GPU id: $id" >&2
    exit 1
  fi
  PORT="$((FIRST_PORT + id))"
  CUDA_VISIBLE_DEVICES="$id" python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --tensor-parallel-size "$TP_SIZE" \
    --port "$PORT" \
    --trust-remote-code &
  echo "http://127.0.0.1:${PORT}/v1"
done
wait
