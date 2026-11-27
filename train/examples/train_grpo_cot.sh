#!/bin/bash
# Qwen3-VL GRPO: format + CoT diversity rewards for scene-graph reasoning.
#
# Run from the train repo root after activating torch / vllm / flash-attn.
#
# Required:
#   MODEL_PATH              Policy model dir (SFT Qwen3-VL-4B)
#   TRAIN_FILES             Training parquet
#   VAL_FILES               Validation parquet
#   EMBEDDING_MODEL_PATH    Qwen3-VL-Embedding dir for diversity reward
#
# Optional:
#   IMAGE_DIR               Root for relative image paths in parquet; empty if absolute paths
#   REWARD_LORA_CHECKPOINT  Reward embedding LoRA; empty = base only
#   DATASET                 Run name tag only (vg150, psg, ...)
#   N_GPUS_PER_NODE         Defaults to nvidia-smi GPU count
#   BASE_CHECKPOINT_PATH    Checkpoint root; default <repo>/checkpoints
#
# Data keys default to prompt_key=messages, answer_key=answer.
# Without answer column, the framework uses the assistant turn in messages.
#
# Example:
#   export MODEL_PATH=/path/to/qwen3-vl-4b-sft
#   export TRAIN_FILES=/path/to/train.parquet
#   export VAL_FILES=/path/to/val.parquet
#   export IMAGE_DIR=/path/to/images
#   export EMBEDDING_MODEL_PATH=/path/to/Qwen3-VL-Embedding-2B
#   export REWARD_LORA_CHECKPOINT=/path/to/reward_lora
#   export DATASET=psg
#   bash examples/train_grpo_cot.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${HF_MODEL_PATH:-}}"
TRAIN_FILES="${TRAIN_FILES:-}"
VAL_FILES="${VAL_FILES:-}"
IMAGE_DIR="${IMAGE_DIR:-}"
EMBEDDING_MODEL_PATH="${EMBEDDING_MODEL_PATH:-}"
REWARD_LORA_CHECKPOINT="${REWARD_LORA_CHECKPOINT:-}"
DATASET="${DATASET:-sgg}"

PROMPT_KEY="${PROMPT_KEY:-messages}"
ANSWER_KEY="${ANSWER_KEY:-answer}"

FORMAT_WEIGHT="${FORMAT_WEIGHT:-0.3}"
DIVERSITY_WEIGHT="${DIVERSITY_WEIGHT:-1.0}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
MARGIN="${MARGIN:-1.0}"
TEMPERATURE="${TEMPERATURE:-0.1}"
BASE_REWARD="${BASE_REWARD:-0.2}"
TARGET_REWARD="${TARGET_REWARD:-1.0}"
TARGET_X="${TARGET_X:-0.1}"
ALPHA="${ALPHA:-2.0}"
BETA="${BETA:-0.5}"
EXP_GROWTH_RATE="${EXP_GROWTH_RATE:-3.0}"
SCALE_FACTOR="${SCALE_FACTOR:-1.5}"
POOLING_TYPE="${POOLING_TYPE:-mean}"

ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-4}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2048}"
LEARNING_RATE="${LEARNING_RATE:-1.0e-6}"
KL_COEF="${KL_COEF:-0.01}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-100}"
VAL_FREQ="${VAL_FREQ:-3000}"

if [ -z "${N_GPUS_PER_NODE:-}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        N_GPUS_PER_NODE="$(nvidia-smi -L | wc -l | tr -d ' ')"
    else
        N_GPUS_PER_NODE=1
    fi
fi
if [ "${N_GPUS_PER_NODE}" -lt 1 ]; then
    N_GPUS_PER_NODE=1
fi
if [ -z "${REWARD_CUDA_VISIBLE_DEVICES:-}" ]; then
    REWARD_CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((N_GPUS_PER_NODE - 1)))"
fi
export REWARD_CUDA_VISIBLE_DEVICES

EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_vl_4b_grpo_diversity_${DATASET}_$(date +%Y%m%d_%H%M%S)}"
PROJECT_NAME="${PROJECT_NAME:-grpo_cot_diversity}"

missing=0
for name in MODEL_PATH TRAIN_FILES VAL_FILES EMBEDDING_MODEL_PATH; do
    if [ -z "${!name}" ]; then
        echo "Missing env var: ${name}"
        missing=1
    fi
done
if [ "${missing}" -ne 0 ]; then
    echo "See header comments for usage."
    exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
    echo "Model dir not found: ${MODEL_PATH}"
    exit 1
fi
if [ ! -f "${TRAIN_FILES}" ]; then
    echo "Train file not found: ${TRAIN_FILES}"
    exit 1
fi
if [ ! -f "${VAL_FILES}" ]; then
    echo "Val file not found: ${VAL_FILES}"
    exit 1
fi
if [ ! -d "${EMBEDDING_MODEL_PATH}" ]; then
    echo "Embedding model dir not found: ${EMBEDDING_MODEL_PATH}"
    exit 1
fi
if [ -n "${REWARD_LORA_CHECKPOINT}" ] && [ ! -d "${REWARD_LORA_CHECKPOINT}" ]; then
    echo "Reward LoRA dir not found: ${REWARD_LORA_CHECKPOINT}"
    exit 1
fi
if [ -n "${IMAGE_DIR}" ] && [ ! -d "${IMAGE_DIR}" ]; then
    echo "Image dir not found: ${IMAGE_DIR}"
    exit 1
fi
if [ $((GLOBAL_BATCH_SIZE % N_GPUS_PER_NODE)) -ne 0 ]; then
    echo "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} must divide N_GPUS_PER_NODE=${N_GPUS_PER_NODE}"
    exit 1
fi

if [ "${CLEAN_RAY:-1}" = "1" ]; then
    pkill -9 -u "${USER}" -f ray 2>/dev/null || true
    pkill -9 -u "${USER}" -f raylet 2>/dev/null || true
    pkill -9 -u "${USER}" -f gcs_server 2>/dev/null || true
fi

export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
if [ -n "${CUDA_HOME:-}" ]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

if [ -n "${BASE_CHECKPOINT_PATH:-}" ]; then
    FULL_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH}/${PROJECT_NAME}/${EXPERIMENT_NAME}"
else
    FULL_CHECKPOINT_PATH="${ROOT}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}"
fi

if [ -n "${IMAGE_DIR}" ]; then
    IMAGE_DIR_ARG="data.image_dir=${IMAGE_DIR}"
else
    IMAGE_DIR_ARG="data.image_dir=null"
fi

echo "========== GRPO CoT (format + diversity, pooling=${POOLING_TYPE}) =========="
echo "Model: ${MODEL_PATH}"
echo "Train: ${TRAIN_FILES}"
echo "Val: ${VAL_FILES}"
echo "Images: ${IMAGE_DIR:- (paths from data)}"
echo "Embedding: ${EMBEDDING_MODEL_PATH}"
echo "Reward LoRA: ${REWARD_LORA_CHECKPOINT:- (base only)}"
echo "GPUs: ${N_GPUS_PER_NODE}"
echo "Checkpoint: ${FULL_CHECKPOINT_PATH}"
echo "============================================================"

cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.prompt_key="${PROMPT_KEY}" \
    data.answer_key="${ANSWER_KEY}" \
    "${IMAGE_DIR_ARG}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=true \
    data.filter_overlong_prompts_workers=4 \
    data.dedup_triplets_per_batch=true \
    data.rollout_batch_size="${ROLLOUT_BATCH_SIZE}" \
    data.format_prompt=null \
    data.override_chat_template=null \
    data.val_batch_size="${VAL_BATCH_SIZE}" \
    \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_loss=true \
    algorithm.kl_penalty=low_var_kl \
    algorithm.kl_coef="${KL_COEF}" \
    \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.model.freeze_vision_tower=true \
    worker.actor.global_batch_size="${GLOBAL_BATCH_SIZE}" \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.optim.lr="${LEARNING_RATE}" \
    worker.actor.fsdp.enable_full_shard=true \
    worker.actor.fsdp.enable_cpu_offload=false \
    worker.actor.offload.offload_params=false \
    worker.actor.offload.offload_optimizer=false \
    worker.actor.fsdp.torch_dtype=bf16 \
    \
    worker.critic.global_batch_size=32 \
    worker.critic.micro_batch_size_per_device_for_update=4 \
    worker.critic.micro_batch_size_per_device_for_experience=8 \
    \
    worker.rollout.n="${NUM_GENERATIONS}" \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.gpu_memory_utilization=0.35 \
    worker.rollout.temperature=0.7 \
    worker.rollout.max_num_batched_tokens=4096 \
    \
    worker.ref.fsdp.enable_full_shard=true \
    worker.ref.fsdp.enable_cpu_offload=false \
    worker.ref.offload.offload_params=false \
    \
    worker.reward.reward_function=./examples/reward_function/qwen3vl_diversity_reward_lora_infer_mean.py:compute_score \
    worker.reward.reward_function_kwargs="{\"format_weight\": ${FORMAT_WEIGHT}, \"diversity_weight\": ${DIVERSITY_WEIGHT}, \"num_generations\": ${NUM_GENERATIONS}, \"margin\": ${MARGIN}, \"temperature\": ${TEMPERATURE}, \"base_reward\": ${BASE_REWARD}, \"target_reward\": ${TARGET_REWARD}, \"target_x\": ${TARGET_X}, \"alpha\": ${ALPHA}, \"beta\": ${BETA}, \"exp_growth_rate\": ${EXP_GROWTH_RATE}, \"scale_factor\": ${SCALE_FACTOR}, \"embedding_model_path\": \"${EMBEDDING_MODEL_PATH}\", \"lora_checkpoint\": \"${REWARD_LORA_CHECKPOINT}\", \"pooling_type\": \"${POOLING_TYPE}\"}" \
    worker.reward.num_gpus=0.0 \
    \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
    trainer.nnodes=1 \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.val_freq="${VAL_FREQ}" \
    trainer.val_before_train=false \
    trainer.save_limit=2 \
    trainer.logger='["console", "file"]' \
    trainer.save_model_only=true \
    trainer.save_huggingface_model=true \
    trainer.save_checkpoint_path="${FULL_CHECKPOINT_PATH}" \
    "$@"