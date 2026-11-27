#!/usr/bin/env bash
# Qwen3-VL-Embedding text-text InfoNCE LoRA fine-tuning (no images; matches --strict-text).
#
# Pipeline (override paths via env):
#   1) Flat JSONL from datamaker: query + positive
#   2) Auto-convert to ms-swift InfoNCE JSONL
#   3) validate_embedding_infonce_jsonl.py --strict-text
#
# Stage3 alignment: query matches eval CoT; positives are probe sentences.
#
# Negatives (default PREDICATE_FULL_NEG=1): 49 wrong predicates, one line each;
# PREDICATE_NEGATIVES_ALL_TEMPLATES=1 expands all templates; see .infonce_meta.json.
# Set INFONCE_USE_BATCH=False. Large N may OOM — cap at convert time and lower TRAIN_BS.
#
# Positives: JSON multi-template unless POSITIVE_BASIC_PROBE_ONLY=1 or POSITIVE_ANCHOR_ONLY=1.
#
# From ms-swift repo root:
#   bash examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh
#
# Reconvert only: RECONVERT=1 SKIP_TRAIN=1 ...
# Continue LoRA: export LORA_INIT=/path/to/checkpoint OUTPUT_DIR=/path/to/out
# Offline: export MODEL=/path/to/Qwen3-VL-Embedding-2B (not Hub id if DNS blocked).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
# export LORA_INIT=/path/to/checkpoint-2100
# export OUTPUT_DIR=/path/to/output/stage3_tt_lora_round2
# Flat JSONL from prepare_embedding_train_data.py (image column ignored)
FLAT_JSONL="${FLAT_JSONL:-/path/to/train_data/stage3_embedding_train.jsonl}"
# Swift InfoNCE JSONL (auto-converted below)
DATA_JSONL="${DATA_JSONL:-/path/to/train_data/stage3_embedding_swift_vg150negs.jsonl}"
# 1=write 49 predicate negatives + InfoNCE env; 0=query/positive only
PREDICATE_FULL_NEG="${PREDICATE_FULL_NEG:-1}"
# 1=all-template negatives per wrong predicate; needs PREDICATE_FULL_NEG=1 + templates JSON
PREDICATE_NEGATIVES_ALL_TEMPLATES="${PREDICATE_NEGATIVES_ALL_TEMPLATES:-1}"
# Predicate templates JSON (empty = single positive only)
PREDICATE_TEMPLATES_JSON="${PREDICATE_TEMPLATES_JSON:-$ROOT/examples/infer/ov_sgg/assets/predicate_probe_templates.json}"
# 1=single-line positive probe; 0=JSON multi-template positives
POSITIVE_BASIC_PROBE_ONLY="${POSITIVE_BASIC_PROBE_ONLY:-0}"
# 1=anchor-only positive (first template per predicate; max-at-inference)
POSITIVE_ANCHOR_ONLY="${POSITIVE_ANCHOR_ONLY:-0}"
# Query segment: full / visual_evidence / ve_summary (visual_evidence recommended)
QUERY_SEGMENT="${QUERY_SEGMENT:-full}"
# Caps on negatives at convert time (empty = no cap, may OOM)
PREDICATE_NEGATIVES_MAX_PER_PRED="${PREDICATE_NEGATIVES_MAX_PER_PRED:-5}"
PREDICATE_NEGATIVES_MAX_TOTAL="${PREDICATE_NEGATIVES_MAX_TOTAL:-158}"

if [[ ! -f "$FLAT_JSONL" ]]; then
  echo "ERROR: FLAT_JSONL not found: $FLAT_JSONL" >&2
  echo "  Run prepare_embedding_train_data.py first, or export FLAT_JSONL=..." >&2
  exit 1
fi

if [[ "$PREDICATE_NEGATIVES_ALL_TEMPLATES" == "1" ]] && [[ "$PREDICATE_FULL_NEG" != "1" ]]; then
  echo "WARN: PREDICATE_NEGATIVES_ALL_TEMPLATES=1 needs PREDICATE_FULL_NEG=1; disabling all-template negatives" >&2
  PREDICATE_NEGATIVES_ALL_TEMPLATES=0
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ "${RECONVERT:-1}" == "1" ]] || [[ ! -f "$DATA_JSONL" ]]; then
  echo "==> Converting flat JSONL -> swift InfoNCE: $FLAT_JSONL -> $DATA_JSONL"
  _conv_args=(--input "$FLAT_JSONL" --output "$DATA_JSONL")
  if [[ "$PREDICATE_FULL_NEG" == "1" ]]; then
    _conv_args+=(--predicate-full-negatives)
    if [[ "$PREDICATE_NEGATIVES_ALL_TEMPLATES" == "1" ]]; then
      _conv_args+=(--predicate-negatives-all-templates)
      echo "    (all-template negatives; see ${DATA_JSONL}.infonce_meta.json)" >&2
    else
      echo "    (PREDICATE_FULL_NEG=1: 49 one-line predicate negatives per sample)" >&2
    fi
  fi
  if [[ -n "${PREDICATE_TEMPLATES_JSON:-}" ]] && [[ -f "$PREDICATE_TEMPLATES_JSON" ]]; then
    _conv_args+=(--predicate-templates-json "$PREDICATE_TEMPLATES_JSON")
    if [[ "$POSITIVE_BASIC_PROBE_ONLY" == "1" ]]; then
      echo "    (positive: basic probe; JSON for negatives: $PREDICATE_TEMPLATES_JSON)" >&2
    else
      echo "    (multi-positive: $PREDICATE_TEMPLATES_JSON)" >&2
    fi
  fi
  if [[ "$POSITIVE_ANCHOR_ONLY" == "1" ]]; then
    _conv_args+=(--positive-anchor-only)
    echo "    (positive: anchor-only, first template per predicate)" >&2
  elif [[ "$POSITIVE_BASIC_PROBE_ONLY" == "1" ]]; then
    _conv_args+=(--positive-basic-probe-only)
  fi
  if [[ "$QUERY_SEGMENT" != "full" ]]; then
    _conv_args+=(--query-segment "$QUERY_SEGMENT")
    echo "    (query segment: $QUERY_SEGMENT)" >&2
  fi
  if [[ -n "${PREDICATE_NEGATIVES_MAX_PER_PRED}" ]]; then
    _conv_args+=(--predicate-negatives-max-per-predicate "$PREDICATE_NEGATIVES_MAX_PER_PRED")
    echo "    (max ${PREDICATE_NEGATIVES_MAX_PER_PRED} negatives per predicate)" >&2
  fi
  if [[ -n "${PREDICATE_NEGATIVES_MAX_TOTAL}" ]]; then
    _conv_args+=(--predicate-negatives-max-total "$PREDICATE_NEGATIVES_MAX_TOTAL")
    echo "    (subsample negatives to at most ${PREDICATE_NEGATIVES_MAX_TOTAL})" >&2
  fi
  "$PYTHON_BIN" examples/train/embedding/qwen3/convert_flat_jsonl_to_swift_infonce.py "${_conv_args[@]}"
fi

if [[ ! -f "$DATA_JSONL" ]]; then
  echo "ERROR: DATA_JSONL not found after convert: $DATA_JSONL" >&2
  exit 1
fi

"$PYTHON_BIN" examples/train/embedding/qwen3/validate_embedding_infonce_jsonl.py "$DATA_JSONL" --strict-text

if [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
  echo "SKIP_TRAIN=1; skipping swift sft."
  exit 0
fi

# Default: Qwen3-VL-Embedding-2B, 4-GPU DDP, DeepSpeed ZeRO-2
# Hub id needs modelscope.cn; offline use export MODEL=/local/path
_LOCAL_EMB2B="${LOCAL_EMBEDDING_DIR:-/path/to/Qwen3-VL-Embedding-2B}"
if [[ -n "${MODEL:-}" ]]; then
  :
elif [[ -f "${_LOCAL_EMB2B}/config.json" ]]; then
  MODEL="$_LOCAL_EMB2B"
  echo "==> Using local MODEL (no modelscope.cn): $MODEL" >&2
else
  MODEL="Qwen/Qwen3-VL-Embedding-2B"
  echo "WARN: Hub model needs modelscope.cn; offline set MODEL=/absolute/path" >&2
fi
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
INFONCE_TEMPERATURE="${INFONCE_TEMPERATURE:-0.05}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-output/stage3_tt_lora_2b}"
# Conservative per-device batch; increase TRAIN_BS if memory allows
TRAIN_BS="${TRAIN_BS:-4}"
EVAL_BS="${EVAL_BS:-4}"

# If swift CLI missing, use python -m swift.cli.main
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if command -v swift &>/dev/null; then
  SWIFT_LAUNCH=(swift)
else
  SWIFT_LAUNCH=("$PYTHON_BIN" -m swift.cli.main)
  echo "Note: using $PYTHON_BIN -m swift.cli.main (export PYTHON_BIN=...)" >&2
fi

export CUDA_VISIBLE_DEVICES
export INFONCE_TEMPERATURE
export NPROC_PER_NODE
if [[ "$PREDICATE_FULL_NEG" == "1" ]]; then
  _META_JSON="${DATA_JSONL}.infonce_meta.json"
  if [[ -f "$_META_JSON" ]]; then
    INFONCE_HARD_NEGATIVES="$("$PYTHON_BIN" -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8'))['hard_negatives'])" "$_META_JSON")"
    export INFONCE_HARD_NEGATIVES
    echo "==> INFONCE_HARD_NEGATIVES=$INFONCE_HARD_NEGATIVES (from $_META_JSON)" >&2
  else
    export INFONCE_HARD_NEGATIVES=49
    echo "==> INFONCE_HARD_NEGATIVES=49 (no meta; run RECONVERT=1 for all-template negatives)" >&2
  fi
  export INFONCE_USE_BATCH=False
else
  unset INFONCE_HARD_NEGATIVES 2>/dev/null || true
  unset INFONCE_USE_BATCH 2>/dev/null || true
fi

# Optional continue from LoRA dir (--adapters)
LORA_INIT="${LORA_INIT:-}"
_SFT_EXTRA=()
if [[ -n "$LORA_INIT" ]]; then
  LORA_INIT="${LORA_INIT%/}"
  LORA_INIT="$(cd "$(dirname "$LORA_INIT")" && pwd)/$(basename "$LORA_INIT")"
  if [[ ! -d "$LORA_INIT" ]]; then
    echo "ERROR: LORA_INIT is not a directory: $LORA_INIT" >&2
    exit 1
  fi
  _has_adapter=0
  if [[ -f "$LORA_INIT/adapter_model.safetensors" ]] || [[ -f "$LORA_INIT/adapter_model.bin" ]]; then
    _has_adapter=1
  elif [[ -f "$LORA_INIT/default/adapter_model.safetensors" ]] || [[ -f "$LORA_INIT/default/adapter_model.bin" ]]; then
    _has_adapter=1
  fi
  if [[ "$_has_adapter" -ne 1 ]]; then
    echo "ERROR: No adapter weights under LORA_INIT: $LORA_INIT" >&2
    exit 1
  fi
  _SFT_EXTRA+=(--adapters "$LORA_INIT")
  echo "==> Resume LoRA from --adapters $LORA_INIT (match base, lora_rank/alpha in adapter_config)" >&2
fi

"${SWIFT_LAUNCH[@]}" sft \
    --model "$MODEL" \
    --task_type embedding \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --learning_rate 5e-5 \
    --target_modules all-linear \
    --dataset "$DATA_JSONL" \
    --attn_impl flash_attn \
    --padding_free true \
    --torch_dtype bfloat16 \
    --load_from_cache_file true \
    --split_dataset_ratio 0.02 \
    --eval_strategy steps \
    --output_dir "$OUTPUT_DIR" \
    --save_steps 200 \
    --eval_steps 200 \
    --save_total_limit 4 \
    --logging_steps 5 \
    --num_train_epochs 1 \
    --max_length 8192 \
    --per_device_train_batch_size "$TRAIN_BS" \
    --per_device_eval_batch_size "$EVAL_BS" \
    --gradient_accumulation_steps 1 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --warmup_ratio 0.05 \
    --loss_type infonce \
    --dataloader_drop_last true \
    --deepspeed zero2 \
    "${_SFT_EXTRA[@]}"
