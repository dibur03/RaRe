#!/usr/bin/env bash
# End-to-end: Stage2 CoT -> Stage3 -> eval (priors in data/priors/)
#
# Required:
#   TASK=vg150_predcls | vg150_sgdet | psg_sgdet
#   INPUT_FILE=test scene-graph JSON
#   CKPT_ROOT=checkpoint root (vg150/..., psg/... under modelscope download)
#   API_BASE_URL=vLLM base URL(s), comma-separated for multi-GPU
#
# Optional:
#   OUTPUT_DIR=default ./runs/$TASK
#   EMBED_MODEL=Qwen/Qwen3-VL-Embedding-2B
#   API_MODEL=Qwen3-VL-4B-Instruct
#   DICT_FILE=VG150 SGDet vocab (PSG may use bundled paths)
#   SKIP_COT=1  SKIP_STAGE3=1  SKIP_EVAL=1
#   NUM_GPUS=0
# Stage3 uses every GPU in CUDA_VISIBLE_DEVICES. Do not include the vLLM GPU.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"

: "${TASK:?TASK=vg150_predcls|vg150_sgdet|psg_sgdet}"
: "${INPUT_FILE:?}"
: "${CKPT_ROOT:?}"
: "${API_BASE_URL:?}"

EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-VL-Embedding-2B}"
API_MODEL="${API_MODEL:-Qwen3-VL-4B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-./runs/${TASK}}"
NUM_GPUS="${NUM_GPUS:-0}"

mkdir -p "$OUTPUT_DIR"
STAGE2="$OUTPUT_DIR/stage2.json"
STAGE3="$OUTPUT_DIR/stage3.json"
EVAL_JSON="$OUTPUT_DIR/metrics.json"

case "$TASK" in
  vg150_predcls)
    DATASET=vg150
    COT_SUB=vg150/predcls/cot
    EMB_SUB=vg150/predcls/emb
    PRIOR="${ROOT}/data/priors/vg150_predcls_so_prior.json"
    PRIOR_BETA="${PRIOR_BETA:-0.05}"
    RUN_PREDCLS=1
    ;;
  vg150_sgdet)
    DATASET=vg150
    COT_SUB=vg150/sgdet/cot
    EMB_SUB=vg150/sgdet/emb
    PRIOR="${ROOT}/data/priors/vg150_sgdet_so_prior.json"
    PRIOR_BETA="${PRIOR_BETA:-0}"
    _VG_DET="${ROOT}/data/detections/vg150_acc_sgdet_topk100"
    if [[ -z "${SGDET_JSON:-}" ]]; then
      if [[ -f "${_VG_DET}.json.gz" ]]; then
        SGDET_JSON="${_VG_DET}.json.gz"
      else
        SGDET_JSON="${_VG_DET}.json"
      fi
    fi
    DICT_FILE="${DICT_FILE:?VG150 SGDet needs DICT_FILE=VG-SGG-dicts-with-attri.json or vg150_dicts.json from data prep}"
    RUN_SGDET=1
    ;;
  psg_sgdet)
    DATASET=psg
    COT_SUB=psg/sgdet/cot
    EMB_SUB=psg/sgdet/emb
    PRIOR="${ROOT}/data/priors/psg_so_prior.json"
    PRIOR_BETA="${PRIOR_BETA:-0.01}"
    _PSG_DET="${ROOT}/data/detections/psg_pgsg_sgdet_topk100"
    if [[ -z "${SGDET_JSON:-}" ]]; then
      if [[ -f "${_PSG_DET}.json.gz" ]]; then
        SGDET_JSON="${_PSG_DET}.json.gz"
      else
        SGDET_JSON="${_PSG_DET}.json"
      fi
    fi
    DICT_FILE="${DICT_FILE:?Set DICT_FILE=psg_for_acc_dicts.json (from data/psg/README.md)}"
    RUN_SGDET=1
    ;;
  *)
    echo "Unknown TASK: $TASK" >&2
    exit 1
    ;;
esac

ADAPTER="${CKPT_ROOT}/${EMB_SUB}"
COT_MODEL="${CKPT_ROOT}/${COT_SUB}"
if [[ ! -d "$ADAPTER" ]]; then
  echo "Missing embedding LoRA: $ADAPTER" >&2
  exit 1
fi
if [[ ! -d "$COT_MODEL" ]] && [[ -z "${SKIP_COT:-}" ]]; then
  echo "Missing CoT weights: $COT_MODEL (or SKIP_COT=1 with existing $STAGE2)" >&2
  exit 1
fi

export DATASET INPUT_FILE API_BASE_URL API_MODEL EMBED_MODEL ADAPTER NUM_GPUS
export PRIOR_JSON="$PRIOR" PRIOR_BETA

if [[ -z "${SKIP_COT:-}" ]]; then
  echo "== Stage2 CoT =="
  if [[ -n "${RUN_SGDET:-}" ]]; then
    export TASK=sgdet SGDET_JSON OUTPUT="$STAGE2"
  else
    export TASK=predcls OUTPUT="$STAGE2"
  fi
  bash "$SCRIPTS/02_generate_cot.sh"
fi

if [[ -z "${SKIP_STAGE3:-}" ]]; then
  echo "== Stage3 =="
  export STAGE2_JSON="$STAGE2" OUTPUT="$STAGE3"
  if [[ -n "${RUN_SGDET:-}" ]]; then
    bash "$SCRIPTS/03_infer_sgdet.sh"
  else
    bash "$SCRIPTS/03_infer_predcls.sh"
  fi
fi

if [[ -z "${SKIP_EVAL:-}" ]]; then
  echo "== Eval =="
  export GT_FILE="$INPUT_FILE" STAGE3_JSON="$STAGE3" OUTPUT_JSON="$EVAL_JSON"
    if [[ -n "${RUN_SGDET:-}" ]]; then
      export SGDET_JSON DICT_FILE
      bash "$SCRIPTS/04_eval_sgdet.sh"
    else
    bash "$SCRIPTS/04_eval_predcls.sh"
  fi
fi

echo "Done: $OUTPUT_DIR"