# GRPO CoT training

Train Qwen3-VL with format reward and CoT diversity reward. VG150 and PSG share the same command; swap data, image root, and reward LoRA.

Launcher: `examples/train_grpo_cot.sh`. Reward: `examples/reward_function/qwen3vl_diversity_reward_lora_infer_mean.py`.

## Setup

1. Install EasyR1 per [`../README.md`](../README.md) (Python 3.9+, transformers, flash-attn, vLLM).
2. Policy model directory: [Qwen/Qwen3-VL-4B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct) on ModelScope, or your SFT / GRPO checkpoint on that family.
3. Reward backbone: [Qwen/Qwen3-VL-Embedding-2B](https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B). Reward LoRA is optional.
4. Parquet data: three steps from scene graph to `train.parquet` / `val.parquet` in `scripts/data/README.md`. `messages` is the conversation; image paths live in `images`; `answer` is the predicate. Relative image paths need `IMAGE_DIR`.

Vision tower frozen. 4 samples per prompt. Reward = format (sections `VISUAL_EVIDENCE`, `REASONING_THINKING`, `FINAL_SUMMARY`) plus CoT diversity via LogMeanExp embedding similarity (default mean pooling). Incomplete format zeroes diversity.

## Run

```bash
export MODEL_PATH=/path/to/qwen3-vl-4b-sft
export TRAIN_FILES=/path/to/train.parquet
export VAL_FILES=/path/to/val.parquet
export IMAGE_DIR=/path/to/images
export EMBEDDING_MODEL_PATH=/path/to/Qwen3-VL-Embedding-2B
export REWARD_LORA_CHECKPOINT=/path/to/reward_lora   # optional
export DATASET=vg150                                 # or psg (run name only)
export N_GPUS_PER_NODE=4
bash examples/train_grpo_cot.sh
```

`GLOBAL_BATCH_SIZE` defaults to 4 and must divide evenly by GPU count. Checkpoints: `checkpoints/grpo_cot_diversity/<run_name>`; override root with `BASE_CHECKPOINT_PATH`.

The script clears Ray processes for the current user by default; set `CLEAN_RAY=0` to skip.