# Embedding training

Contrastive predicate learning with [Qwen/Qwen3-VL-Embedding-2B](https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B) on ModelScope. Pass the downloaded model directory, training JSON, and output directory on the command line. The embedder lives in `qwen3_vl_embedding.py` in this directory, or set `QWEN3_VL_EMBEDDING_SCRIPTS` to another script folder.

Dependencies are in `vlm2vec_qwen_stable_env.txt`. Training needs `torch`, `transformers`, `peft`, and `qwen-vl-utils`.

## Training

PredCls, single positive:

```bash
python3 predcls/train_cot.py \
  --model_path /path/to/Qwen3-VL-Embedding-2B \
  --train_json_path /path/to/train_pairs.json \
  --val_json_path /path/to/val_pairs.json \
  --output_dir /path/to/output
```

SGDet single-positive uses `sgdet/train_cot_sgdet.py` with the same arguments.

Multi-positive stage 2 reads `stage2_generated_description` and `gt_predicates`:

```bash
python3 predcls/train_cot_stage2_json_multi_positive_multipos.py \
  --model_path /path/to/Qwen3-VL-Embedding-2B \
  --train_json_path /path/to/stage2.json \
  --output_dir /path/to/output \
  --lora_adapter_path /path/to/stage1/best_model_eval
```

SGDet uses `sgdet/train_cot_stage2_json_multi_positive_multipos_sgdet.py`. Empty `--lora_adapter_path` trains LoRA from scratch. Empty `--val_json_path` skips validation.

## Training data

`build_train_data/split_psg_stage2_holdout.py` splits train/val by image. `--images-json` is the scene graph, `--cot-json` is pair-level CoT JSON, and `--split-json` must include `base_predicates`.

`build_train_data/sample_psg_stage1_stage2_train.py` builds stage1/stage2 train JSON from CoT exports. It needs `--input-json`, `--split-json`, and `--output-dir`.