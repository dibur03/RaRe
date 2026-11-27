# Checkpoints

RaRe weights: [javy03/rare-checkpoints](https://www.modelscope.cn/models/javy03/rare-checkpoints) on ModelScope.

```bash
cd ms-swift/examples/infer/ov_sgg
modelscope download --model javy03/rare-checkpoints --local_dir ./ckpt
```

| Path under `./ckpt` | dataset | task | role |
|---------------------|---------|------|------|
| `vg150/predcls/cot` | VG150 | predcls | CoT |
| `vg150/predcls/emb` | VG150 | predcls | Embedding LoRA |
| `vg150/sgdet/cot` | VG150 | sgdet | CoT |
| `vg150/sgdet/emb` | VG150 | sgdet | Embedding LoRA |
| `psg/sgdet/cot` | PSG | sgdet | CoT |
| `psg/sgdet/emb` | PSG | sgdet | Embedding LoRA |

Download [Qwen/Qwen3-VL-Embedding-2B](https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B) for the embedding backbone. Predicate probe JSON stays in this code repo (`assets/`); see [assets/TEMPLATES.md](assets/TEMPLATES.md).