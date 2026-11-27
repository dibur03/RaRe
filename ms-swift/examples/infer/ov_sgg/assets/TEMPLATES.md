# Predicate probe templates

Stage3 scores each predicate by the maximum similarity between the CoT text and that predicate's probe sentences. The sentences are plain English. They are not learned weights.

| Dataset | File | What it is |
|--------|------|------------|
| VG150 | `predicate_probe_templates.json` | Shipped baseline for the 50 VG150 predicates |
| PSG | `psg_predicate_probe_templates.json` | Shipped baseline for the 56 PSG predicates |
| either | `predicate_probe_templates.example.json` | Minimal shape only (two predicates) |

**Write your own.** The JSON files in this directory are a working baseline so the pipeline runs out of the box. Probe wording changes the embedding match, so a set tuned for another model, language, or predicate list will not match these files. Copy one of the shipped files, edit it, and use that copy.

## Format

```json
{
  "default_templates": [
    "The subject is {predicate} the object."
  ],
  "templates": {
    "on": [
      "The subject is on the object.",
      "The subject rests on the upper surface of the object."
    ]
  }
}
```

- `templates`: one key per predicate string. The value is a list of probe sentences. `{predicate}` is replaced with the key.
- `default_templates`: used only when a predicate has no entry or an empty list (`stage3/templates.py`).
- Keys must match the predicate strings in `configs/vg150.py` or `assets/psg_predicates.json`. A typo falls back to `default_templates` for that predicate.
- Extra sentences are allowed. Stage3 keeps the maximum similarity over the list, so add sentences that separate the predicate from its neighbors (for example `on` vs `above`, `beside` vs `in front of`).
- Drop sentences that name the predicate in a way you do not want the model to rely on, or that collide with another predicate.

`predicate_probe_templates.example.json` is the shortest file that still parses. It is not a usable VG150 or PSG set.

## Use a custom file

Inference and prior building read fixed paths:

- VG150: `assets/predicate_probe_templates.json`
- PSG: `assets/psg_predicate_probe_templates.json`

Replace the file in place, or copy yours over that path. There is no separate CLI flag. If the file is missing, every predicate uses one sentence: `The subject is {predicate} the object`. The run still finishes, but the scores are not the baseline.

Embedding InfoNCE training can point somewhere else:

```bash
export PREDICATE_TEMPLATES_JSON=/path/to/your_templates.json
bash examples/train/embedding/qwen3/qwen3_vl_emb_text_tt.sh
```

Use the same file at train time and at Stage3 if you want the probes to match.
