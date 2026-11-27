"""Fixed inference settings. Change them here instead of adding CLI switches."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MS_SWIFT_ROOT = PACKAGE_ROOT.parents[2]
ASSETS = PACKAGE_ROOT / "assets"

INFER_BATCH_SIZE = 32
MAX_BATCH_SIZE = 32
PREDICATE_INFER_CHUNK = 128
SGDET_PAIR_SOURCE = "topk_pairs"
SGDET_COT_IOU = 0.5

COT_MAX_NEW_TOKENS = 2048
COT_TEMPERATURE = 0.7
COT_RANKED_PREDICATES = 10
COT_TIMEOUT_SEC = 180
COT_MAX_RETRIES = 3
COT_MAX_WORKERS = 32
COT_MAX_INFLIGHT_PER_URL = 8
COT_SAVE_INTERVAL = 200
COT_MODEL_NAME = "Qwen3-VL-4B-Instruct"
# Stage2 always sends the image with the prompt.
COT_USE_IMAGE = True

SO_PRIOR_SMOOTHING = 1.0
SO_PRIOR_TOPK_BASE = 5
SO_PRIOR_PAIR_CONF_K = 5.0

VG150_TEMPLATES = ASSETS / "predicate_probe_templates.json"
PSG_TEMPLATES = ASSETS / "psg_predicate_probe_templates.json"


def template_path(dataset: str) -> Path:
    if dataset == "vg150":
        return VG150_TEMPLATES
    if dataset == "psg":
        return PSG_TEMPLATES
    raise ValueError(f"dataset must be vg150 or psg, got {dataset!r}")
