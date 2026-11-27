"""Resolve predicate lists for vg150 and psg."""

from __future__ import annotations

from typing import Dict, List, Tuple

from configs import infer as infer_cfg
from configs import psg as psg_cfg
from configs import vg150 as vg_cfg


def dataset_spec(name: str) -> Tuple[List[str], Dict[str, str], str]:
    key = name.strip().lower()
    if key == "vg150":
        return list(vg_cfg.PREDICATES), dict(vg_cfg.PREDICATE_CATEGORY), str(infer_cfg.VG150_TEMPLATES)
    if key == "psg":
        predicates = list(psg_cfg.predicates())
        return predicates, psg_cfg.predicate_category(), str(infer_cfg.PSG_TEMPLATES)
    raise ValueError(f"dataset must be vg150 or psg, got {name!r}")
