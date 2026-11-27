"""(subject class, object class) predicate log-prior used at Stage3 scoring time."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

import torch


class SOPairPrior:
    """log P(predicate | subject_class, object_class). Keys are ``subject\\tobject``."""

    def __init__(self, predicates: Sequence[str], pair_logp: Dict[str, List[float]]):
        self.predicates = list(predicates)
        self.pair_logp = pair_logp

    def batch_log_boost(
        self,
        batch_metas: List[Dict[str, Any]],
        beta: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if beta <= 0:
            return None
        rows = len(batch_metas)
        cols = len(self.predicates)
        out = torch.zeros(rows, cols, device=device, dtype=dtype)
        for index, meta in enumerate(batch_metas):
            subject = str(meta["subject_obj"].get("class_name", "")).strip()
            object_name = str(meta["object_obj"].get("class_name", "")).strip()
            vector = self.pair_logp.get(f"{subject}\t{object_name}")
            if vector is not None and len(vector) == cols:
                out[index] = torch.tensor(vector, device=device, dtype=dtype) * float(beta)
        return out


def load_so_pair_prior(path: str, predicates: Sequence[str]) -> SOPairPrior:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    stored = [str(name) for name in (data.get("predicates") or [])]
    raw_pairs = data.get("pair_logp") or {}
    if stored == list(predicates):
        pair_logp = {str(key): [float(value) for value in vector] for key, vector in raw_pairs.items()}
    else:
        if set(stored) != set(predicates):
            extra = sorted(set(stored) - set(predicates))[:3]
            missing = sorted(set(predicates) - set(stored))[:3]
            raise ValueError(
                f"so_prior predicates do not match this dataset (extra={extra}, missing={missing})"
            )
        columns = [stored.index(name) for name in predicates]
        pair_logp = {}
        for key, vector in raw_pairs.items():
            if len(vector) != len(stored):
                continue
            pair_logp[str(key)] = [float(vector[column]) for column in columns]
    return SOPairPrior(predicates, pair_logp)
