"""Pair scoring: max similarity over probe templates, optional prior, then z-score."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch


def zscore_rows(scores: torch.Tensor) -> torch.Tensor:
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True).clamp(min=1e-6)
    return (scores - mean) / std


def predicate_pack_to_device(pack: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    return {
        "emb": pack["emb"].to(device=device, dtype=dtype),
        "mask": pack["mask"].to(device=device, dtype=dtype),
    }


def score_queries(
    queries: torch.Tensor,
    predicate_pack: Dict[str, Any],
    predicates: Sequence[str],
    prior_log_boost: Optional[torch.Tensor] = None,
) -> List[List[Dict[str, Any]]]:
    """queries: [B, D]. Returns one score dict per predicate for each row."""
    dots = torch.einsum("ptd,bd->bpt", predicate_pack["emb"], queries)
    dots = dots.masked_fill(predicate_pack["mask"] < 0.5, float("-inf"))
    best, _ = dots.max(dim=-1)
    if prior_log_boost is not None:
        best = best + prior_log_boost.to(device=best.device, dtype=best.dtype)
    best = zscore_rows(best)
    rows: List[List[Dict[str, Any]]] = []
    for row in range(best.shape[0]):
        rows.append(
            [
                {"predicate": predicates[col], "similarity": best[row, col].item()}
                for col in range(len(predicates))
            ]
        )
    return rows
