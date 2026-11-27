#!/usr/bin/env python3
"""Build the open-vocabulary (subject, object) predicate prior from a training JSON.

Counts use base predicates only. Novel predicates are filled by the mean of the
top-k most similar base predicates when ``--model_path`` is set, otherwise by a
uniform distribution. Base and novel blocks are each normalized on their own.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bootstrap import install

install()

from configs.datasets import dataset_spec
from configs.infer import SO_PRIOR_PAIR_CONF_K, SO_PRIOR_SMOOTHING, SO_PRIOR_TOPK_BASE
from stage3.engine import build_engine, embedding_matrix
from stage3.templates import load_predicate_templates


def _class_name(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return str(value.get("class_name", "")).strip()
    return str(value).strip()


def _count_base_edges(rows: Sequence[Tuple[str, str, str]], base: set) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for subject, object_name, predicate in rows:
        if predicate not in base or not subject or not object_name:
            continue
        counts[f"{subject}\t{object_name}"][predicate] += 1
    return counts


def iter_relations(data: Any) -> List[Tuple[str, str, str]]:
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        raise ValueError("Pass a scene-graph JSON, not the raw OpenPSG file. Run data/psg/prepare_psg.py first.")
    if not isinstance(data, list) or not data:
        raise ValueError("Training JSON must be a non-empty list")
    sample = data[0]
    rows: List[Tuple[str, str, str]] = []
    if isinstance(sample, dict) and "relations" in sample and "objects" in sample:
        for image in data:
            objects = {obj.get("id"): _class_name(obj.get("class_name") or obj) for obj in image.get("objects") or []}
            for relation in image.get("relations") or []:
                rows.append(
                    (
                        objects.get(relation.get("subject_id"), ""),
                        objects.get(relation.get("object_id"), ""),
                        str(relation.get("predicate", "")).strip(),
                    )
                )
        return rows
    for item in data:
        rows.append(
            (
                _class_name(item.get("subject")),
                _class_name(item.get("object")),
                str(item.get("predicate", "")).strip(),
            )
        )
    return rows


def _predicate_matrix(model_path: str, predicates: Sequence[str], templates_json: str) -> np.ndarray:
    engine = build_engine(model_path, adapter_path=None, device="cuda:0" if _cuda() else "cpu")
    texts: List[str] = []
    owners: List[int] = []
    for index, group in enumerate(load_predicate_templates(templates_json, predicates)):
        for text in group:
            texts.append(text)
            owners.append(index)
    vectors = embedding_matrix(engine, texts)
    dim = vectors.shape[1]
    acc = np.zeros((len(predicates), dim), dtype=np.float64)
    count = np.zeros((len(predicates), 1), dtype=np.float64)
    for row, owner in zip(vectors, owners):
        acc[owner] += row.astype(np.float64)
        count[owner] += 1.0
    mean = acc / np.maximum(count, 1.0)
    norm = np.linalg.norm(mean, axis=1, keepdims=True)
    return mean / np.maximum(norm, 1e-12)


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _topk_transfer(embeddings: np.ndarray, base_index: List[int], novel_index: List[int], topk: int) -> np.ndarray:
    base = embeddings[base_index]
    novel = embeddings[novel_index]
    sims = novel @ base.T
    k = min(topk, sims.shape[1])
    return np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]


def build_pair_logp(
    counts: Dict[str, Dict[str, int]],
    predicates: Sequence[str],
    category: Dict[str, str],
    embeddings: Optional[np.ndarray],
) -> Dict[str, List[float]]:
    base = [name for name in predicates if category[name] == "base"]
    novel = [name for name in predicates if category[name] == "novel"]
    if not base or not novel:
        raise ValueError("Both base and novel predicates are required")
    index_of = {name: index for index, name in enumerate(predicates)}
    base_index = [index_of[name] for name in base]
    novel_index = [index_of[name] for name in novel]
    neighbor = None
    if embeddings is not None:
        neighbor = _topk_transfer(embeddings, base_index, novel_index, SO_PRIOR_TOPK_BASE)
    alpha = SO_PRIOR_SMOOTHING
    uniform = np.full(len(novel), 1.0 / len(novel))
    pair_logp: Dict[str, List[float]] = {}
    for key, pred_counts in counts.items():
        base_counts = np.array([pred_counts.get(name, 0) for name in base], dtype=np.float64)
        q_base = (base_counts + alpha) / (float(base_counts.sum()) + alpha * len(base))
        n_edges = float(base_counts.sum())
        if neighbor is None:
            t_final = uniform
        else:
            raw = q_base[neighbor].mean(axis=1)
            if float(raw.sum()) < 1e-30:
                t_sem = uniform
            else:
                logits = np.log(np.maximum(raw, 1e-30))
                logits = logits - logits.max()
                weights = np.exp(logits)
                t_sem = weights / weights.sum()
            confidence = n_edges / (n_edges + SO_PRIOR_PAIR_CONF_K)
            t_final = confidence * t_sem + (1.0 - confidence) * uniform
            t_final = t_final / max(float(t_final.sum()), 1e-30)
        probs = np.zeros(len(predicates), dtype=np.float64)
        for column, name in enumerate(base):
            probs[index_of[name]] = float(q_base[column])
        for column, name in enumerate(novel):
            probs[index_of[name]] = float(t_final[column])
        pair_logp[key] = [math.log(max(float(value), 1e-30)) for value in probs]
    return pair_logp


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an (s, o) predicate log-prior from training scene graphs")
    parser.add_argument("--dataset", choices=("vg150", "psg"), required=True)
    parser.add_argument("--input", required=True, help="Training scene-graph JSON or flat triplet JSON")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--model_path",
        default="",
        help="Embedding model used to transfer base priors onto novel predicates. "
        "Omit it to fill novel predicates with a uniform distribution.",
    )
    args = parser.parse_args()

    predicates, category, templates = dataset_spec(args.dataset)
    with open(args.input, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    base = {name for name, kind in category.items() if kind == "base"}
    counts = _count_base_edges(iter_relations(data), base)
    embeddings = None
    if args.model_path.strip():
        embeddings = _predicate_matrix(args.model_path.strip(), predicates, templates)
    pair_logp = build_pair_logp(counts, predicates, category, embeddings)
    payload = {
        "dataset": args.dataset,
        "predicates": predicates,
        "pair_logp": pair_logp,
        "num_pairs": len(pair_logp),
        "novel_fill": "topk_mean" if embeddings is not None else "uniform",
        "source_input": os.path.abspath(args.input),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    print(f"Wrote {len(pair_logp)} (subject, object) priors to {args.output}")


if __name__ == "__main__":
    main()
