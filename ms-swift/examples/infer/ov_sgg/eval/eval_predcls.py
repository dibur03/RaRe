#!/usr/bin/env python3
"""Evaluate a PredCls Stage3 JSON, or a Stage2 CoT file parsed from FINAL_SUMMARY."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bootstrap import install

install()

from configs.datasets import dataset_spec
from configs import psg as psg_cfg
from configs import vg150 as vg_cfg
from eval.predcls_metrics import evaluate, norm_image_id

_FINAL = re.compile(r"<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)", re.DOTALL | re.IGNORECASE)
_NONE = re.compile(r"no\s+(?:valid\s+)?predicate|no\s+relation|cannot\s+be\s+established", re.IGNORECASE)


def _ks(dataset: str) -> Sequence[int]:
    return psg_cfg.RECALL_KS if dataset == "psg" else vg_cfg.RECALL_KS


def _print_report(report: Dict) -> None:
    print(f"gt: {report['gt_file']}")
    print(f"predictions: {report['stage3_file']}")
    for k, block in report["by_k"].items():
        recall = block["recall"]
        mean = block["mean_recall"]
        print(
            f"K={k}  R={recall['R']:.4f} (base {recall['R_base']:.4f}, novel {recall['R_novel']:.4f})  "
            f"mR={mean['mR']:.4f} (base {mean['mR_base']:.4f}, novel {mean['mR_novel']:.4f})"
        )


def eval_stage3(args: argparse.Namespace) -> None:
    predicates, category, _ = dataset_spec(args.dataset)
    report = evaluate(args.stage3_file, args.gt_file, predicates, category, _ks(args.dataset), args.iou)
    _print_report(report)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)


def _parse_predicate(text: str, predicates: Sequence[str]) -> Optional[str]:
    if not text.strip() or _NONE.search(text[:400]):
        return None
    ordered = sorted(predicates, key=len, reverse=True)
    first = text.strip().splitlines()[0]
    for name in ordered:
        if re.search(r"\b" + re.escape(name) + r"\b", first, re.IGNORECASE):
            return name
    for name in ordered:
        if " " not in name and len(name) <= 3:
            continue
        if re.search(r"\b" + re.escape(name) + r"\b", text, re.IGNORECASE):
            return name
    return None


def stage2_to_candidates(path: str, predicates: Sequence[str]) -> Dict[str, List[Dict]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("results") if isinstance(payload, dict) else payload
    if rows is None and isinstance(payload, dict):
        rows = payload.get("summary", {}).get("results")
    grouped: Dict[str, List[Dict]] = {}
    for row in rows or []:
        text = row.get("stage2_generated_description") or ""
        match = _FINAL.search(text)
        summary = match.group(1) if match else text
        predicate = _parse_predicate(summary, predicates)
        if not predicate:
            continue
        image_id = str(norm_image_id(row.get("image_id")))
        grouped.setdefault(image_id, []).append(
            {
                "subject_id": row.get("subject_id"),
                "object_id": row.get("object_id"),
                "subject": row.get("subject"),
                "object": row.get("object"),
                "predicted_predicate": predicate,
                "similarity": 1.0,
            }
        )
    return grouped


def eval_stage2(args: argparse.Namespace) -> None:
    predicates, category, _ = dataset_spec(args.dataset)
    from eval import predcls_metrics as metrics

    candidates = stage2_to_candidates(args.stage2_file, predicates)
    edges, objects, boxes = metrics.load_gt(args.gt_file)
    report = {
        "stage3_file": os.path.abspath(args.stage2_file),
        "gt_file": os.path.abspath(args.gt_file),
        "by_k": {},
    }
    for k in _ks(args.dataset):
        report["by_k"][str(k)] = {
            "recall": metrics.recall_at_k(candidates, edges, objects, boxes, category, k, args.iou),
            "mean_recall": metrics.mean_recall_at_k(candidates, edges, objects, boxes, predicates, category, k, args.iou),
        }
    _print_report(report)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="PredCls evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    stage3 = sub.add_parser("stage3")
    stage2 = sub.add_parser("stage2")
    for item in (stage3, stage2):
        item.add_argument("--dataset", choices=("vg150", "psg"), required=True)
        item.add_argument("--gt_file", required=True)
        item.add_argument("--output_json", default="")
        item.add_argument("--iou", type=float, default=0.5)
    stage3.add_argument("--stage3_file", required=True)
    stage2.add_argument("--stage2_file", required=True)
    stage3.set_defaults(func=eval_stage3)
    stage2.set_defaults(func=eval_stage2)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
