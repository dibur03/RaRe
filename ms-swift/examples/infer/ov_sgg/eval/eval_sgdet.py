#!/usr/bin/env python3
"""Evaluate SGDet Stage3 output against a detector export and a scene-graph JSON."""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bootstrap import install

install()

from configs.datasets import dataset_spec
from configs.infer import SGDET_PAIR_SOURCE
from eval.sgdet_metrics import evaluate_sgdet


def main() -> None:
    parser = argparse.ArgumentParser(description="SGDet benchmark evaluation")
    parser.add_argument("--dataset", choices=("vg150", "psg"), required=True)
    parser.add_argument("--gt_file", required=True)
    parser.add_argument("--stage3_file", required=True)
    parser.add_argument("--sgdet_input_json", required=True)
    parser.add_argument("--dict_file", required=True, help="VG-SGG dict JSON, or psg_for_acc_dicts.json")
    parser.add_argument("--output_json", default="")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    _, category, _ = dataset_spec(args.dataset)
    summary = evaluate_sgdet(
        args.gt_file,
        args.stage3_file,
        args.sgdet_input_json,
        args.dict_file,
        category,
        iou_threshold=args.iou,
        pair_source=SGDET_PAIR_SOURCE,
    )
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
