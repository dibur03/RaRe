#!/usr/bin/env python3
"""Slim detector JSON: drop unused fields, round floats, optional gzip.

SGDet inference/eval still need every detected box on each image (not only topk_pairs).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from typing import Any, Dict, List, Optional


def _object(raw: Dict[str, Any], bbox_decimals: Optional[int], score_decimals: Optional[int]) -> Dict[str, Any]:
    bbox = [float(value) for value in raw["bbox"][:4]]
    if bbox_decimals is not None:
        bbox = [round(value, bbox_decimals) for value in bbox]
    item = {
        "det_id": int(raw["det_id"]),
        "bbox": bbox,
        "pred_class": str(raw.get("pred_class", "")).strip(),
    }
    if raw.get("pred_score") is not None:
        score = float(raw["pred_score"])
        if score_decimals is not None:
            score = round(score, score_decimals)
        item["pred_score"] = score
    return item


def _pair(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "subject_det_id": int(raw["subject_det_id"]),
        "object_det_id": int(raw["object_det_id"]),
    }


def slim(
    root: Dict[str, Any],
    summary: Dict[str, Any],
    bbox_decimals: Optional[int],
    score_decimals: Optional[int],
) -> Dict[str, Any]:
    images: List[Dict[str, Any]] = []
    objects = 0
    pairs = 0
    for image in root.get("images") or []:
        if not isinstance(image, dict) or "image_id" not in image:
            continue
        kept_objects = []
        for raw in image.get("objects") or []:
            if not isinstance(raw, dict) or "det_id" not in raw:
                continue
            bbox = raw.get("bbox")
            if not isinstance(bbox, list) or len(bbox) < 4:
                continue
            kept_objects.append(_object(raw, bbox_decimals, score_decimals))
        kept_pairs = []
        seen = set()
        for raw in image.get("topk_pairs") or []:
            if not isinstance(raw, dict):
                continue
            try:
                pair = _pair(raw)
            except (KeyError, TypeError, ValueError):
                continue
            key = (pair["subject_det_id"], pair["object_det_id"])
            if key[0] == key[1] or key in seen:
                continue
            seen.add(key)
            kept_pairs.append(pair)
        objects += len(kept_objects)
        pairs += len(kept_pairs)
        images.append(
            {
                "image_id": int(image["image_id"]),
                "objects": kept_objects,
                "topk_pairs": kept_pairs,
            }
        )
    payload = dict(summary)
    payload["num_images"] = len(images)
    payload["num_objects"] = objects
    payload["num_pairs"] = pairs
    return {"summary": payload, "images": images}


def write_payload(path: str, payload: Dict[str, Any], gzip_out: bool) -> None:
    out = os.path.abspath(path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if gzip_out or out.endswith(".gz"):
        if not out.endswith(".gz"):
            out = out + ".gz"
        with gzip.open(out, "wt", encoding="utf-8", compresslevel=6) as handle:
            handle.write(text)
    else:
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(text)
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Slim a detector JSON export")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", required=True, choices=("vg150", "psg"))
    parser.add_argument("--detector", required=True)
    parser.add_argument("--pair_selection", required=True)
    parser.add_argument("--bbox-decimals", type=int, default=2, help="Round xyxy bbox; -1 = keep full float")
    parser.add_argument("--score-decimals", type=int, default=4, help="Round pred_score; -1 = keep full float")
    parser.add_argument("--gzip", action="store_true", help="Write gzip (or use output path ending in .gz)")
    args = parser.parse_args()
    bbox_dec = None if args.bbox_decimals < 0 else args.bbox_decimals
    score_dec = None if args.score_decimals < 0 else args.score_decimals
    with open(args.input, "r", encoding="utf-8") as handle:
        root = json.load(handle)
    payload = slim(
        root,
        {
            "dataset": args.dataset,
            "detector": args.detector,
            "pair_selection": args.pair_selection,
            "pair_field": "topk_pairs",
        },
        bbox_dec,
        score_dec,
    )
    write_payload(args.output, payload, args.gzip)
    summary = payload["summary"]
    print(
        f"images={summary['num_images']} objects={summary['num_objects']} pairs={summary['num_pairs']}"
    )


if __name__ == "__main__":
    main()