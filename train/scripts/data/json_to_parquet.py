#!/usr/bin/env python3
"""Convert prompt+predicate JSON to EasyR1 GRPO parquet.

Keeps user messages only. answer is predicate ground truth.
Image placeholder at prompt start, matching existing sets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


def store_image_path(image_path: str, image_root: str, relative: bool) -> Optional[str]:
    if image_path.startswith("file://"):
        image_path = image_path[7:]
    if image_root and not os.path.isabs(image_path):
        absolute = os.path.join(image_root, image_path)
    else:
        absolute = image_path if os.path.isabs(image_path) else os.path.abspath(image_path)
    if not os.path.isfile(absolute):
        return None
    if relative and image_root:
        return os.path.relpath(absolute, image_root)
    return absolute


def convert_item(item: Dict[str, Any], image_root: str, relative: bool, data_source: str) -> Optional[Dict[str, Any]]:
    image_path = item.get("image_path")
    prompt = item.get("prompt")
    answer = item.get("predicate") or item.get("answer") or item.get("ground_truth")
    if not image_path or not prompt or not answer:
        return None
    stored = store_image_path(str(image_path), image_root, relative)
    if stored is None:
        return None
    return {
        "messages": [{"role": "user", "content": f"<|image_pad|>\n\n{prompt}"}],
        "images": [stored],
        "answer": answer,
        "data_source": data_source,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert triplet JSON to GRPO parquet")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset", choices=["vg150", "psg"], required=True)
    parser.add_argument("--image_root", default="", help="Image root for relative paths in parquet")
    parser.add_argument("--absolute_images", action="store_true", help="Keep absolute image paths in parquet")
    parser.add_argument("--val_split", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.input_file, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("Expected JSON array input")
    relative = bool(args.image_root) and not args.absolute_images
    data_source = "psg_sgg" if args.dataset == "psg" else "vg150_sgg"
    rows = []
    skipped = 0
    for item in raw:
        converted = convert_item(item, args.image_root, relative, data_source)
        if converted is None:
            skipped += 1
        else:
            rows.append(converted)
    if not rows:
        raise RuntimeError(f"No writable rows; skipped {skipped}. Check prompt, predicate, image paths.")
    frame = pd.DataFrame(rows)
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.val_split > 0:
        val_size = int(len(frame) * args.val_split)
        shuffled = frame.sample(frac=1, random_state=args.seed).reset_index(drop=True)
        val_df = shuffled.iloc[:val_size].reset_index(drop=True)
        train_df = shuffled.iloc[val_size:].reset_index(drop=True)
    else:
        train_df = frame
        val_df = frame.iloc[0:0]
    train_path = output_dir / "train.parquet"
    train_df.to_parquet(train_path, index=False)
    print(f"Train {len(train_df)} rows -> {train_path}")
    if len(val_df):
        val_path = output_dir / "val.parquet"
        val_df.to_parquet(val_path, index=False)
        print(f"Val {len(val_df)} rows -> {val_path}")
    print(f"Skipped {skipped}, data_source={data_source}")


if __name__ == "__main__":
    main()
