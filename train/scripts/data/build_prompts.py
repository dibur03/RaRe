#!/usr/bin/env python3
"""Build GRPO prompts for sampled triplets.

Boxes normalized to 0-999. One subject/object pair;
requires VISUAL_EVIDENCE, REASONING_THINKING, FINAL_SUMMARY.
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool, cpu_count
from typing import Any, Dict, List, Tuple

from PIL import Image
from tqdm import tqdm


def normalize_bbox(bbox: List[float], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = bbox
    coords = [
        int((x1 / width) * 1000),
        int((y1 / height) * 1000),
        int((x2 / width) * 1000),
        int((y2 / height) * 1000),
    ]
    coords = [max(0, min(value, 999)) for value in coords]
    coords[0], coords[2] = min(coords[0], coords[2]), max(coords[0], coords[2])
    coords[1], coords[3] = min(coords[1], coords[3]), max(coords[1], coords[3])
    if coords[0] == coords[2]:
        coords[2] = min(coords[0] + 1, 999)
    if coords[1] == coords[3]:
        coords[3] = min(coords[1] + 1, 999)
    return coords


def build_prompt(subject: Dict[str, Any], obj: Dict[str, Any], width: int, height: int) -> str:
    subject_box = normalize_bbox(subject["bbox"], width, height)
    object_box = normalize_bbox(obj["bbox"], width, height)
    subject_text = f"({subject_box[0]}, {subject_box[1]}), ({subject_box[2]}, {subject_box[3]})"
    object_text = f"({object_box[0]}, {object_box[1]}), ({object_box[2]}, {object_box[3]})"
    return (
        "In this image, there are one subject and one object:\n"
        f"the subject is <|object_ref_start|>{subject['class_name']}<|object_ref_end|> "
        f"at <|box_start|>{subject_text}<|box_end|>\n"
        f"the object is <|object_ref_start|>{obj['class_name']}<|object_ref_end|> "
        f"at <|box_start|>{object_text}<|box_end|>\n\n"
        "Based on the image, please analyze the predicate relationship.\n"
        "IMPORTANT: You must strictly follow the format below using the specific headers enclosed in brackets.\n\n"
        "<VISUAL_EVIDENCE>\n"
        "State the subject and object name. Describe the spatial layout  and visual details."
        "Focus primarily on the subject and object mentioned above. </VISUAL_EVIDENCE>\n"
        "<REASONING_THINKING>\n"
        "Provide step-by-step logical reasoning. Connect the visual evidence to the most likely relationship. "
        "Explain the interaction mechanism.Explain the interaction mechanism."
        "Fully consider the relationships between objects.Consider whether the relationship is reasonable. "
        "</REASONING_THINKING>\n"
        "<FINAL_SUMMARY>\n"
        "State the final relationship predicate in a 'subject predicate object' format "
        "and a brief summary sentence describing the interaction. </FINAL_SUMMARY>\n"
    )


def _resolve_image(item: Dict[str, Any], image_dir: str) -> str:
    image_path = str(item.get("image_path") or "")
    if image_path and not os.path.isabs(image_path) and image_dir:
        image_path = os.path.join(image_dir, image_path)
    if not image_path and image_dir and item.get("image_id") not in (None, ""):
        image_path = os.path.join(image_dir, f"{item['image_id']}.jpg")
    return image_path


def _process_image(task: Tuple[str, Dict[str, Any]]) -> Tuple[str, List[str], str]:
    _image_id, info = task
    image_path = info["image_path"]
    prompts = [""] * len(info["items"])
    if not image_path or not os.path.exists(image_path):
        return image_path, prompts, "missing"
    try:
        with Image.open(image_path) as image:
            width, height = image.size
    except OSError:
        return image_path, prompts, "unreadable"
    for index, item in enumerate(info["items"]):
        subject = item.get("subject") or {}
        obj = item.get("object") or {}
        if "class_name" not in subject or "bbox" not in subject:
            continue
        if "class_name" not in obj or "bbox" not in obj:
            continue
        prompts[index] = build_prompt(subject, obj, width, height)
    return image_path, prompts, "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate GRPO prompts for triplets")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--image_dir", default="", help="Root when image_path is relative or only image_id")
    parser.add_argument("--num_workers", type=int, default=max(1, cpu_count() - 1))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.input_file, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Expected JSON array input")

    grouped: Dict[Any, Dict[str, Any]] = {}
    order: List[Any] = []
    for item in data:
        image_id = item.get("image_id", "")
        if image_id not in grouped:
            grouped[image_id] = {"image_path": _resolve_image(item, args.image_dir), "items": []}
            order.append(image_id)
        elif not grouped[image_id]["image_path"]:
            grouped[image_id]["image_path"] = _resolve_image(item, args.image_dir)
        grouped[image_id]["items"].append(item)

    tasks = [(image_id, grouped[image_id]) for image_id in order]
    workers = max(1, args.num_workers)
    if workers == 1:
        results = [_process_image(task) for task in tqdm(tasks, desc="prompts")]
    else:
        with Pool(processes=workers) as pool:
            results = list(tqdm(pool.imap(_process_image, tasks), total=len(tasks), desc="prompts"))

    written = 0
    for image_id, (image_path, prompts, _status) in zip(order, results):
        for item, prompt in zip(grouped[image_id]["items"], prompts):
            item["prompt"] = prompt
            if image_path:
                item["image_path"] = image_path
            if prompt:
                written += 1

    output_dir = os.path.dirname(os.path.abspath(args.output_file))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False)
    print(f"Wrote {args.output_file}, valid prompts {written}/{len(data)}")


if __name__ == "__main__":
    main()
