#!/usr/bin/env python3
"""Convert an OpenPSG JSON into the scene-graph files used by inference and evaluation."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Set


def _basename(file_name: str) -> str:
    return os.path.basename(str(file_name).replace("\\", "/"))


def _image_id(file_name: str) -> int:
    return int(_basename(file_name).split(".")[0])


def load_test_basenames(path: str) -> Set[str]:
    names: Set[str] = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                names.add(_basename(line))
    if not names:
        raise ValueError(f"Test split file is empty: {path}")
    return names


def to_scene_graph(
    entry: Dict[str, Any],
    thing_classes: List[str],
    stuff_classes: List[str],
    predicate_classes: List[str],
) -> Dict[str, Any]:
    objects = []
    for index, ann in enumerate(entry.get("annotations") or []):
        category_id = int(ann["category_id"])
        if category_id < len(thing_classes):
            class_name = thing_classes[category_id]
        else:
            class_name = stuff_classes[category_id - len(thing_classes)]
        objects.append({"id": index, "class_name": class_name, "bbox": ann["bbox"]})

    relations = []
    for relation in entry.get("relations") or []:
        if not isinstance(relation, (list, tuple)) or len(relation) != 3:
            continue
        subject_id, object_id, predicate_id = (int(relation[0]), int(relation[1]), int(relation[2]))
        relations.append(
            {
                "subject_id": subject_id,
                "object_id": object_id,
                "predicate": predicate_classes[predicate_id],
            }
        )
    file_name = str(entry["file_name"])
    return {
        "image_id": _image_id(file_name),
        "image_path": file_name,
        "objects": objects,
        "relations": relations,
    }


def with_absolute_paths(items: List[Dict[str, Any]], coco_root: str) -> List[Dict[str, Any]]:
    root = os.path.abspath(coco_root)
    converted = []
    for item in items:
        relative = str(item["image_path"]).lstrip("/")
        converted.append({**item, "image_path": os.path.join(root, relative)})
    return converted


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)


def build_dicts(thing_classes: List[str], stuff_classes: List[str], predicate_classes: List[str]) -> Dict[str, Any]:
    label_to_idx = {"__background__": 0}
    for name in list(thing_classes) + list(stuff_classes):
        if name not in label_to_idx:
            label_to_idx[name] = len(label_to_idx)
    predicate_to_idx = {"__background__": 0}
    for name in predicate_classes:
        predicate_to_idx[name] = len(predicate_to_idx)
    return {
        "label_to_idx": label_to_idx,
        "predicate_to_idx": predicate_to_idx,
        "idx_to_label": {str(index): name for name, index in label_to_idx.items()},
        "idx_to_predicate": {str(index): name for name, index in predicate_to_idx.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PSG train and test scene graphs from OpenPSG")
    parser.add_argument("--input", required=True, help="OpenPSG JSON, typically psg_train_val.json")
    parser.add_argument("--coco_root", required=True, help="COCO image root that contains train2017/ and val2017/")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--test_list",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "psg_val2017_1000_file_names.txt"),
        help="One COCO relative path per line. These images become the test split.",
    )
    args = parser.parse_args()

    test_names = load_test_basenames(args.test_list)
    with open(args.input, "r", encoding="utf-8") as handle:
        root = json.load(handle)
    records = root.get("data")
    if not isinstance(records, list):
        raise ValueError(f"OpenPSG JSON must contain a data list: {args.input}")
    thing_classes = list(root.get("thing_classes") or [])
    stuff_classes = list(root.get("stuff_classes") or [])
    predicate_classes = list(root.get("predicate_classes") or [])
    if not thing_classes or not predicate_classes:
        raise ValueError("OpenPSG JSON is missing thing_classes or predicate_classes")

    train_items: List[Dict[str, Any]] = []
    test_items: List[Dict[str, Any]] = []
    for entry in records:
        file_name = entry.get("file_name")
        if not file_name or not entry.get("annotations"):
            continue
        graph = to_scene_graph(entry, thing_classes, stuff_classes, predicate_classes)
        if _basename(file_name) in test_names:
            test_items.append(graph)
        else:
            train_items.append(graph)

    output_dir = os.path.abspath(args.output_dir)
    write_json(os.path.join(output_dir, "psg_train_scene_graph.json"), train_items)
    write_json(os.path.join(output_dir, "psg_train_scene_graph_abs.json"), with_absolute_paths(train_items, args.coco_root))
    write_json(os.path.join(output_dir, "psg_val2017_test_scene_graph.json"), test_items)
    write_json(
        os.path.join(output_dir, "psg_val2017_test_scene_graph_abs.json"),
        with_absolute_paths(test_items, args.coco_root),
    )
    write_json(
        os.path.join(output_dir, "psg_for_acc_dicts.json"),
        build_dicts(thing_classes, stuff_classes, predicate_classes),
    )
    print(f"train images: {len(train_items)}")
    print(f"test images: {len(test_items)} (listed {len(test_names)})")
    print(f"wrote scene graphs and psg_for_acc_dicts.json under {output_dir}")


if __name__ == "__main__":
    main()
