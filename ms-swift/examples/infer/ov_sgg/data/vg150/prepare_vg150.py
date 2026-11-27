#!/usr/bin/env python3
"""Turn VG150 HDF5 annotations into the scene graphs used by inference.

The box conversion follows the corrected RAHP export: boxes are stored as
center-size in a 1024 canvas, scaled by max(width, height) / 1024, then
converted to xyxy pixels. Split 0 is train and split 2 is test. The four
corrupted Visual Genome images are dropped so the remaining rows stay aligned
with the HDF5 index.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

BOX_SCALE = 1024
CORRUPTED_IMAGES = {"1592.jpg", "1722.jpg", "4616.jpg", "4617.jpg"}


def load_vocab(dict_file: str) -> Tuple[List[str], List[str], Dict[str, Any]]:
    with open(dict_file, "r", encoding="utf-8") as handle:
        info = json.load(handle)
    info["label_to_idx"]["__background__"] = 0
    info["predicate_to_idx"]["__background__"] = 0
    if "attribute_to_idx" in info:
        info["attribute_to_idx"]["__background__"] = 0
    classes = sorted(info["label_to_idx"], key=lambda name: info["label_to_idx"][name])
    predicates = sorted(info["predicate_to_idx"], key=lambda name: info["predicate_to_idx"][name])
    return classes, predicates, info


def load_images(image_file: str) -> List[Dict[str, Any]]:
    with open(image_file, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    kept = []
    for record in records:
        basename = f"{record['image_id']}.jpg"
        if basename in CORRUPTED_IMAGES:
            continue
        kept.append(record)
    return kept


def resolve_image(image_root: str, filename: str) -> str:
    candidates = [
        os.path.join(image_root, filename),
        os.path.join(image_root, "VG_100K", filename),
        os.path.join(image_root, "VG_100K_2", filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return os.path.abspath(candidates[1])


def box_to_xyxy(box: Sequence[float], width: int, height: int) -> List[int]:
    cx, cy, box_w, box_h = (float(value) for value in box)
    scale = max(width, height) / float(BOX_SCALE)
    cx *= scale
    cy *= scale
    box_w *= scale
    box_h *= scale
    x_min = max(0.0, min(cx - box_w / 2.0, width))
    y_min = max(0.0, min(cy - box_h / 2.0, height))
    x_max = max(0.0, min(cx + box_w / 2.0, width))
    y_max = max(0.0, min(cy + box_h / 2.0, height))
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    return [int(round(x_min)), int(round(y_min)), int(round(x_max)), int(round(y_max))]


def extract_images(
    h5_path: str,
    classes: Sequence[str],
    predicates: Sequence[str],
    image_records: Sequence[Dict[str, Any]],
    image_root: str,
) -> Tuple[List[Dict[str, Any]], int]:
    roi = h5py.File(h5_path, "r")
    try:
        data_split = roi["split"][:]
        if len(image_records) != len(data_split):
            raise ValueError(
                f"image_data.json has {len(image_records)} images after dropping corrupted files, "
                f"but the HDF5 split has {len(data_split)} rows"
            )
        labels = roi["labels"][:, 0]
        boxes = roi["boxes_1024"][:]
        relations = roi["relationships"][:]
        relation_predicates = roi["predicates"][:, 0]
        first_box = roi["img_to_first_box"][:]
        last_box = roi["img_to_last_box"][:]
        first_rel = roi["img_to_first_rel"][:]
        last_rel = roi["img_to_last_rel"][:]

        images = []
        missing = 0
        for index, record in enumerate(image_records):
            filename = f"{record['image_id']}.jpg"
            image_path = resolve_image(image_root, filename)
            if not os.path.isfile(image_path):
                missing += 1
            width, height = int(record["width"]), int(record["height"])
            obj_start, obj_end = int(first_box[index]), int(last_box[index])
            rel_start, rel_end = int(first_rel[index]), int(last_rel[index])
            objects = []
            if obj_start >= 0:
                for local_id, box in enumerate(boxes[obj_start : obj_end + 1]):
                    class_id = int(labels[obj_start + local_id])
                    objects.append(
                        {
                            "id": local_id,
                            "class_name": classes[class_id],
                            "bbox": box_to_xyxy(box, width, height),
                        }
                    )
            scene_relations = []
            if obj_start >= 0 and rel_start >= 0 and rel_end >= 0:
                local_pairs = relations[rel_start : rel_end + 1] - obj_start
                predicate_ids = relation_predicates[rel_start : rel_end + 1]
                for pair, predicate_id in zip(local_pairs, predicate_ids):
                    subject_id, object_id = int(pair[0]), int(pair[1])
                    predicate_id = int(predicate_id)
                    if subject_id < 0 or object_id < 0 or subject_id >= len(objects) or object_id >= len(objects):
                        continue
                    if predicate_id <= 0 or predicate_id >= len(predicates):
                        continue
                    scene_relations.append(
                        {
                            "subject_id": subject_id,
                            "object_id": object_id,
                            "predicate": predicates[predicate_id],
                        }
                    )
            images.append(
                {
                    "image_id": int(record["image_id"]),
                    "image_path": image_path,
                    "split": int(data_split[index]),
                    "objects": objects,
                    "relations": scene_relations,
                }
            )
        return images, missing
    finally:
        roi.close()


def flat_triplets(images: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    uid = 0
    for image in images:
        objects = {obj["id"]: obj for obj in image["objects"]}
        for relation in image["relations"]:
            subject = objects.get(relation["subject_id"])
            target = objects.get(relation["object_id"])
            if subject is None or target is None:
                continue
            rows.append(
                {
                    "id": uid,
                    "image_id": image["image_id"],
                    "image_path": image["image_path"],
                    "predicate": relation["predicate"],
                    "subject": {"class_name": subject["class_name"], "bbox": subject["bbox"]},
                    "object": {"class_name": target["class_name"], "bbox": target["bbox"]},
                }
            )
            uid += 1
    return rows


def scene_graphs(images: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "image_id": image["image_id"],
            "image_path": image["image_path"],
            "objects": image["objects"],
            "relations": image["relations"],
        }
        for image in images
        if image["objects"]
    ]


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VG150 train and test scene graphs from VG-SGG HDF5")
    parser.add_argument("--h5", required=True, help="VG-SGG-with-attri.h5")
    parser.add_argument("--dict_file", required=True, help="VG-SGG-dicts-with-attri.json")
    parser.add_argument("--image_data", required=True, help="Visual Genome image_data.json")
    parser.add_argument("--image_root", required=True, help="Directory that contains VG_100K/ and VG_100K_2/, or the images themselves")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    classes, predicates, info = load_vocab(args.dict_file)
    records = load_images(args.image_data)
    images, missing = extract_images(args.h5, classes, predicates, records, args.image_root)
    train = [image for image in images if image["split"] == 0]
    test = [image for image in images if image["split"] == 2]
    output_dir = os.path.abspath(args.output_dir)
    write_json(os.path.join(output_dir, "vg150_train_scene_graph.json"), scene_graphs(train))
    write_json(os.path.join(output_dir, "vg150_test_scene_graph.json"), scene_graphs(test))
    write_json(os.path.join(output_dir, "vg150_train_triplets.json"), flat_triplets(train))
    write_json(os.path.join(output_dir, "vg150_test_triplets.json"), flat_triplets(test))
    write_json(
        os.path.join(output_dir, "vg150_dicts.json"),
        {"label_to_idx": info["label_to_idx"], "predicate_to_idx": info["predicate_to_idx"]},
    )
    print(f"train images: {len(scene_graphs(train))}  triplets: {len(flat_triplets(train))}")
    print(f"test images: {len(scene_graphs(test))}  triplets: {len(flat_triplets(test))}")
    print(f"missing image files: {missing}")
    print(f"wrote scene graphs, triplets, and vg150_dicts.json under {output_dir}")


if __name__ == "__main__":
    main()
