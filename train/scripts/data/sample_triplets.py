#!/usr/bin/env python3
"""Sample triplets by predicate tier from VG150 or PSG scene graphs.

VG150 SGDet base predicates + OvDR base object classes.
PSG uses 40 base predicates. Flat triplets for build_prompts.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Set

DatasetName = Literal["vg150", "psg"]
DataSplit = Literal["train", "test"]
PredicateSplit = Literal["predcls", "sgdet"]
PredicateTier = Literal["base", "novel"]

# PredCls split; not used for SGDet training.
VG150_PREDICATE_CATEGORY_PREDCLS: Dict[str, str] = {
    "above": "base", "across": "novel", "against": "base", "along": "novel", "and": "novel",
    "at": "base", "attached to": "base", "behind": "base", "belonging to": "base", "between": "base",
    "carrying": "base", "covered in": "base", "covering": "base", "eating": "novel", "flying in": "novel",
    "for": "base", "from": "base", "growing on": "novel", "hanging from": "base", "has": "base",
    "holding": "base", "in": "base", "in front of": "base", "laying on": "novel", "looking at": "base",
    "lying on": "novel", "made of": "base", "mounted on": "novel", "near": "base", "of": "base",
    "on": "base", "on back of": "novel", "over": "base", "painted on": "novel", "parked on": "base",
    "part of": "novel", "playing": "base", "riding": "base", "says": "novel", "sitting on": "base",
    "standing on": "base", "to": "base", "under": "base", "using": "novel", "walking in": "novel",
    "walking on": "base", "watching": "base", "wearing": "base", "wears": "base", "with": "base",
}

# 15 SGDet novel predicates; others are base.
VG150_NOVEL_PREDICATES_SGDET: FrozenSet[str] = frozenset({
    "belonging to", "part of", "riding", "walking in", "in", "of", "painted on",
    "playing", "for", "walking on", "says", "attached to", "eating", "on", "wears",
})

# VG-SGG label_to_idx without background 0.
VG150_UNSEEN_OBJ_CAT_IDS: FrozenSet[int] = frozenset({
    9, 10, 11, 20, 22, 23, 26, 27, 28, 37, 38, 40, 41, 45, 52, 53, 54, 57, 58, 60,
    61, 64, 66, 74, 78, 87, 91, 95, 97, 99, 111, 112, 113, 115, 121, 124, 126, 127,
    134, 135, 136, 144, 145, 149, 150,
})

PSG_PREDICATES: List[str] = [
    "over", "in front of", "beside", "on", "in", "attached to", "hanging from",
    "on back of", "falling off", "going down", "painted on", "walking on", "running on",
    "crossing", "standing on", "lying on", "sitting on", "flying over", "jumping over",
    "jumping from", "wearing", "holding", "carrying", "looking at", "guiding", "kissing",
    "eating", "drinking", "feeding", "biting", "catching", "picking", "playing with",
    "chasing", "climbing", "cleaning", "playing", "touching", "pushing", "pulling",
    "opening", "cooking", "talking to", "throwing", "slicing", "driving", "riding",
    "parked on", "driving on", "about to hit", "kicking", "swinging", "entering",
    "exiting", "enclosing", "leaning on",
]
PSG_NOVEL_INDICES = (16, 23, 2, 14, 15, 26, 46, 4, 22, 1, 48, 37, 5, 11, 47, 12)


def load_unseen_object_class_names(vg_dict_path: str) -> FrozenSet[str]:
    with open(vg_dict_path, "r", encoding="utf-8") as handle:
        info = json.load(handle)
    label_to_idx: Dict[str, int] = info["label_to_idx"]
    names = {name for name, idx in label_to_idx.items() if int(idx) in VG150_UNSEEN_OBJ_CAT_IDS}
    return frozenset(names)


def load_psg_predicates(path: Optional[str]) -> List[str]:
    if not path:
        return list(PSG_PREDICATES)
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    names = list(data.get("predicates") or [])
    if len(names) != 56:
        raise ValueError(f"PSG needs 56 predicates, got {len(names)}: {path}")
    return names


def psg_predicate_category(names: List[str]) -> Dict[str, str]:
    novel = {names[index] for index in PSG_NOVEL_INDICES}
    mapping = {name: ("novel" if name in novel else "base") for name in names}
    n_novel = sum(value == "novel" for value in mapping.values())
    n_base = sum(value == "base" for value in mapping.values())
    if n_novel != 16 or n_base != 40:
        raise ValueError(f"PSG split must be 40 base + 16 novel, got base={n_base} novel={n_novel}")
    return mapping


def _norm_object_id(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def _detect_json_format(sample: Dict[str, Any]) -> str:
    if not isinstance(sample, dict):
        return "flat_triplet"
    relations = sample.get("relations")
    if isinstance(relations, list):
        return "scene_graph"
    if "subject" in sample and "object" in sample and "predicate" in sample:
        return "flat_triplet"
    return "flat_triplet"


def flatten_scene_graph(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flat: List[Dict[str, Any]] = []
    skipped = 0
    for item in data:
        id_to_obj = {}
        for obj in item.get("objects", []):
            oid = _norm_object_id(obj.get("id"))
            if oid is not None:
                id_to_obj[oid] = obj
        image_id = item.get("image_id")
        image_path = item.get("image_path", "")
        for rel in item.get("relations", []):
            sid = _norm_object_id(rel.get("subject_id"))
            oid = _norm_object_id(rel.get("object_id"))
            predicate = str(rel.get("predicate", "")).strip()
            subject_obj = id_to_obj.get(sid)
            object_obj = id_to_obj.get(oid)
            if not predicate or subject_obj is None or object_obj is None:
                skipped += 1
                continue
            flat.append({
                "id": len(flat),
                "image_id": image_id,
                "image_path": image_path,
                "predicate": predicate,
                "subject": {
                    "class_name": subject_obj.get("class_name", ""),
                    "bbox": subject_obj.get("bbox", []),
                },
                "object": {
                    "class_name": object_obj.get("class_name", ""),
                    "bbox": object_obj.get("bbox", []),
                },
            })
    print(f"Flattened scene graph: {len(flat)} relations, skipped {skipped} invalid")
    return flat


def bbox_iou_xyxy(a: List[float], b: List[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1 + 1.0) * max(0.0, y2 - y1 + 1.0)
    area_a = max(0.0, float(a[2]) - float(a[0]) + 1.0) * max(0.0, float(a[3]) - float(a[1]) + 1.0)
    area_b = max(0.0, float(b[2]) - float(b[0]) + 1.0) * max(0.0, float(b[3]) - float(b[1]) + 1.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_sgdet_export(path: str) -> Dict[str, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        root = json.load(handle)
    images = root.get("images")
    if not isinstance(images, list):
        raise ValueError(f"Detector JSON must have images list: {path}")
    out: Dict[str, Dict[str, Any]] = {}
    for image in images:
        if isinstance(image, dict) and "image_id" in image:
            out[str(int(image["image_id"]))] = image
    return out


def _match_gt_to_det(det_objects: List[Dict[str, Any]], gt_objects: List[Dict[str, Any]], iou_threshold: float) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for gt_obj in gt_objects:
        gid = gt_obj.get("id")
        gt_box = gt_obj.get("bbox")
        if gid is None or not gt_box or len(gt_box) < 4:
            continue
        best_iou = 0.0
        best_det = None
        for det in det_objects:
            det_box = det.get("bbox")
            if not det_box or len(det_box) < 4:
                continue
            iou = bbox_iou_xyxy(det_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_det = int(det["det_id"])
        if best_det is not None and best_iou >= iou_threshold:
            mapping[int(gid)] = best_det
    return mapping


def flatten_scene_graph_with_detections(
    data: List[Dict[str, Any]],
    detections: Dict[str, Dict[str, Any]],
    iou_threshold: float,
) -> List[Dict[str, Any]]:
    """Keep GT labels; swap boxes for aligned detections (IoU + class match)."""
    flat: List[Dict[str, Any]] = []
    skipped = defaultdict(int)
    for item in data:
        image_id = item.get("image_id")
        record = detections.get(str(image_id))
        if record is None and image_id is not None:
            record = detections.get(str(int(image_id)))
        relations = item.get("relations", [])
        if record is None:
            skipped["no_detection"] += len(relations)
            continue
        gt_objects = item.get("objects", [])
        id_to_gt = {}
        for obj in gt_objects:
            oid = _norm_object_id(obj.get("id"))
            if oid is not None:
                id_to_gt[oid] = obj
        det_objects = record.get("objects") or []
        det_by_id = {int(obj["det_id"]): obj for obj in det_objects if "det_id" in obj}
        gt_to_det = _match_gt_to_det(det_objects, gt_objects, iou_threshold)
        for rel in relations:
            sid = _norm_object_id(rel.get("subject_id"))
            oid = _norm_object_id(rel.get("object_id"))
            predicate = str(rel.get("predicate", "")).strip()
            subject_gt = id_to_gt.get(sid)
            object_gt = id_to_gt.get(oid)
            if not predicate or subject_gt is None or object_gt is None:
                skipped["invalid"] += 1
                continue
            det_sid = gt_to_det.get(int(sid)) if sid is not None else None
            det_oid = gt_to_det.get(int(oid)) if oid is not None else None
            subject_det = det_by_id.get(det_sid) if det_sid is not None else None
            object_det = det_by_id.get(det_oid) if det_oid is not None else None
            if subject_det is None or object_det is None:
                skipped["no_align"] += 1
                continue
            subject_name = str(subject_gt.get("class_name", "")).strip()
            object_name = str(object_gt.get("class_name", "")).strip()
            if str(subject_det.get("pred_class", "")).strip() != subject_name:
                skipped["class_mismatch"] += 1
                continue
            if str(object_det.get("pred_class", "")).strip() != object_name:
                skipped["class_mismatch"] += 1
                continue
            subject_box = subject_det.get("bbox")
            object_box = object_det.get("bbox")
            if not subject_box or len(subject_box) < 4 or not object_box or len(object_box) < 4:
                skipped["invalid"] += 1
                continue
            flat.append({
                "id": len(flat),
                "image_id": image_id,
                "image_path": item.get("image_path", ""),
                "predicate": predicate,
                "subject": {"class_name": subject_name, "bbox": subject_box},
                "object": {"class_name": object_name, "bbox": object_box},
            })
    print(
        "Detection alignment done: "
        f"{len(flat)} rows; "
        + ", ".join(f"{key} {value}" for key, value in skipped.items())
    )
    return flat


def _is_base_predicate(predicate: str, dataset: DatasetName, predicate_split: PredicateSplit, psg_mapping: Optional[Dict[str, str]]) -> bool:
    if dataset == "psg":
        return psg_mapping[predicate] == "base"
    if predicate_split == "predcls":
        return VG150_PREDICATE_CATEGORY_PREDCLS.get(predicate) == "base"
    return predicate not in VG150_NOVEL_PREDICATES_SGDET


def _matches_tier(predicate: str, tier: PredicateTier, dataset: DatasetName, predicate_split: PredicateSplit, psg_mapping: Optional[Dict[str, str]]) -> bool:
    is_base = _is_base_predicate(predicate, dataset, predicate_split, psg_mapping)
    if dataset == "vg150" and predicate_split == "predcls" and predicate not in VG150_PREDICATE_CATEGORY_PREDCLS:
        return False
    if dataset == "psg" and predicate not in (psg_mapping or {}):
        return False
    return is_base if tier == "base" else not is_base


def _is_base_object_pair(item: Dict[str, Any], unseen_names: Set[str]) -> bool:
    subject = str((item.get("subject") or {}).get("class_name", "")).strip()
    obj = str((item.get("object") or {}).get("class_name", "")).strip()
    return bool(subject and obj and subject not in unseen_names and obj not in unseen_names)


def _unique_key(item: Dict[str, Any]) -> str:
    subject = item["subject"]
    obj = item["object"]
    return str((
        item["image_id"],
        item["predicate"],
        subject["class_name"],
        tuple(subject["bbox"]),
        obj["class_name"],
        tuple(obj["bbox"]),
    ))


def sample_triplets(
    data: List[Dict[str, Any]],
    dataset: DatasetName,
    predicate_split: PredicateSplit,
    predicate_tier: PredicateTier,
    psg_mapping: Optional[Dict[str, str]],
    min_samples: int,
    seed: int,
    ovdr_compound: bool,
    unseen_names: Optional[FrozenSet[str]],
) -> List[Dict[str, Any]]:
    random.seed(seed)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen: Dict[str, Set[str]] = defaultdict(set)
    skipped_novel_object = 0
    for item in data:
        predicate = str(item.get("predicate", "")).strip()
        if not predicate or not _matches_tier(predicate, predicate_tier, dataset, predicate_split, psg_mapping):
            continue
        if ovdr_compound:
            if not _is_base_object_pair(item, set(unseen_names or ())):
                skipped_novel_object += 1
                continue
        key = _unique_key(item)
        if key not in seen[predicate]:
            grouped[predicate].append(item)
            seen[predicate].add(key)
    if ovdr_compound:
        print(f"Skipped unseen object classes: {skipped_novel_object}")
    print(f"Found {len(grouped)} {predicate_tier} predicates")
    sampled: List[Dict[str, Any]] = []
    for predicate, items in grouped.items():
        if len(items) >= min_samples:
            chosen = random.sample(items, min_samples)
            print(f"Predicate '{predicate}': {len(items)} rows, sampling {min_samples}")
        else:
            chosen = items
            print(f"Predicate '{predicate}': {len(items)} rows, keeping all")
        sampled.extend(chosen)
    print(f"Sampling done: {len(sampled)} rows")
    return sampled


def load_input(
    path: str,
    dataset: DatasetName,
    split: DataSplit,
    detector_json: Optional[str],
    iou_threshold: float,
) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty JSON array: {path}")
    fmt = _detect_json_format(data[0])
    if fmt != "scene_graph":
        return data
    if dataset == "psg" and split == "test":
        if not detector_json:
            raise ValueError("PSG test split requires --detector_json")
        detections = load_sgdet_export(detector_json)
        return flatten_scene_graph_with_detections(data, detections, iou_threshold)
    return flatten_scene_graph(data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample VG150/PSG triplets by predicate tier")
    parser.add_argument("--dataset", choices=["vg150", "psg"], required=True)
    parser.add_argument("--input_file", required=True, help="VG150 flat triplets or PSG scene-graph JSON")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--predicate_split", choices=["predcls", "sgdet"], default="sgdet")
    parser.add_argument("--predicate_tier", choices=["base", "novel"], default="base")
    parser.add_argument("--min_samples", type=int, default=3000, help="Max rows per predicate")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--ovdr_compound",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="vg150: both endpoints base object classes (PSG ignores); disable with --no-ovdr_compound",
    )
    parser.add_argument("--vg_dict", default="", help="VG-SGG-dicts JSON (required for OvDR)")
    parser.add_argument("--psg_predicates_json", default="", help="Override built-in 56 PSG predicates")
    parser.add_argument("--detector_json", default="", help="Detector export when PSG split=test")
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset: DatasetName = args.dataset
    if args.split == "test" and dataset != "psg":
        raise ValueError("--split test is PSG-only today")
    ovdr = bool(args.ovdr_compound) and dataset == "vg150"
    if args.ovdr_compound and dataset != "vg150":
        print("PSG ignores OvDR object filter")
    unseen = None
    if ovdr:
        if not args.vg_dict or not os.path.isfile(args.vg_dict):
            raise FileNotFoundError("OvDR needs --vg_dict pointing to VG-SGG-dicts JSON")
        unseen = load_unseen_object_class_names(args.vg_dict)
        print(f"Unseen object classes: {len(unseen)}")
    psg_mapping = None
    if dataset == "psg":
        psg_mapping = psg_predicate_category(load_psg_predicates(args.psg_predicates_json or None))
    rows = load_input(
        args.input_file,
        dataset,
        args.split,
        args.detector_json or None,
        args.iou_threshold,
    )
    sampled = sample_triplets(
        rows,
        dataset,
        args.predicate_split,
        args.predicate_tier,
        psg_mapping,
        args.min_samples,
        args.seed,
        ovdr,
        unseen,
    )
    output_dir = os.path.dirname(os.path.abspath(args.output_file))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as handle:
        json.dump(sampled, handle, ensure_ascii=False)
    print(f"Wrote {args.output_file}, {len(sampled)} rows")


if __name__ == "__main__":
    main()
