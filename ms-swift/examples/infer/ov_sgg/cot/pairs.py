"""Build the object pairs that Stage2 describes."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from sgdet.io import load_json


def _gt_map(relations: Sequence[Dict[str, Any]]) -> Dict[tuple, List[str]]:
    mapped: Dict[tuple, List[str]] = {}
    for relation in relations:
        key = (relation.get("subject_id"), relation.get("object_id"))
        predicate = relation.get("predicate")
        if key[0] is None or key[1] is None or not predicate:
            continue
        mapped.setdefault(key, []).append(predicate)
    return mapped


def _index_images(images: Sequence[Dict[str, Any]]) -> Dict[Any, Dict[str, Any]]:
    indexed: Dict[Any, Dict[str, Any]] = {}
    for image in images:
        image_id = image["image_id"]
        indexed[image_id] = image
        indexed[str(image_id)] = image
        if isinstance(image_id, str) and image_id.lstrip("-").isdigit():
            indexed[int(image_id)] = image
    return indexed


def predcls_pairs(images: Sequence[Dict[str, Any]], ranked_predicates: Sequence[str]) -> List[Dict[str, Any]]:
    ranking = list(ranked_predicates)
    pairs = []
    for image in images:
        objects = image.get("objects") or []
        if len(objects) < 2:
            continue
        gt = _gt_map(image.get("relations") or [])
        for subject in objects:
            for object_item in objects:
                if subject.get("id") == object_item.get("id"):
                    continue
                gt_predicates = gt.get((subject.get("id"), object_item.get("id")), [])
                pairs.append(
                    {
                        "image_id": image["image_id"],
                        "image_path": image.get("image_path"),
                        "subject_id": subject.get("id"),
                        "object_id": object_item.get("id"),
                        "subject": subject.get("class_name"),
                        "object": object_item.get("class_name"),
                        "subject_obj": subject,
                        "object_obj": object_item,
                        "ranked_predicates": ranking,
                        "gt_predicates": gt_predicates,
                    }
                )
    return pairs


def sgdet_pairs(
    images: Sequence[Dict[str, Any]],
    detector_json: str,
    predicates: Sequence[str],
    pair_source: str,
    ranked_k: int,
) -> List[Dict[str, Any]]:
    with open(detector_json, "r", encoding="utf-8") as handle:
        root = json.load(handle)
    by_image = _index_images(images)
    pairs = []
    for record in root.get("images") or []:
        image = by_image.get(record.get("image_id"))
        if image is None:
            continue
        objects = {}
        for obj in record.get("objects") or []:
            try:
                det_id = int(obj["det_id"])
                bbox = obj["bbox"]
            except (KeyError, TypeError, ValueError):
                continue
            if not isinstance(bbox, list) or len(bbox) < 4:
                continue
            objects[det_id] = {
                "id": det_id,
                "class_name": str(obj.get("pred_class", "")).strip(),
                "bbox": bbox,
            }
        seen = set()
        for pair in record.get(pair_source) or []:
            try:
                subject_id = int(pair["subject_det_id"])
                object_id = int(pair["object_det_id"])
            except (KeyError, TypeError, ValueError):
                continue
            if subject_id == object_id or (subject_id, object_id) in seen:
                continue
            if subject_id not in objects or object_id not in objects:
                continue
            seen.add((subject_id, object_id))
            ranking = []
            top = str(pair.get("top_predicate", "")).strip()
            if top and top not in {"[UNK]", "__background__", "background"}:
                ranking.append(top)
            for name in predicates:
                if name not in ranking:
                    ranking.append(name)
                if len(ranking) >= ranked_k:
                    break
            pairs.append(
                {
                    "image_id": record.get("image_id"),
                    "image_path": image.get("image_path"),
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "subject": objects[subject_id]["class_name"],
                    "object": objects[object_id]["class_name"],
                    "subject_obj": objects[subject_id],
                    "object_obj": objects[object_id],
                    "ranked_predicates": ranking or ["no relation"],
                    "gt_predicates": [],
                }
            )
    return pairs
