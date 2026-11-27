"""PredCls recall: class triplets plus box IoU, split into all / base / novel."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def norm_id(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text
    return value


def norm_image_id(value: Any) -> Any:
    return norm_id(value)


def norm_predicate(value: Any) -> str:
    return "" if value is None else str(value).strip()


def bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def load_gt(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    edges: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    objects: Dict[Any, Dict[Any, str]] = defaultdict(dict)
    boxes: Dict[Any, Dict[Any, Tuple[float, float, float, float]]] = defaultdict(dict)
    for item in data:
        image_id = norm_image_id(item["image_id"])
        id_to_class: Dict[Any, str] = {}
        for obj in item.get("objects") or []:
            object_id = norm_id(obj.get("id"))
            class_name = str(obj.get("class_name", "")).strip()
            if object_id is not None and class_name:
                id_to_class[object_id] = class_name
            bbox = obj.get("bbox")
            if object_id is not None and bbox and len(bbox) >= 4:
                boxes[image_id][object_id] = tuple(float(bbox[i]) for i in range(4))
        objects[image_id] = id_to_class
        for relation in item.get("relations") or []:
            subject_id = norm_id(relation.get("subject_id"))
            object_id = norm_id(relation.get("object_id"))
            predicate = norm_predicate(relation.get("predicate"))
            subject_class = id_to_class.get(subject_id, "")
            object_class = id_to_class.get(object_id, "")
            if not predicate or not subject_class or not object_class:
                continue
            edges[image_id].append(
                {
                    "sid": subject_id,
                    "oid": object_id,
                    "pred_n": predicate,
                    "s_cls": subject_class,
                    "o_cls": object_class,
                    "has_boxes": subject_id in boxes[image_id] and object_id in boxes[image_id],
                    "sub_box": boxes[image_id].get(subject_id),
                    "obj_box": boxes[image_id].get(object_id),
                }
            )
    return dict(edges), dict(objects), dict(boxes)


def load_candidates(path: str) -> Dict[Any, List[Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw = payload.get("per_image_all_candidates") or payload.get("per_image_candidates")
    if not raw:
        raise KeyError("Stage3 JSON has no per_image_all_candidates")
    grouped: Dict[Any, List[Dict[str, Any]]] = {}
    for key, rows in raw.items():
        image_id = norm_image_id(key)
        grouped.setdefault(image_id, []).extend(rows)
    return grouped


def matches(pred: Dict[str, Any], edge: Dict[str, Any], boxes, obj_map, iou_threshold: float) -> bool:
    subject_id = norm_id(pred.get("subject_id"))
    object_id = norm_id(pred.get("object_id"))
    predicate = norm_predicate(pred.get("predicted_predicate") or pred.get("predicate"))
    if subject_id is None or object_id is None or predicate != edge["pred_n"]:
        return False
    if obj_map.get(subject_id, "") != edge["s_cls"] or obj_map.get(object_id, "") != edge["o_cls"]:
        return False
    if edge.get("has_boxes"):
        pred_subject = boxes.get(subject_id)
        pred_object = boxes.get(object_id)
        if pred_subject is None or pred_object is None:
            return False
        if bbox_iou(pred_subject, edge["sub_box"]) < iou_threshold:
            return False
        if bbox_iou(pred_object, edge["obj_box"]) < iou_threshold:
            return False
        return True
    return (subject_id, object_id) == (edge["sid"], edge["oid"])


def _matched(topk, edges, boxes, obj_map, iou_threshold: float) -> Set[int]:
    hit: Set[int] = set()
    for index, edge in enumerate(edges):
        for pred in topk:
            if matches(pred, edge, boxes, obj_map, iou_threshold):
                hit.add(index)
                break
    return hit


def recall_at_k(candidates, edges, objects, boxes, category: Dict[str, str], k: int, iou_threshold: float) -> Dict[str, Any]:
    totals = {name: [0, 0] for name in ("all", "base", "novel")}
    macro = {name: [0.0, 0] for name in ("all", "base", "novel")}
    image_ids = sorted(set(candidates) | set(edges), key=lambda item: str(item))
    for image_id in image_ids:
        gt_edges = edges.get(image_id) or []
        if not gt_edges:
            continue
        ranked = sorted(candidates.get(image_id) or [], key=lambda row: float(row.get("similarity", 0.0)), reverse=True)
        topk = ranked[: min(k, len(ranked))]
        hit = _matched(topk, gt_edges, boxes.get(image_id, {}), objects.get(image_id, {}), iou_threshold)
        groups = {
            "all": set(range(len(gt_edges))),
            "base": {i for i, edge in enumerate(gt_edges) if category.get(edge["pred_n"], "base") == "base"},
            "novel": {i for i, edge in enumerate(gt_edges) if category.get(edge["pred_n"], "base") == "novel"},
        }
        for name, indexes in groups.items():
            if not indexes and name != "all":
                continue
            recalled = len(hit & indexes) if name != "all" else len(hit)
            denom = len(gt_edges) if name == "all" else len(indexes)
            if denom == 0:
                continue
            totals[name][0] += recalled
            totals[name][1] += denom
            macro[name][0] += recalled / denom
            macro[name][1] += 1
    def overall(name: str) -> float:
        hit, denom = totals[name]
        return hit / denom if denom else 0.0

    def average(name: str) -> float:
        total, count = macro[name]
        return total / count if count else 0.0

    return {
        "k": k,
        "R": average("all"),
        "R_base": average("base"),
        "R_novel": average("novel"),
        "micro_R": overall("all"),
        "micro_R_base": overall("base"),
        "micro_R_novel": overall("novel"),
        "images": macro["all"][1],
    }


def mean_recall_at_k(candidates, edges, objects, boxes, predicates: Sequence[str], category: Dict[str, str], k: int, iou_threshold: float) -> Dict[str, Any]:
    per_image: Dict[str, List[float]] = {name: [] for name in predicates}
    for image_id, gt_edges in edges.items():
        if not gt_edges:
            continue
        ranked = sorted(candidates.get(image_id) or [], key=lambda row: float(row.get("similarity", 0.0)), reverse=True)
        topk = ranked[: min(k, len(ranked))]
        hit = _matched(topk, gt_edges, boxes.get(image_id, {}), objects.get(image_id, {}), iou_threshold)
        by_predicate: Dict[str, List[int]] = defaultdict(list)
        for index, edge in enumerate(gt_edges):
            if edge["pred_n"] in per_image:
                by_predicate[edge["pred_n"]].append(index)
        for predicate, indexes in by_predicate.items():
            per_image[predicate].append(sum(index in hit for index in indexes) / len(indexes))
    recalls = []
    base_recalls = []
    novel_recalls = []
    for predicate in predicates:
        values = per_image[predicate]
        score = sum(values) / len(values) if values else 0.0
        recalls.append(score)
        (novel_recalls if category.get(predicate) == "novel" else base_recalls).append(score)
    return {
        "k": k,
        "mR": sum(recalls) / len(predicates) if predicates else 0.0,
        "mR_base": sum(base_recalls) / len(base_recalls) if base_recalls else 0.0,
        "mR_novel": sum(novel_recalls) / len(novel_recalls) if novel_recalls else 0.0,
    }


def evaluate(stage3_path: str, gt_path: str, predicates: Sequence[str], category: Dict[str, str], ks: Sequence[int], iou_threshold: float = 0.5) -> Dict[str, Any]:
    candidates = load_candidates(stage3_path)
    edges, objects, boxes = load_gt(gt_path)
    report = {"stage3_file": os.path.abspath(stage3_path), "gt_file": os.path.abspath(gt_path), "iou_threshold": iou_threshold, "by_k": {}}
    for k in ks:
        report["by_k"][str(k)] = {
            "recall": recall_at_k(candidates, edges, objects, boxes, category, k, iou_threshold),
            "mean_recall": mean_recall_at_k(candidates, edges, objects, boxes, predicates, category, k, iou_threshold),
        }
    return report
