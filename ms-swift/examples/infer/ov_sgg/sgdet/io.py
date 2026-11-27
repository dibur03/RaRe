"""Read a detector scene-graph export and align detection boxes to ground truth."""

from __future__ import annotations

import gzip
import json
import os
from typing import Any, Dict, List, Tuple


def load_json(path: str) -> Any:
    """Load JSON from .json or .json.gz (same schema)."""
    resolved = os.path.abspath(path)
    if resolved.endswith(".gz"):
        with gzip.open(resolved, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with open(resolved, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_detector_export(path: str) -> Dict[str, Dict[str, Any]]:
    """Return str(image_id) -> one image record."""
    root = load_json(path)
    images = root.get("images")
    if not isinstance(images, list):
        raise ValueError(f"detector JSON must contain an images list: {path!r}")
    out: Dict[str, Dict[str, Any]] = {}
    for image in images:
        if not isinstance(image, dict) or "image_id" not in image:
            continue
        out[str(int(image["image_id"]))] = image
    return out


def bbox_iou_xyxy(a: List[float], b: List[float]) -> float:
    """xyxy IoU with the Scene-Graph-Benchmark TO_REMOVE=1 convention."""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1 + 1.0) * max(0.0, y2 - y1 + 1.0)
    area_a = max(0.0, float(a[2]) - float(a[0]) + 1.0) * max(0.0, float(a[3]) - float(a[1]) + 1.0)
    area_b = max(0.0, float(b[2]) - float(b[0]) + 1.0) * max(0.0, float(b[3]) - float(b[1]) + 1.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def map_det_to_gt_id(
    det_objects: List[Dict[str, Any]],
    gt_objects: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
) -> Dict[int, int]:
    """Map each det_id to the GT object id with the highest IoU, if it clears the threshold."""
    out: Dict[int, int] = {}
    for det in det_objects:
        det_id = int(det["det_id"])
        det_box = det.get("bbox")
        if not det_box or len(det_box) < 4:
            continue
        best_iou = 0.0
        best_gt = None
        for gt in gt_objects:
            gt_id = gt.get("id")
            gt_box = gt.get("bbox")
            if gt_id is None or not gt_box or len(gt_box) < 4:
                continue
            iou = bbox_iou_xyxy(det_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt = int(gt_id)
        if best_gt is not None and best_iou >= float(iou_threshold):
            out[det_id] = best_gt
    return out


def build_gt_relations_map_det(
    det_ids: List[int],
    det_to_gt: Dict[int, int],
    gt_relations_map: Dict[Tuple[Any, Any], List[str]],
) -> Dict[Tuple[Any, Any], List[str]]:
    """(det_s, det_o) -> predicates of the aligned GT pair."""
    mapped: Dict[Tuple[Any, Any], List[str]] = {}
    for subject_id in det_ids:
        for object_id in det_ids:
            if subject_id == object_id:
                continue
            gt_subject = det_to_gt.get(subject_id)
            gt_object = det_to_gt.get(object_id)
            if gt_subject is None or gt_object is None:
                continue
            predicates = gt_relations_map.get((gt_subject, gt_object))
            if predicates:
                mapped[(subject_id, object_id)] = list(predicates)
    return mapped
