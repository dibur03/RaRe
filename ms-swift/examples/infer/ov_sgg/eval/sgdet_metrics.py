"""SGDet evaluation with the Scene-Graph-Benchmark recall definition."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from configs.psg import canonical_object_name
from eval.benchmark import SGMeanRecall, SGNGMeanRecall, SGNoGraphConstraintRecall, SGRecall
from sgdet.io import load_detector_export


def load_label_dicts(path: str) -> Tuple[Dict[str, int], Dict[str, int], List[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        info = json.load(handle)
    label_to_idx = dict(info["label_to_idx"])
    predicate_to_idx = dict(info["predicate_to_idx"])
    ind_to_predicates = [""] * (max(predicate_to_idx.values()) + 1)
    for name, index in predicate_to_idx.items():
        ind_to_predicates[index] = name
    return label_to_idx, predicate_to_idx, ind_to_predicates


def _class_index(name: str, label_to_idx: Dict[str, int]) -> int:
    text = str(name).strip()
    if text in label_to_idx:
        return label_to_idx[text]
    aliased = canonical_object_name(text)
    if aliased in label_to_idx:
        return label_to_idx[aliased]
    raise KeyError(f"object class {text!r} is not in the label dictionary")


def _xyxy(bbox: Sequence[float]) -> np.ndarray:
    return np.asarray(bbox[:4], dtype=np.float32)


def _gt_arrays(image: Dict[str, Any], label_to_idx: Dict[str, int], predicate_to_idx: Dict[str, int]):
    objects = sorted(image["objects"], key=lambda obj: obj["id"])
    id_to_idx = {obj["id"]: index for index, obj in enumerate(objects)}
    boxes = np.zeros((len(objects), 4), dtype=np.float32)
    classes = np.zeros((len(objects),), dtype=np.int64)
    for obj in objects:
        index = id_to_idx[obj["id"]]
        boxes[index] = _xyxy(obj["bbox"])
        classes[index] = _class_index(obj["class_name"], label_to_idx)
    rows = []
    for relation in image.get("relations") or []:
        if relation["subject_id"] not in id_to_idx or relation["object_id"] not in id_to_idx:
            continue
        predicate = str(relation["predicate"]).strip()
        predicate_index = predicate_to_idx[predicate]
        if predicate_index == 0:
            continue
        rows.append([id_to_idx[relation["subject_id"]], id_to_idx[relation["object_id"]], predicate_index])
    relations = np.asarray(rows, dtype=np.int64) if rows else np.zeros((0, 3), dtype=np.int64)
    return boxes, classes, relations


def _pair_scores(candidates: List[dict], predicate_to_idx: Dict[str, int]) -> Dict[Tuple[int, int], np.ndarray]:
    width = max(predicate_to_idx.values())
    scores: Dict[Tuple[int, int], np.ndarray] = {}
    for row in candidates:
        if row.get("subject_id") is None or row.get("object_id") is None:
            continue
        key = (int(row["subject_id"]), int(row["object_id"]))
        if key not in scores:
            scores[key] = np.full((width + 1,), -1.0e9, dtype=np.float32)
            scores[key][0] = 0.0
        predicate = str(row.get("predicted_predicate", "")).strip()
        if predicate not in predicate_to_idx:
            continue
        index = predicate_to_idx[predicate]
        if 0 < index <= width and float(row.get("similarity", 0.0)) > scores[key][index]:
            scores[key][index] = np.float32(row["similarity"])
    return scores


def _relation_arrays(objects: List[dict], pair_list: List[dict], pair_scores: Dict[Tuple[int, int], np.ndarray], width: int):
    det_to_idx = {int(obj["det_id"]): index for index, obj in enumerate(objects)}
    subject_index, object_index, keys = [], [], []
    for pair in pair_list:
        try:
            subject_id = int(pair["subject_det_id"])
            object_id = int(pair["object_det_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if subject_id not in det_to_idx or object_id not in det_to_idx:
            continue
        subject_index.append(det_to_idx[subject_id])
        object_index.append(det_to_idx[object_id])
        keys.append((subject_id, object_id))
    if not keys:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, width + 1), dtype=np.float32)
    inds = np.stack([np.asarray(subject_index), np.asarray(object_index)], axis=1).astype(np.int64)
    rel_scores = np.zeros((len(keys), width + 1), dtype=np.float32)
    for row, key in enumerate(keys):
        vector = pair_scores.get(key)
        if vector is None:
            rel_scores[row, 0] = 0.0
            rel_scores[row, 1:] = -1.0e9
        else:
            rel_scores[row] = vector
    return inds, rel_scores


def _candidates_by_image(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw = payload.get("per_image_all_candidates") or {}
    return {str(key): value for key, value in raw.items()}


def _split_mean(names: Sequence[str], values: Sequence[float], collected: Sequence[Sequence[float]], category: Dict[str, str]) -> Dict[str, float]:
    buckets = {"base": [], "novel": []}
    for index, name in enumerate(names):
        if not collected[index + 1]:
            continue
        buckets["novel" if category.get(name) == "novel" else "base"].append(float(values[index]))
    return {key: (float(np.mean(items)) if items else 0.0) for key, items in buckets.items()}


def evaluate_sgdet(
    gt_path: str,
    stage3_path: str,
    detector_json: str,
    dict_path: str,
    category: Dict[str, str],
    iou_threshold: float = 0.5,
    pair_source: str = "topk_pairs",
) -> Dict[str, Any]:
    label_to_idx, predicate_to_idx, ind_to_predicates = load_label_dicts(dict_path)
    with open(gt_path, "r", encoding="utf-8") as handle:
        images = json.load(handle)
    detector = load_detector_export(detector_json)
    candidates = _candidates_by_image(stage3_path)
    width = max(predicate_to_idx.values())
    num_rel = width + 1
    mode = "sgdet"
    result: Dict[str, Any] = {}
    evaluator = {
        "recall": SGRecall(result),
        "nog": SGNoGraphConstraintRecall(result),
        "mean": SGMeanRecall(result, num_rel, ind_to_predicates, print_detail=False),
        "ng_mean": SGNGMeanRecall(result, num_rel, ind_to_predicates, print_detail=False),
    }
    for item in evaluator.values():
        item.register_container(mode)
    global_container = {"mode": mode, "iou_thres": iou_threshold, "num_rel_category": num_rel}
    used = 0
    for image in images:
        boxes, classes, relations = _gt_arrays(image, label_to_idx, predicate_to_idx)
        if relations.shape[0] == 0:
            continue
        record = detector.get(str(image["image_id"])) or detector.get(str(int(image["image_id"])))
        if not record:
            continue
        objects = sorted(record.get("objects") or [], key=lambda obj: int(obj["det_id"]))
        if len(objects) < 2:
            continue
        pred_boxes = np.stack([_xyxy(obj["bbox"]) for obj in objects], axis=0)
        pred_classes = np.asarray([_class_index(obj.get("pred_class", ""), label_to_idx) for obj in objects], dtype=np.int64)
        obj_scores = np.asarray([float(obj.get("pred_score", 1.0)) for obj in objects], dtype=np.float32)
        image_key = str(image["image_id"])
        pair_scores = _pair_scores(candidates.get(image_key) or candidates.get(str(int(image["image_id"]))) or [], predicate_to_idx)
        pred_rel_inds, rel_scores = _relation_arrays(objects, record.get(pair_source) or [], pair_scores, width)
        if pred_rel_inds.shape[0] == 0:
            continue
        local = {
            "gt_boxes": boxes,
            "gt_classes": classes,
            "gt_rels": relations,
            "pred_boxes": pred_boxes,
            "pred_classes": pred_classes,
            "obj_scores": obj_scores,
            "pred_rel_inds": pred_rel_inds,
            "rel_scores": rel_scores,
        }
        evaluator["recall"].calculate_recall(global_container, local, mode)
        evaluator["nog"].calculate_recall(global_container, local, mode)
        evaluator["mean"].collect_mean_recall_items(global_container, local, mode)
        evaluator["ng_mean"].collect_mean_recall_items(global_container, local, mode)
        used += 1
    evaluator["mean"].calculate_mean_recall(mode)
    evaluator["ng_mean"].calculate_mean_recall(mode)
    names = ind_to_predicates[1:]
    summary = {"images": used, "iou_threshold": iou_threshold}
    for k in (20, 50, 100):
        recalls = result[mode + "_recall"][k]
        summary[f"R@{k}"] = float(np.mean(recalls)) if recalls else 0.0
        nog = result[mode + "_recall_nogc"][k]
        summary[f"ng_R@{k}"] = float(np.mean(nog)) if nog else 0.0
        summary[f"mR@{k}"] = float(result[mode + "_mean_recall"][k])
        summary[f"ng_mR@{k}"] = float(result[mode + "_ng_mean_recall"][k])
        split = _split_mean(names, result[mode + "_mean_recall_list"][k], result[mode + "_mean_recall_collect"][k], category)
        summary[f"mR@{k}_base"] = split["base"]
        summary[f"mR@{k}_novel"] = split["novel"]
    return summary
