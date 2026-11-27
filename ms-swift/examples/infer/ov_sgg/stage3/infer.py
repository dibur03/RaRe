#!/usr/bin/env python3
"""Stage3 relation scoring for PredCls and SGDet.

The query is the full Stage2 CoT text. Each predicate is scored by the maximum
cosine similarity over its probe sentences, then z-scored inside the pair.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Process, Queue, Manager
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bootstrap import install

install()

import torch

from configs.datasets import dataset_spec
from configs.infer import (
    INFER_BATCH_SIZE,
    MAX_BATCH_SIZE,
    SGDET_COT_IOU,
    SGDET_PAIR_SOURCE,
)
from priors.so_prior import load_so_pair_prior
from sgdet.io import build_gt_relations_map_det, load_detector_export, map_det_to_gt_id
from stage3.cot_io import image_id_variants, load_cot_map, lookup_cot
from stage3.engine import attention_impl, build_engine, embed_texts
from stage3.scoring import predicate_pack_to_device, score_queries
from stage3.templates import load_predicate_templates


def precompute_predicate_pack(engine, predicates: Sequence[str], templates_json: str) -> Dict[str, Any]:
    groups = load_predicate_templates(templates_json, predicates)
    texts: List[str] = []
    index_map: List[Tuple[int, int]] = []
    for predicate_index, group in enumerate(groups):
        for template_index, text in enumerate(group):
            texts.append(text)
            index_map.append((predicate_index, template_index))
    responses = embed_texts(engine, texts, chunk_size=PREDICATE_INFER_CHUNK)
    width = max(len(group) for group in groups)
    dim = len(responses[0].data[0].embedding)
    emb = torch.zeros(len(predicates), width, dim, dtype=torch.float32)
    mask = torch.zeros(len(predicates), width, dtype=torch.float32)
    for response, (predicate_index, template_index) in zip(responses, index_map):
        emb[predicate_index, template_index] = torch.tensor(response.data[0].embedding, dtype=torch.float32)
        mask[predicate_index, template_index] = 1.0
    return {"emb": emb, "mask": mask}


def collapse_pair_top1(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        groups[(row.get("subject_id"), row.get("object_id"))].append(row)
    collapsed = []
    for rows in groups.values():
        best = max(rows, key=lambda item: float(item.get("similarity", 0.0)))
        collapsed.append(
            {
                "subject_id": best.get("subject_id"),
                "object_id": best.get("object_id"),
                "subject": best.get("subject", ""),
                "object": best.get("object", ""),
                "predicted_predicate": best.get("predicted_predicate"),
                "similarity": float(best.get("similarity", 0.0)),
            }
        )
    return collapsed


def _gt_map(relations: List[Dict[str, Any]]) -> Dict[Tuple[Any, Any], List[str]]:
    mapped: Dict[Tuple[Any, Any], List[str]] = {}
    for relation in relations:
        key = (relation["subject_id"], relation["object_id"])
        mapped.setdefault(key, []).append(relation["predicate"])
    return mapped


def _iter_pairs(image, task: str, detector_images: Optional[Dict[str, Dict[str, Any]]]):
    objects = {obj["id"]: obj for obj in image["objects"]}
    gt_relations = _gt_map(image.get("relations") or [])
    if task == "predcls":
        ids = list(objects)
        pairs = [(left, right) for left in ids for right in ids if left != right]
        return objects, pairs, gt_relations, objects

    image_id = image["image_id"]
    record = None
    if detector_images is not None:
        record = detector_images.get(str(image_id))
        if record is None:
            record = detector_images.get(str(int(image_id)))
    if record is None:
        return None
    detected = {}
    for obj in sorted(record.get("objects") or [], key=lambda item: int(item["det_id"])):
        det_id = int(obj["det_id"])
        detected[det_id] = {
            "id": det_id,
            "class_name": str(obj.get("pred_class", "")).strip(),
            "bbox": obj.get("bbox"),
        }
    det_to_gt = map_det_to_gt_id(
        [{"det_id": int(obj["det_id"]), "bbox": obj.get("bbox")} for obj in record.get("objects") or []],
        list(objects.values()),
        iou_threshold=SGDET_COT_IOU,
    )
    aligned = build_gt_relations_map_det(list(detected), det_to_gt, gt_relations)
    pairs = []
    seen = set()
    for pair in record.get(SGDET_PAIR_SOURCE) or []:
        if not isinstance(pair, dict):
            continue
        subject_id, object_id = pair.get("subject_det_id"), pair.get("object_det_id")
        if subject_id is None or object_id is None:
            continue
        key = (int(subject_id), int(object_id))
        if key[0] == key[1] or key in seen or key[0] not in detected or key[1] not in detected:
            continue
        seen.add(key)
        pairs.append(key)
    return detected, pairs, aligned, objects, det_to_gt


def _lookup_for_pair(cot_map, image_id, task, subject_id, object_id, subject_obj, object_obj, gt_objects, det_to_gt):
    if task != "sgdet":
        return lookup_cot(
            cot_map,
            image_id,
            subject_id,
            object_id,
            str(subject_obj["class_name"]).strip(),
            str(object_obj["class_name"]).strip(),
        )
    description = lookup_cot(
        cot_map,
        image_id,
        subject_id,
        object_id,
        str(subject_obj["class_name"]).strip(),
        str(object_obj["class_name"]).strip(),
    )
    if description:
        return description
    gt_subject = det_to_gt.get(int(subject_id))
    gt_object = det_to_gt.get(int(object_id))
    subject_name = str(gt_objects[gt_subject]["class_name"]).strip() if gt_subject in gt_objects else str(subject_obj["class_name"])
    object_name = str(gt_objects[gt_object]["class_name"]).strip() if gt_object in gt_objects else str(object_obj["class_name"])
    return lookup_cot(
        cot_map,
        image_id,
        gt_subject if gt_subject is not None else subject_id,
        gt_object if gt_object is not None else object_id,
        subject_name,
        object_name,
    )


def process_shard(
    gpu_id: int,
    shard: List[Dict[str, Any]],
    model_path: str,
    adapter_path: Optional[str],
    stage2_file: str,
    predicates: Sequence[str],
    templates_json: str,
    task: str,
    detector_json: str,
    so_prior_json: str,
    so_prior_beta: float,
    result_queue,
    progress_queue,
) -> None:
    try:
        from swift.infer_engine import InferRequest

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(gpu_id)
        allow = set()
        for image in shard:
            allow |= image_id_variants(image.get("image_id"))
        cot_map = load_cot_map(stage2_file, allow)
        engine = build_engine(model_path, adapter_path, f"cuda:{gpu_id}")
        pack = precompute_predicate_pack(engine, predicates, templates_json)
        pack_dev = predicate_pack_to_device(pack, device, torch.float16)
        prior = None
        if so_prior_json and so_prior_beta > 0:
            prior = load_so_pair_prior(so_prior_json, predicates)
        detector_images = load_detector_export(detector_json) if task == "sgdet" else None

        pending_meta: List[Dict[str, Any]] = []
        pending_req: List[InferRequest] = []
        per_image: Dict[Any, List[Dict[str, Any]]] = {}
        missing = 0
        checked = 0

        def flush() -> None:
            nonlocal pending_meta, pending_req, missing
            if not pending_meta:
                return
            metas, requests = pending_meta, pending_req
            pending_meta, pending_req = [], []
            responses = engine.infer(requests)
            queries = torch.stack(
                [torch.tensor(response.data[0].embedding, dtype=torch.float16) for response in responses]
            ).to(device)
            boost = prior.batch_log_boost(metas, so_prior_beta, device, torch.float16) if prior is not None else None
            scored = score_queries(queries, pack_dev, predicates, boost)
            for meta, scores in zip(metas, scored):
                gt_predicates = meta["gt_relations"].get((meta["subject_id"], meta["object_id"]), [])
                for score in scores:
                    meta["bucket"].append(
                        {
                            "subject_id": meta["subject_id"],
                            "object_id": meta["object_id"],
                            "subject": meta["subject_obj"]["class_name"],
                            "object": meta["object_obj"]["class_name"],
                            "predicted_predicate": score["predicate"],
                            "similarity": score["similarity"],
                            "has_gt": bool(gt_predicates),
                            "gt_predicates": gt_predicates,
                        }
                    )

        for image in shard:
            image_path = image.get("image_path")
            if not image_path or not os.path.exists(image_path):
                progress_queue.put(f"skip missing image {image_path}")
                continue
            prepared = _iter_pairs(image, task, detector_images)
            if prepared is None:
                progress_queue.put(f"skip image {image.get('image_id')}: no detector record")
                continue
            if task == "sgdet":
                obj_dict, pairs, gt_relations, gt_objects, det_to_gt = prepared
            else:
                obj_dict, pairs, gt_relations, gt_objects = prepared
                det_to_gt = {}
            bucket: List[Dict[str, Any]] = []
            per_image[image["image_id"]] = bucket
            for subject_id, object_id in pairs:
                checked += 1
                subject_obj = obj_dict[subject_id]
                object_obj = obj_dict[object_id]
                description = _lookup_for_pair(
                    cot_map,
                    image["image_id"],
                    task,
                    subject_id,
                    object_id,
                    subject_obj,
                    object_obj,
                    gt_objects,
                    det_to_gt,
                )
                if not description:
                    missing += 1
                    continue
                pending_meta.append(
                    {
                        "subject_id": subject_id,
                        "object_id": object_id,
                        "subject_obj": subject_obj,
                        "object_obj": object_obj,
                        "gt_relations": gt_relations,
                        "bucket": bucket,
                    }
                )
                pending_req.append(InferRequest(messages=[{"role": "user", "content": description}]))
                if len(pending_meta) >= INFER_BATCH_SIZE:
                    flush()
        flush()
        lite = {image_id: collapse_pair_top1(rows) for image_id, rows in per_image.items()}
        result_queue.put({"per_image": lite, "missing_cot": missing, "pairs_checked": checked, "error": None})
    except Exception as exc:
        import traceback

        result_queue.put({"error": f"{exc}\n{traceback.format_exc()}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Score scene-graph relations from Stage2 CoT embeddings")
    parser.add_argument("--dataset", choices=("vg150", "psg"), required=True)
    parser.add_argument("--task", choices=("predcls", "sgdet"), required=True)
    parser.add_argument("--input_file", required=True, help="Ground-truth scene-graph JSON")
    parser.add_argument("--stage2_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--model_path", required=True, help="Qwen3-VL-Embedding checkpoint or model id")
    parser.add_argument("--adapter_path", default="", help="Optional LoRA directory with adapter_model.safetensors")
    parser.add_argument("--num_gpus", type=int, default=0, help="0 uses every visible GPU")
    parser.add_argument("--sgdet_input_json", default="", help="Detector export. Required when --task sgdet")
    parser.add_argument("--so_prior_json", default="")
    parser.add_argument("--so_prior_beta", type=float, default=0.0)
    args = parser.parse_args()

    if args.task == "sgdet" and not (args.sgdet_input_json and os.path.isfile(args.sgdet_input_json)):
        raise SystemExit("--task sgdet requires an existing --sgdet_input_json (.json or .json.gz)")
    adapter = os.path.abspath(os.path.expanduser(args.adapter_path)) if args.adapter_path else None
    if adapter and not os.path.isfile(os.path.join(adapter, "adapter_model.safetensors")):
        raise SystemExit(f"LoRA directory is missing adapter_model.safetensors: {adapter}")
    if not torch.cuda.is_available():
        raise SystemExit("Stage3 inference needs at least one CUDA device")

    predicates, _, templates_json = dataset_spec(args.dataset)
    with open(args.input_file, "r", encoding="utf-8") as handle:
        images = json.load(handle)
    if not isinstance(images, list) or not images:
        raise SystemExit("input_file must be a non-empty scene-graph list")

    gpu_count = torch.cuda.device_count() if args.num_gpus <= 0 else min(args.num_gpus, torch.cuda.device_count())
    chunk = math.ceil(len(images) / gpu_count)
    shards = [images[start : start + chunk] for start in range(0, len(images), chunk)]
    shards = [shard for shard in shards if shard]

    import stage3.infer as stage3_infer

    manager = Manager()
    result_queue = manager.Queue()
    progress_queue = manager.Queue()
    workers = []
    for gpu_id, shard in enumerate(shards):
        process = Process(
            target=stage3_infer.process_shard,
            args=(
                gpu_id,
                shard,
                args.model_path,
                adapter,
                args.stage2_file,
                predicates,
                templates_json,
                args.task,
                args.sgdet_input_json,
                args.so_prior_json,
                args.so_prior_beta,
                result_queue,
                progress_queue,
            ),
        )
        process.start()
        workers.append(process)
        print(f"started GPU {gpu_id} on {len(shard)} images")

    merged: Dict[Any, List[Dict[str, Any]]] = {}
    missing = 0
    checked = 0
    finished = 0
    while finished < len(workers):
        while not progress_queue.empty():
            print(progress_queue.get())
        result = result_queue.get()
        finished += 1
        if result.get("error"):
            print(result["error"], file=sys.stderr)
            continue
        merged.update(result["per_image"])
        missing += int(result["missing_cot"])
        checked += int(result["pairs_checked"])
    for process in workers:
        process.join()
    manager.shutdown()

    payload = {
        "summary": {
            "save_format": "lite",
            "dataset": args.dataset,
            "task": args.task,
            "model_path": args.model_path,
            "adapter_path": adapter,
            "stage2_file": os.path.abspath(args.stage2_file),
            "input_file": os.path.abspath(args.input_file),
            "sgdet_input_json": os.path.abspath(args.sgdet_input_json) if args.sgdet_input_json else None,
            "sgdet_pair_source": SGDET_PAIR_SOURCE if args.task == "sgdet" else None,
            "so_prior_json": os.path.abspath(args.so_prior_json) if args.so_prior_json else None,
            "so_prior_beta": float(args.so_prior_beta),
            "infer_batch_size": INFER_BATCH_SIZE,
            "max_batch_size": MAX_BATCH_SIZE,
            "attention": attention_impl(),
            "pairs_checked": checked,
            "missing_cot": missing,
            "num_images": len(merged),
        },
        "per_image_all_candidates": {str(image_id): rows for image_id, rows in merged.items()},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)) or ".", exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    print(f"wrote {args.output_file} ({len(merged)} images, missing CoT pairs={missing})")


if __name__ == "__main__":
    import multiprocessing

    try:
        if multiprocessing.get_start_method(allow_none=True) != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
