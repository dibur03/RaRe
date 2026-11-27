#!/usr/bin/env python3
"""Generate Stage2 chain-of-thought descriptions with a vLLM OpenAI server.

PredCls describes every ordered ground-truth object pair. SGDet describes the
detector export's top-k pairs and keeps detection ids, so Stage3 can look the
description up directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Set

from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bootstrap import install

install()

from configs.datasets import dataset_spec
from configs.infer import (
    COT_MAX_INFLIGHT_PER_URL,
    COT_MAX_NEW_TOKENS,
    COT_MAX_RETRIES,
    COT_MAX_WORKERS,
    COT_MODEL_NAME,
    COT_RANKED_PREDICATES,
    COT_SAVE_INTERVAL,
    COT_TEMPERATURE,
    COT_TIMEOUT_SEC,
    SGDET_PAIR_SOURCE,
)
from cot.client import LoadBalancer, encode_image
from cot.pairs import predcls_pairs, sgdet_pairs
from cot.prompts import analysis_hint, build_prompt
from stage3.cot_io import checkpoint_jsonl_path


def _pair_key(item: Dict) -> tuple:
    return (str(item.get("image_id")), item.get("subject_id"), item.get("object_id"))


def _load_done(path: str) -> Set[tuple]:
    done = set()
    if not os.path.isfile(path):
        return done
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            done.add(_pair_key(json.loads(line)))
    return done


def _image_size(path: str) -> tuple:
    with Image.open(path) as image:
        return image.size


def _one(pair: Dict, balancer: LoadBalancer, model: str) -> Dict:
    width, height = _image_size(pair["image_path"])
    prompt = build_prompt(
        pair["subject_obj"],
        pair["object_obj"],
        pair["ranked_predicates"],
        width,
        height,
        analysis_hint(pair.get("gt_predicates")),
    )
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": encode_image(pair["image_path"])}},
    ]
    try:
        text = balancer.complete(
            model,
            [{"role": "user", "content": content}],
            COT_MAX_NEW_TOKENS,
            COT_TEMPERATURE,
            float(COT_TIMEOUT_SEC),
            COT_MAX_RETRIES,
        ).strip()
        if len(text) < 10:
            text = f"Generation failed: response too short ({text[:80]})"
    except Exception as exc:
        text = f"Generation failed: {exc}"
    return {
        "image_id": pair["image_id"],
        "image_path": pair["image_path"],
        "subject_id": pair["subject_id"],
        "object_id": pair["object_id"],
        "subject": pair["subject"],
        "object": pair["object"],
        "gt_predicates": pair.get("gt_predicates") or [],
        "stage2_generated_description": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage2 relation descriptions")
    parser.add_argument("--dataset", choices=("vg150", "psg"), required=True)
    parser.add_argument("--task", choices=("predcls", "sgdet"), required=True)
    parser.add_argument("--input_file", required=True, help="Scene-graph JSON with image_path and objects")
    parser.add_argument("--output", required=True)
    parser.add_argument("--api_base_url", required=True, help="Comma-separated OpenAI-compatible base URLs")
    parser.add_argument("--api_model", default=COT_MODEL_NAME)
    parser.add_argument("--api_key", default="dummy-key")
    parser.add_argument("--sgdet_input_json", default="")
    args = parser.parse_args()

    predicates, _, _ = dataset_spec(args.dataset)
    with open(args.input_file, "r", encoding="utf-8") as handle:
        images = json.load(handle)
    if args.task == "predcls":
        pairs = predcls_pairs(images, predicates[:COT_RANKED_PREDICATES])
    else:
        if not os.path.isfile(args.sgdet_input_json):
            raise SystemExit("--task sgdet requires --sgdet_input_json")
        pairs = sgdet_pairs(images, args.sgdet_input_json, predicates, SGDET_PAIR_SOURCE, COT_RANKED_PREDICATES)

    checkpoint = checkpoint_jsonl_path(args.output)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    done = _load_done(checkpoint)
    pending = [pair for pair in pairs if _pair_key(pair) not in done]
    print(f"pairs={len(pairs)} already_done={len(done)} pending={len(pending)}")

    urls = [item.strip() for item in args.api_base_url.split(",") if item.strip()]
    balancer = LoadBalancer(urls, args.api_key, COT_MAX_INFLIGHT_PER_URL)
    wrote = 0
    with open(checkpoint, "a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=COT_MAX_WORKERS) as pool:
            futures = [pool.submit(_one, pair, balancer, args.api_model) for pair in pending]
            for future in as_completed(futures):
                record = future.result()
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                wrote += 1
                if wrote % COT_SAVE_INTERVAL == 0:
                    handle.flush()
                    print(f"wrote {wrote}/{len(pending)}")
            handle.flush()

    results = []
    with open(checkpoint, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "summary": {
                    "dataset": args.dataset,
                    "task": args.task,
                    "num_results": len(results),
                    "api_model": args.api_model,
                },
                "results": results,
            },
            handle,
            ensure_ascii=False,
        )
    print(f"wrote {args.output} ({len(results)} descriptions)")


if __name__ == "__main__":
    main()
