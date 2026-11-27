"""Read Stage2 CoT descriptions without loading the whole JSON at once."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def image_id_variants(image_id: Any) -> Set[Any]:
    values: Set[Any] = {image_id, str(image_id)}
    if isinstance(image_id, str) and image_id.lstrip("-").isdigit():
        values.add(int(image_id))
    elif isinstance(image_id, int):
        values.add(str(image_id))
    return values


def checkpoint_jsonl_path(stage2_file: str) -> str:
    if stage2_file.endswith(".json"):
        return stage2_file[:-5] + ".checkpoint.jsonl"
    return stage2_file + ".checkpoint.jsonl"


def _insert(
    cot_map: Dict[Any, str],
    image_id: Any,
    subject_id: Any,
    object_id: Any,
    subject: str,
    object_name: str,
    description: str,
) -> None:
    if subject_id is not None and object_id is not None:
        keys: List[Tuple] = [(str(image_id), subject_id, object_id), (image_id, subject_id, object_id)]
        if isinstance(image_id, str) and image_id.lstrip("-").isdigit():
            keys.append((int(image_id), subject_id, object_id))
    else:
        keys = [(str(image_id), subject, object_name), (image_id, subject, object_name)]
    for key in keys:
        cot_map[key] = description


def _consume(records: Iterable[Dict[str, Any]], allow: Optional[Set[Any]]) -> Dict[Any, str]:
    cot_map: Dict[Any, str] = {}
    for result in records:
        image_id = result["image_id"]
        if allow is not None and not (image_id_variants(image_id) & allow):
            continue
        description = (result.get("stage2_generated_description") or "").strip()
        if not description or description.startswith("Generation failed"):
            continue
        _insert(
            cot_map,
            image_id,
            result.get("subject_id"),
            result.get("object_id"),
            str(result.get("subject", "")).strip(),
            str(result.get("object", "")).strip(),
            description,
        )
    return cot_map


def load_cot_map(stage2_file: str, image_ids: Optional[Iterable[Any]] = None) -> Dict[Any, str]:
    allow = None
    if image_ids is not None:
        allow = set()
        for image_id in image_ids:
            allow |= image_id_variants(image_id)

    jsonl_path = checkpoint_jsonl_path(stage2_file)
    if os.path.isfile(jsonl_path):
        def _lines():
            with open(jsonl_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

        return _consume(_lines(), allow)

    if not os.path.isfile(stage2_file):
        raise FileNotFoundError(stage2_file)
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError(
            f"Install ijson to stream {stage2_file}, or keep the Stage2 checkpoint jsonl next to it"
        ) from exc
    with open(stage2_file, "rb") as handle:
        return _consume(ijson.items(handle, "results.item"), allow)


def lookup_cot(
    cot_map: Dict[Any, str],
    image_id: Any,
    subject_id: Any,
    object_id: Any,
    subject_name: str,
    object_name: str,
) -> Optional[str]:
    keys: List[Tuple] = [
        (str(image_id), subject_id, object_id),
        (image_id, subject_id, object_id),
        (str(image_id), subject_name, object_name),
        (image_id, subject_name, object_name),
    ]
    if isinstance(image_id, str) and image_id.lstrip("-").isdigit():
        keys.append((int(image_id), subject_id, object_id))
        keys.append((int(image_id), subject_name, object_name))
    for key in keys:
        if key in cot_map:
            return cot_map[key]
    return None
