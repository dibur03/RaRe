"""Predicate probe sentences."""

from __future__ import annotations

import json
import os
from typing import List, Sequence


def load_predicate_templates(json_path: str, predicates: Sequence[str]) -> List[List[str]]:
    """Per-predicate probe sentences from JSON templates (or defaults)."""
    fallback = ["The subject is {predicate} the object"]
    if not json_path or not os.path.isfile(json_path):
        return [[text.format(predicate=name) for text in fallback] for name in predicates]
    with open(json_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    defaults = config.get("default_templates") or fallback
    per_predicate = config.get("templates") or {}

    packed: List[List[str]] = []
    for predicate in predicates:
        lines: List[str] = []
        raw_lines = per_predicate.get(predicate)
        if isinstance(raw_lines, list) and raw_lines:
            source = raw_lines
        else:
            source = [text.format(predicate=predicate) for text in defaults]
        for raw in source:
            text = str(raw).strip().replace("{predicate}", predicate)
            if text:
                lines.append(text)
        unique: List[str] = []
        seen = set()
        for text in lines:
            if text not in seen:
                seen.add(text)
                unique.append(text)
        packed.append(unique or [f"The subject is {predicate} the object"])
    return packed