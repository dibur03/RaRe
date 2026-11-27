"""PSG / OpenPSG predicate inventory and the 16 novel predicates."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# OpenPSG rel index without background. Matches Pix2Graph zs_predicate.
NOVEL_INDICES = (16, 23, 2, 14, 15, 26, 46, 4, 22, 1, 48, 37, 5, 11, 47, 12)

RECALL_KS = (20, 50, 100)

# Detector short names -> names stored in the scene-graph JSON.
OBJECT_ALIASES = {
    "door": "door-stuff",
    "water": "water-other",
    "window": "window-other",
    "mirror": "mirror-stuff",
}


@lru_cache(maxsize=1)
def predicates():
    path = ASSETS / "psg_predicates.json"
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    names = [str(name) for name in data["predicates"]]
    if len(names) != 56:
        raise ValueError(f"PSG predicate list must have 56 names, got {len(names)} from {path}")
    return names


def novel_predicates():
    names = predicates()
    return [names[index] for index in NOVEL_INDICES]


def base_predicates():
    novel = set(novel_predicates())
    return [name for name in predicates() if name not in novel]


def predicate_category():
    novel = set(novel_predicates())
    return {name: ("novel" if name in novel else "base") for name in predicates()}


def canonical_object_name(name: str) -> str:
    text = str(name).strip()
    return OBJECT_ALIASES.get(text, text)
