"""Stage2 prompt. The image is attached by the API client, not by a flag."""

from __future__ import annotations

from typing import List, Optional, Sequence

_HINTS = {
    "made of": (
        "Focus on material composition rather than mere contact or support. "
        "Examine whether the subject's surface texture, color, grain, reflectivity, or "
        "structural appearance suggests it is physically composed of the object's material. "
        "Distinguish material identity from spatial relations such as on, attached to, or part of."
    ),
    "playing": (
        "Focus on recreational or athletic interaction rather than passive proximity. "
        "Look for active engagement: dynamic pose, sport or game context, handling of balls, "
        "rackets, toys, instruments, or other equipment as a tool of play or performance. "
        "Distinguish playful active use from simply standing on, sitting on, holding without play, or near."
    ),
}


def normalize_bbox(bbox, width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = [float(value) for value in bbox[:4]]
    coords = [
        int(x1 / width * 1000),
        int(y1 / height * 1000),
        int(x2 / width * 1000),
        int(y2 / height * 1000),
    ]
    coords = [max(0, min(value, 999)) for value in coords]
    coords[0], coords[2] = min(coords[0], coords[2]), max(coords[0], coords[2])
    coords[1], coords[3] = min(coords[1], coords[3]), max(coords[1], coords[3])
    if coords[0] == coords[2]:
        coords[2] = min(coords[0] + 1, 999)
    if coords[1] == coords[3]:
        coords[3] = min(coords[1] + 1, 999)
    return coords


def analysis_hint(gt_predicates: Optional[Sequence[str]]) -> str:
    for predicate in gt_predicates or []:
        if predicate in _HINTS:
            return _HINTS[predicate]
    return ""


def build_prompt(subject_obj, object_obj, ranked_predicates: Sequence[str], width: int, height: int, hint: str = "") -> str:
    subject_box = normalize_bbox(subject_obj["bbox"], width, height)
    object_box = normalize_bbox(object_obj["bbox"], width, height)
    subject_text = f"({subject_box[0]}, {subject_box[1]}), ({subject_box[2]}, {subject_box[3]})"
    object_text = f"({object_box[0]}, {object_box[1]}), ({object_box[2]}, {object_box[3]})"
    hint_block = ""
    if hint:
        hint_block = (
            "When analyzing this pair, consider the following visual aspects "
            "(use only for internal reasoning; do not quote, paraphrase, or mention "
            "this guidance, labels, annotations, hints, or reference answers in your output):\n"
            f"{hint}\n\n"
        )
    return (
        f"- <|object_ref_start|>{subject_obj['class_name']}<|object_ref_end|> at <|box_start|>{subject_text}<|box_end|>\n"
        f"- <|object_ref_start|>{object_obj['class_name']}<|object_ref_end|> at <|box_start|>{object_text}<|box_end|>\n\n"
        "IMPORTANT: You must strictly follow the format below using the specific headers enclosed in brackets. "
        "Do not output any conversational filler. "
        "Never mention ground truth, labels, annotations, hints, or reference answers in your output.\n\n"
        f"{hint_block}"
        "<VISUAL_EVIDENCE>\n"
        "Describe the spatial layout and visual details. Focus primarily on the two objects mentioned above."
        "</VISUAL_EVIDENCE>\n"
        "<REASONING_THINKING>\n"
        "Provide step-by-step logical reasoning. Connect the visual evidence to the most likely relationship. "
        "Explain the interaction mechanism. Fully consider the relationships between objects."
        "</REASONING_THINKING>\n"
        "<FINAL_SUMMARY>\n"
        "State the final relationship predicate in a 'subject predicate object' format and a brief summary sentence "
        "describing the interaction.</FINAL_SUMMARY>\n"
    )
