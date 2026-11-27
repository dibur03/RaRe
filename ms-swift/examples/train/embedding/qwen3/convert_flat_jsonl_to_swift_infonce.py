#!/usr/bin/env python3
"""
Convert flat OpenRLHF JSONL (query / positive / optional negatives) into ms-swift
InfoNCE rows (messages + positive_messages).

Input example:
  {"query": "...", "positive": "The subject is on the object.", "negatives": ["..."]}

Output example:
  {"messages": [{"role": "user", "content": "..."}],
   "positive_messages": [[{"role": "user", "content": "..."}], ...],
   "negative_messages": [[{"role": "user", "content": "neg1"}], ...]  # optional
}

VG150 50 predicates, full-negative mode (same label space as Stage3):
  --predicate-full-negatives
    GT predicate from field or parsed positive; defaults to 49 one-line negatives
    (--probe-template). With --predicate-negatives-all-templates and
    --predicate-templates-json, expand all probe lines per wrong predicate.

Multi-positive (aligned with predicate_probe_templates.json):
  --predicate-templates-json path/to/predicate_probe_templates.json
    templates[predicate] or default_templates, one positive_messages row per line.
  --positive-basic-probe-only
    Single positive from --probe-template even if JSON is provided.

All wrong predicates, all templates (Stage3 load_predicate_template_lists):
  --predicate-full-negatives --predicate-templates-json ... --predicate-negatives-all-templates
    Writes <output>.infonce_meta.json with padded hard_negatives for INFONCE_HARD_NEGATIVES.

  OOM: --predicate-negatives-max-per-predicate M, --predicate-negatives-max-total T.

49 single-line negatives: use INFONCE_HARD_NEGATIVES=49 and INFONCE_USE_BATCH=False
(see qwen3_vl_emb_text_tt.sh).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Query segment extraction (aligned with Stage3 inference)
# ---------------------------------------------------------------------------
_COT_RE = {
    "ve": re.compile(r"<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>", re.DOTALL | re.IGNORECASE),
    "rt": re.compile(r"<REASONING_THINKING>(.*?)</REASONING_THINKING>", re.DOTALL | re.IGNORECASE),
    "fs": re.compile(r"<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)", re.DOTALL | re.IGNORECASE),
}

QUERY_SEGMENT_CHOICES = ("full", "visual_evidence", "ve_summary", "final_summary")


def extract_query_segment(full_query: str, segment: str) -> str:
    """Extract a segment from full CoT (matches inference).

    segment: full | visual_evidence | ve_summary | final_summary
    Falls back to full text if tags are missing.
    """
    if segment == "full":
        return full_query.strip()
    parts: List[str] = []
    if segment in ("visual_evidence", "ve_summary"):
        m = _COT_RE["ve"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    if segment in ("ve_summary", "final_summary"):
        m = _COT_RE["fs"].search(full_query)
        if m and m.group(1).strip():
            parts.append(m.group(1).strip())
    return "\n".join(parts) if parts else full_query.strip()

# Same predicate order as Stage3 PREDICATES (50 classes)
VG150_PREDICATES: List[str] = [
    "above",
    "across",
    "against",
    "along",
    "and",
    "at",
    "attached to",
    "behind",
    "belonging to",
    "between",
    "carrying",
    "covered in",
    "covering",
    "eating",
    "flying in",
    "for",
    "from",
    "growing on",
    "hanging from",
    "has",
    "holding",
    "in",
    "in front of",
    "laying on",
    "looking at",
    "lying on",
    "made of",
    "mounted on",
    "near",
    "of",
    "on",
    "on back of",
    "over",
    "painted on",
    "parked on",
    "part of",
    "playing",
    "riding",
    "says",
    "sitting on",
    "standing on",
    "to",
    "under",
    "using",
    "walking in",
    "walking on",
    "watching",
    "wearing",
    "wears",
    "with",
]

_PRED_FROM_POSITIVE_RE = re.compile(
    r"the\s+subject\s+is\s+(.+?)\s+the\s+object",
    re.IGNORECASE | re.DOTALL,
)


def _predicate_from_positive(positive: str) -> Optional[str]:
    m = _PRED_FROM_POSITIVE_RE.search(positive.strip())
    if not m:
        return None
    return m.group(1).strip()


def _probe_sentence(predicate: str, template: str) -> str:
    return template.format(predicate=predicate).strip()


def _lines_for_predicate_from_cfg(cfg: Dict[str, Any], predicate: str) -> List[str]:
    """Probe lines for one predicate from in-memory templates JSON."""
    default_single = ["The subject is {predicate} the object."]
    defaults = cfg.get("default_templates") or default_single
    per = cfg.get("templates") or {}

    lines: List[str] = []
    if predicate in per and isinstance(per[predicate], list) and len(per[predicate]) > 0:
        for raw in per[predicate]:
            s = str(raw).strip()
            if "{predicate}" in s:
                s = s.replace("{predicate}", predicate)
            lines.append(s)
    else:
        for t in defaults:
            lines.append(str(t).format(predicate=predicate).strip())

    seen = set()
    out: List[str] = []
    for s in lines:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out if out else [f"The subject is {predicate} the object."]


def build_probe_lines_by_predicate(json_path: str) -> Dict[str, List[str]]:
    """Load templates JSON once; cache probe lines for all VG150 predicates."""
    default_single = ["The subject is {predicate} the object."]
    if not json_path or not os.path.isfile(json_path):
        return {p: [t.format(predicate=p) for t in default_single] for p in VG150_PREDICATES}
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return {p: _lines_for_predicate_from_cfg(cfg, p) for p in VG150_PREDICATES}


def _effective_predicate_line_counts(
    probe_lines_by_pred: Dict[str, List[str]],
    max_per_predicate: Optional[int],
) -> List[int]:
    """Effective line count per predicate for negatives (optional cap)."""
    lens: List[int] = []
    for p in VG150_PREDICATES:
        n = len(probe_lines_by_pred[p])
        if max_per_predicate is not None:
            n = min(n, max_per_predicate)
        lens.append(n)
    return lens


def _template_negative_bounds_capped(
    probe_lines_by_pred: Dict[str, List[str]],
    max_per_predicate: Optional[int],
    max_total: Optional[int],
) -> Tuple[int, int, int]:
    """Bounds and padding target for all-template negatives with optional caps."""
    lens = _effective_predicate_line_counts(probe_lines_by_pred, max_per_predicate)
    s = sum(lens)
    mn_l, mx_l = min(lens), max(lens)
    raw_max = s - mn_l
    raw_min = s - mx_l
    if max_total is None:
        return raw_min, raw_max, raw_max
    pad_to = min(max_total, raw_max)
    return min(max_total, raw_min), min(max_total, raw_max), pad_to


def load_predicate_probe_lines_from_json(json_path: str, predicate: str) -> List[str]:
    """templates[predicate] or default_templates (Stage3 loader)."""
    default_single = ["The subject is {predicate} the object."]
    if not json_path or not os.path.isfile(json_path):
        return [t.format(predicate=predicate) for t in default_single]
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return _lines_for_predicate_from_cfg(cfg, predicate)


def load_positive_probe_lines_from_json(json_path: str, predicate: str) -> List[str]:
    """Same as inference predicate_probe_templates."""
    return load_predicate_probe_lines_from_json(json_path, predicate)


def _subsample_negatives_stable(negs_text: List[str], max_total: int, stable_key: str) -> List[str]:
    """Reproducible subsample to avoid OOM from huge negative lists."""
    if len(negs_text) <= max_total:
        return negs_text
    seed = int(hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    return rng.sample(negs_text, max_total)


def _full_negative_probe_texts(
    gt: str,
    *,
    predicate_negatives_all_templates: bool,
    probe_template: str,
    predicate_templates_json: Optional[str],
    probe_lines_by_pred: Optional[Dict[str, List[str]]] = None,
    negatives_max_per_predicate: Optional[int] = None,
    negatives_max_total: Optional[int] = None,
    stable_key: str = "",
) -> Optional[List[str]]:
    """VG150 full negatives: 49 wrong predicates, single line or all templates."""
    if not gt or gt not in VG150_PREDICATES:
        return None
    if predicate_negatives_all_templates:
        if probe_lines_by_pred is not None:
            negs_text: List[str] = []
            for pred in VG150_PREDICATES:
                if pred == gt:
                    continue
                lines = list(probe_lines_by_pred.get(pred, []))
                if negatives_max_per_predicate is not None:
                    lines = lines[:negatives_max_per_predicate]
                negs_text.extend(lines)
            if not negs_text:
                return None
            if negatives_max_total is not None and len(negs_text) > negatives_max_total:
                key = stable_key or gt
                negs_text = _subsample_negatives_stable(negs_text, negatives_max_total, key)
            return negs_text
        if not predicate_templates_json or not os.path.isfile(predicate_templates_json):
            return None
        negs_text = []
        for pred in VG150_PREDICATES:
            if pred == gt:
                continue
            lines = load_predicate_probe_lines_from_json(predicate_templates_json, pred)
            if negatives_max_per_predicate is not None:
                lines = lines[:negatives_max_per_predicate]
            negs_text.extend(lines)
        if not negs_text:
            return None
        if negatives_max_total is not None and len(negs_text) > negatives_max_total:
            key = stable_key or gt
            negs_text = _subsample_negatives_stable(negs_text, negatives_max_total, key)
        return negs_text
    negs_text = []
    for pred in VG150_PREDICATES:
        if pred == gt:
            continue
        negs_text.append(_probe_sentence(pred, probe_template))
    if len(negs_text) != 49:
        return None
    return negs_text


def _pad_negative_texts(texts: List[str], target_n: int) -> List[str]:
    if len(texts) > target_n:
        return texts[:target_n]
    if not texts:
        raise ValueError("negative texts empty, cannot pad")
    out = list(texts)
    fill = texts[-1]
    while len(out) < target_n:
        out.append(fill)
    return out


def row_to_swift(
    obj: Dict[str, Any],
    *,
    predicate_full_negatives: bool = False,
    predicate_negatives_all_templates: bool = False,
    probe_template: str = "The subject is {predicate} the object.",
    predicate_templates_json: Optional[str] = None,
    negative_pad_to: Optional[int] = None,
    probe_lines_by_pred: Optional[Dict[str, List[str]]] = None,
    negatives_max_per_predicate: Optional[int] = None,
    negatives_max_total: Optional[int] = None,
    positive_basic_probe_only: bool = False,
    positive_anchor_only: bool = False,
    query_segment: str = "full",
) -> Optional[Dict[str, Any]]:
    q = obj.get("query")
    if not isinstance(q, str) or not q.strip():
        return None

    q = extract_query_segment(q, query_segment)

    p = obj.get("positive")
    if isinstance(p, str):
        p = p.strip()
    else:
        p = ""

    gt = obj.get("predicate")
    if isinstance(gt, str):
        gt = gt.strip()
    else:
        gt = None
    if not gt and p:
        gt = _predicate_from_positive(p)

    has_json_cache = probe_lines_by_pred is not None
    has_json_path = bool(predicate_templates_json and os.path.isfile(predicate_templates_json))

    if positive_anchor_only:
        # anchor-only positive: first template per predicate (max-at-inference)
        if not gt or gt not in VG150_PREDICATES:
            return None
        anchor = None
        if probe_lines_by_pred is not None:
            lines = probe_lines_by_pred.get(gt)
            if lines:
                anchor = lines[0]
        elif has_json_path:
            lines = load_positive_probe_lines_from_json(predicate_templates_json, gt)
            if lines:
                anchor = lines[0]
        if not anchor:
            anchor = _probe_sentence(gt, probe_template)
        positive_blocks = [[{"role": "user", "content": anchor}]]
    elif positive_basic_probe_only:
        if not gt or gt not in VG150_PREDICATES:
            return None
        positive_blocks = [[{"role": "user", "content": _probe_sentence(gt, probe_template)}]]
    elif has_json_cache or has_json_path:
        if not gt or gt not in VG150_PREDICATES:
            return None
        if probe_lines_by_pred is not None:
            probe_lines = probe_lines_by_pred.get(gt)
            if not probe_lines:
                return None
        else:
            probe_lines = load_positive_probe_lines_from_json(predicate_templates_json, gt)
        positive_blocks = [[{"role": "user", "content": s}] for s in probe_lines]
    else:
        if not p:
            return None
        positive_blocks = [[{"role": "user", "content": p}]]

    out: Dict[str, Any] = {
        "messages": [{"role": "user", "content": q.strip()}],
        "positive_messages": positive_blocks,
    }

    if predicate_full_negatives:
        negs_text = _full_negative_probe_texts(
            gt,
            predicate_negatives_all_templates=predicate_negatives_all_templates,
            probe_template=probe_template,
            predicate_templates_json=predicate_templates_json,
            probe_lines_by_pred=probe_lines_by_pred,
            negatives_max_per_predicate=negatives_max_per_predicate,
            negatives_max_total=negatives_max_total,
            stable_key=q.strip(),
        )
        if negs_text is None:
            return None
        if negative_pad_to is not None:
            negs_text = _pad_negative_texts(negs_text, negative_pad_to)
        out["negative_messages"] = [[{"role": "user", "content": t}] for t in negs_text]

    negs = obj.get("negatives")
    if not predicate_full_negatives and isinstance(negs, list) and negs:
        blocks: List[List[Dict[str, str]]] = []
        for n in negs:
            if isinstance(n, str) and n.strip():
                blocks.append([{"role": "user", "content": n.strip()}])
        if blocks:
            out["negative_messages"] = blocks
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", "-i", required=True, help="Flat JSONL (query, positive)")
    ap.add_argument("--output", "-o", required=True, help="Output swift InfoNCE JSONL")
    ap.add_argument(
        "--predicate-full-negatives",
        action="store_true",
        help="49 VG150 predicate probes as negatives (needs predicate field or parseable positive)",
    )
    ap.add_argument(
        "--probe-template",
        default="The subject is {predicate} the object.",
        help="Single-line template for 49 negative predicates ({predicate}); positives use --predicate-templates-json",
    )
    ap.add_argument(
        "--predicate-templates-json",
        default=None,
        help="Predicate templates JSON; expand positive_messages for GT predicate",
    )
    ap.add_argument(
        "--positive-basic-probe-only",
        action="store_true",
        help="Single positive from --probe-template instead of JSON multi-template",
    )
    ap.add_argument(
        "--positive-anchor-only",
        action="store_true",
        help="Anchor-only positive (first template per predicate for max-at-inference). Overrides --positive-basic-probe-only",
    )
    ap.add_argument(
        "--query-segment",
        choices=QUERY_SEGMENT_CHOICES,
        default="full",
        help="Query segment from CoT: full, visual_evidence, ve_summary (visual_evidence recommended)",
    )
    ap.add_argument(
        "--predicate-negatives-all-templates",
        action="store_true",
        help="All-template negatives for 49 wrong predicates; pad and write .infonce_meta.json",
    )
    ap.add_argument(
        "--predicate-negatives-max-per-predicate",
        type=int,
        default=None,
        metavar="M",
        help="Cap negatives per wrong predicate to M templates",
    )
    ap.add_argument(
        "--predicate-negatives-max-total",
        type=int,
        default=None,
        metavar="T",
        help="Subsample merged negatives to at most T (try 256-1024 to avoid OOM)",
    )
    args = ap.parse_args()

    for _flag, _val in (
        ("--predicate-negatives-max-per-predicate", args.predicate_negatives_max_per_predicate),
        ("--predicate-negatives-max-total", args.predicate_negatives_max_total),
    ):
        if _val is not None and _val < 1:
            print(f"ERROR: {_flag} must be an integer >= 1", file=sys.stderr)
            return 2

    if args.predicate_negatives_all_templates:
        if not args.predicate_full_negatives:
            print("ERROR: --predicate-negatives-all-templates requires --predicate-full-negatives", file=sys.stderr)
            return 2
        if not args.predicate_templates_json or not os.path.isfile(args.predicate_templates_json):
            print(
                "ERROR: --predicate-negatives-all-templates needs valid --predicate-templates-json",
                file=sys.stderr,
            )
            return 2

    probe_lines_by_pred: Optional[Dict[str, List[str]]] = None
    if args.predicate_templates_json and os.path.isfile(args.predicate_templates_json):
        print(
            f"  Preloading predicate templates: {args.predicate_templates_json}",
            file=sys.stderr,
            flush=True,
        )
        probe_lines_by_pred = build_probe_lines_by_predicate(args.predicate_templates_json)
        _lens = [len(probe_lines_by_pred[p]) for p in VG150_PREDICATES]
        print(
            f"  Cached VG150 probe line counts: min={min(_lens)} max={max(_lens)}",
            file=sys.stderr,
            flush=True,
        )

    max_neg_unpadded = 49
    min_neg_unpadded = 49
    meta_pad_to: Optional[int] = None
    if args.predicate_full_negatives and args.predicate_negatives_all_templates:
        if probe_lines_by_pred is None:
            print("ERROR: --predicate-negatives-all-templates needs valid --predicate-templates-json", file=sys.stderr)
            return 2
        min_neg_unpadded, max_neg_unpadded, meta_pad_to = _template_negative_bounds_capped(
            probe_lines_by_pred,
            args.predicate_negatives_max_per_predicate,
            args.predicate_negatives_max_total,
        )
        cap_msg = ""
        if args.predicate_negatives_max_per_predicate is not None:
            cap_msg += f", per-predicate<={args.predicate_negatives_max_per_predicate}"
        if args.predicate_negatives_max_total is not None:
            cap_msg += f", total<={args.predicate_negatives_max_total}"
        print(
            f"  All-template negatives ({cap_msg}): unpadded min~{min_neg_unpadded} max~{max_neg_unpadded}, pad to {meta_pad_to}",
            file=sys.stderr,
            flush=True,
        )

    if args.positive_anchor_only and args.positive_basic_probe_only:
        print("WARN: both anchor and basic-probe-only set; anchor wins", file=sys.stderr)

    if args.query_segment != "full":
        print(f"  Query segment: {args.query_segment}", file=sys.stderr, flush=True)
    if args.positive_anchor_only:
        print("  Positive mode: anchor-only", file=sys.stderr, flush=True)

    def _convert_one(obj: Dict[str, Any], *, negative_pad_to: Optional[int]) -> Optional[Dict[str, Any]]:
        return row_to_swift(
            obj,
            predicate_full_negatives=args.predicate_full_negatives,
            predicate_negatives_all_templates=args.predicate_negatives_all_templates,
            probe_template=args.probe_template,
            predicate_templates_json=args.predicate_templates_json,
            negative_pad_to=negative_pad_to,
            probe_lines_by_pred=probe_lines_by_pred,
            negatives_max_per_predicate=args.predicate_negatives_max_per_predicate,
            negatives_max_total=args.predicate_negatives_max_total,
            positive_basic_probe_only=args.positive_basic_probe_only,
            positive_anchor_only=args.positive_anchor_only,
            query_segment=args.query_segment,
        )

    n_in = n_out = n_skip = n_skip_bad_pred = 0
    meta_path = args.output + ".infonce_meta.json"
    print("  Converting (single pass)...", file=sys.stderr, flush=True)
    _progress_every = 2000
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            n_in += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"skip line {line_no}: JSON error: {e}", file=sys.stderr)
                n_skip += 1
                continue
            if not isinstance(obj, dict):
                n_skip += 1
                continue
            pad_to = meta_pad_to if args.predicate_negatives_all_templates else None
            swift = _convert_one(obj, negative_pad_to=pad_to)
            if swift is None:
                n_skip += 1
                if args.predicate_full_negatives or args.predicate_templates_json:
                    n_skip_bad_pred += 1
                continue
            fout.write(json.dumps(swift, ensure_ascii=False) + "\n")
            n_out += 1
            if n_out == 1:
                print("  First row written, continuing...", flush=True, file=sys.stderr)
            elif n_out % _progress_every == 0:
                print(f"  converted {n_out} ...", flush=True, file=sys.stderr)

    if args.predicate_full_negatives:
        hn = meta_pad_to if args.predicate_negatives_all_templates else 49
        meta = {
            "hard_negatives": hn,
            "predicate_negatives_mode": "all_template_lines" if args.predicate_negatives_all_templates else "49_single",
            "min_negatives_unpadded": min_neg_unpadded if args.predicate_negatives_all_templates else 49,
            "max_negatives_unpadded": max_neg_unpadded if args.predicate_negatives_all_templates else 49,
            "padded_to_max": bool(args.predicate_negatives_all_templates),
            "negatives_max_per_predicate": args.predicate_negatives_max_per_predicate,
            "negatives_max_total": args.predicate_negatives_max_total,
            "positive_basic_probe_only": bool(args.positive_basic_probe_only),
        }
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)
        print(f"  wrote InfoNCE meta: {meta_path} (INFONCE_HARD_NEGATIVES={hn})", file=sys.stderr)

    print(f"done: read {n_in} lines, wrote {n_out}, skipped {n_skip} -> {args.output}")
    if (args.predicate_full_negatives or args.predicate_templates_json) and n_skip_bad_pred:
        print(
            f"  (skipped rows, e.g. missing predicate / not in VG150 / no templates file): {n_skip_bad_pred}",
            file=sys.stderr,
        )
    return 0 if n_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
