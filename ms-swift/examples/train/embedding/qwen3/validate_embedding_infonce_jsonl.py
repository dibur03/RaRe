#!/usr/bin/env python3
"""
Validate ms-swift Embedding / InfoNCE text-only JSONL rows (see docs BestPractices/Embedding).

Usage:
  python validate_embedding_infonce_jsonl.py path/to/data.jsonl
  python validate_embedding_infonce_jsonl.py path/to/data.jsonl --strict-text

Stage3 alignment:
  - messages[0].content should match embedder query distribution (CoT or prefixed layout).
  - positive_messages should match predicate probe sentences (predicate_probe_templates.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List


def _is_msg_list(x: Any) -> bool:
    if not isinstance(x, list) or not x:
        return False
    for m in x:
        if not isinstance(m, dict):
            return False
        if m.get("role") not in ("user", "system", "assistant"):
            return False
        if "content" not in m or not isinstance(m["content"], str):
            return False
    return True


def validate_row(obj: Dict[str, Any], line_no: int, strict_text: bool) -> List[str]:
    errors: List[str] = []
    if "messages" not in obj:
        errors.append(f"line {line_no}: missing 'messages'")
        return errors
    if not _is_msg_list(obj["messages"]):
        errors.append(f"line {line_no}: 'messages' must be non-empty list of {{role, content}}")

    pm = obj.get("positive_messages")
    if pm is None:
        errors.append(f"line {line_no}: missing 'positive_messages'")
    elif not isinstance(pm, list) or len(pm) < 1:
        errors.append(f"line {line_no}: 'positive_messages' must be non-empty list (got {len(pm) if isinstance(pm, list) else type(pm)})")
    else:
        for pi, block in enumerate(pm):
            if not _is_msg_list(block):
                errors.append(f"line {line_no}: 'positive_messages[{pi}]' must be a non-empty message list")

    nm = obj.get("negative_messages")
    if nm is not None:
        if not isinstance(nm, list):
            errors.append(f"line {line_no}: 'negative_messages' must be a list of message-lists")
        else:
            for i, block in enumerate(nm):
                if not _is_msg_list(block):
                    errors.append(f"line {line_no}: negative_messages[{i}] invalid message list")

    if strict_text:
        blobs: List[str] = []
        for m in obj.get("messages", []):
            blobs.append(m.get("content", ""))
        if isinstance(pm, list) and pm:
            for m in pm[0]:
                blobs.append(m.get("content", ""))
        if isinstance(nm, list):
            for block in nm:
                for m in block:
                    blobs.append(m.get("content", ""))
        if any("<image>" in b or "<video>" in b or "<audio>" in b for b in blobs):
            errors.append(f"line {line_no}: strict-text mode: content must not contain media tags")

    extra = set(obj.keys()) - {"messages", "positive_messages", "negative_messages", "label"}
    if extra:
        errors.append(f"line {line_no}: unexpected keys (allowed + optional label): {sorted(extra)}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate embedding InfoNCE JSONL rows for ms-swift.")
    parser.add_argument("jsonl_path", help="Path to .jsonl file")
    parser.add_argument(
        "--strict-text",
        action="store_true",
        help="Reject rows whose message content contains <image>/<video>/<audio>",
    )
    args = parser.parse_args()

    path = args.jsonl_path
    all_errors: List[str] = []
    n = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                n += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    all_errors.append(f"line {line_no}: invalid JSON: {e}")
                    continue
                if not isinstance(obj, dict):
                    all_errors.append(f"line {line_no}: root must be a JSON object")
                    continue
                all_errors.extend(validate_row(obj, line_no, args.strict_text))
    except OSError as e:
        print(f"Error reading {path}: {e}", file=sys.stderr)
        return 2

    if n == 0:
        print("No non-empty lines found.", file=sys.stderr)
        return 2

    if all_errors:
        for e in all_errors:
            print(e, file=sys.stderr)
        print(f"\nFailed: {len(all_errors)} issue(s) in {n} row(s).", file=sys.stderr)
        return 1

    print(f"OK: {n} row(s) in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
