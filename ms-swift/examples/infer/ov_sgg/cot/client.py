"""Small least-pending client for one or more OpenAI-compatible vLLM servers."""

from __future__ import annotations

import base64
import os
from threading import Lock, Semaphore
from typing import Any, List, Sequence

from openai import OpenAI


def encode_image(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
    with open(path, "rb") as handle:
        payload = base64.b64encode(handle.read()).decode("utf-8")
    return f"data:{mime};base64,{payload}"


class _Endpoint:
    def __init__(self, base_url: str, api_key: str, inflight: int):
        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(api_key=api_key, base_url=self.base_url)
        self.pending = 0
        self.sem = Semaphore(max(1, inflight))


class LoadBalancer:
    def __init__(self, base_urls: Sequence[str], api_key: str, inflight_per_url: int):
        if not base_urls:
            raise ValueError("At least one API base URL is required")
        self.endpoints = [_Endpoint(url, api_key, inflight_per_url) for url in base_urls]
        self.lock = Lock()

    def complete(self, model: str, messages: List[dict], max_tokens: int, temperature: float, timeout: float, retries: int) -> str:
        last_error = None
        for _ in range(max(1, retries)):
            with self.lock:
                endpoint = min(self.endpoints, key=lambda item: item.pending)
                endpoint.pending += 1
            try:
                endpoint.sem.acquire()
                try:
                    response = endpoint.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout=timeout,
                    )
                    return response.choices[0].message.content or ""
                finally:
                    endpoint.sem.release()
            except Exception as exc:
                last_error = exc
            finally:
                with self.lock:
                    endpoint.pending -= 1
        raise RuntimeError(f"API request failed: {last_error}")
