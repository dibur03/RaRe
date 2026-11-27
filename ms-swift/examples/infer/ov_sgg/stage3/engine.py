"""Load the embedding model and run text embeddings in chunks."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch

from configs.infer import PREDICATE_INFER_CHUNK


def attention_impl() -> str:
    if not torch.cuda.is_available():
        return "eager"
    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor < 80:
        return "sdpa" if int(torch.__version__.split(".")[0]) >= 2 else "eager"
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa" if int(torch.__version__.split(".")[0]) >= 2 else "eager"


def build_engine(model_path: str, adapter_path: Optional[str], device: str):
    from swift.infer_engine import TransformersEngine
    gpu_id = 0
    if isinstance(device, str) and device.startswith("cuda:"):
        gpu_id = int(device.split(":")[1])
        torch.cuda.set_device(gpu_id)
    kwargs = dict(
        task_type="embedding",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        attn_impl=attention_impl(),
        max_batch_size=32,
    )
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": gpu_id}
    if adapter_path:
        kwargs["adapters"] = [adapter_path]
    return TransformersEngine(model_path, **kwargs)


def embed_texts(engine, texts: Sequence[str], chunk_size: int = PREDICATE_INFER_CHUNK):
    from swift.infer_engine import InferRequest
    requests = [InferRequest(messages=[{"role": "user", "content": text}]) for text in texts]
    responses = []
    for start in range(0, len(requests), chunk_size):
        responses.extend(engine.infer(requests[start : start + chunk_size]))
    return responses


def embedding_matrix(engine, texts: Sequence[str]) -> np.ndarray:
    responses = embed_texts(engine, texts)
    rows = [response.data[0].embedding for response in responses]
    return np.asarray(rows, dtype=np.float32)
