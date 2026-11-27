# Copyright 2025 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sampler that ensures each batch contains at most one sample per (image, subject, object) triplet."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any, Iterator, Optional

import numpy as np
import torch
from torch.utils.data import Sampler


_OBJECT_REF_PATTERN = re.compile(r"<\|object_ref_start\|>(.*?)<\|object_ref_end\|>")


def extract_triplet_key(
    example: dict[str, Any],
    prompt_key: str = "messages",
    image_key: str = "images",
    image_dir: Optional[str] = None,
    fallback_index: Optional[int] = None,
) -> tuple[str, str, str]:
    """Extract (image_path, subject, object) triplet key from a dataset row."""
    prompt_value = example.get(prompt_key, "")
    if isinstance(prompt_value, np.ndarray):
        prompt_value = prompt_value.tolist()

    prompt_text = ""
    if isinstance(prompt_value, list) and len(prompt_value) > 0:
        first_item = prompt_value[0]
        if isinstance(first_item, dict):
            prompt_text = first_item.get("content", "")
        else:
            prompt_text = str(first_item)
    elif isinstance(prompt_value, str):
        prompt_text = prompt_value

    refs = _OBJECT_REF_PATTERN.findall(prompt_text)
    subject = refs[0].strip() if len(refs) > 0 else ""
    obj = refs[1].strip() if len(refs) > 1 else ""

    image_path = ""
    if image_key in example:
        images = example[image_key]
        if isinstance(images, np.ndarray):
            images = images.tolist()
        if isinstance(images, list) and len(images) > 0:
            image_path = images[0]
        elif isinstance(images, str):
            image_path = images

    if isinstance(image_path, str):
        if image_path.startswith("file://"):
            image_path = image_path[7:]
        if image_dir is not None and image_path and not os.path.isabs(image_path):
            image_path = os.path.join(image_dir, image_path)
    else:
        image_path = str(image_path)

    if not subject and not obj and fallback_index is not None:
        return ("__unique__", str(fallback_index), "")

    return (image_path, subject, obj)


def build_triplet_groups(
    dataset: Any,
    prompt_key: str = "messages",
    image_key: str = "images",
    image_dir: Optional[str] = None,
) -> dict[tuple[str, str, str], list[int]]:
    """Group dataset indices by triplet key."""
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for idx in range(len(dataset)):
        example = dataset.dataset[idx]
        key = extract_triplet_key(
            example,
            prompt_key=prompt_key,
            image_key=image_key,
            image_dir=image_dir,
            fallback_index=idx,
        )
        groups[key].append(idx)
    return dict(groups)


class UniqueTripletSampler(Sampler[int]):
    """
    Yield one index per unique triplet per epoch.

    Because each yielded index maps to a distinct triplet, any consecutive
    ``batch_size`` indices form a batch without duplicate triplets.
    Duplicate rows for the same triplet are rotated across epochs.
    """

    def __init__(
        self,
        data_source: Any,
        batch_size: int,
        seed: int = 1,
        shuffle: bool = True,
        drop_last: bool = True,
        prompt_key: str = "messages",
        image_key: str = "images",
        image_dir: Optional[str] = None,
    ) -> None:
        self.data_source = data_source
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.prompt_key = prompt_key
        self.image_key = image_key
        self.image_dir = image_dir
        self.epoch = 0

        self.triplet_to_indices = build_triplet_groups(
            data_source,
            prompt_key=prompt_key,
            image_key=image_key,
            image_dir=image_dir,
        )
        self.num_unique_triplets = len(self.triplet_to_indices)
        duplicate_groups = sum(1 for indices in self.triplet_to_indices.values() if len(indices) > 1)
        print(
            f"UniqueTripletSampler: {len(data_source)} samples, "
            f"{self.num_unique_triplets} unique triplets, "
            f"{duplicate_groups} triplets with duplicates"
        )

    def __len__(self) -> int:
        if self.drop_last:
            return (self.num_unique_triplets // self.batch_size) * self.batch_size
        return self.num_unique_triplets

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "seed": self.seed}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.epoch = state_dict.get("epoch", 0)
        self.seed = state_dict.get("seed", self.seed)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        triplet_keys = list(self.triplet_to_indices.keys())
        if self.shuffle:
            perm = torch.randperm(len(triplet_keys), generator=generator).tolist()
            triplet_keys = [triplet_keys[i] for i in perm]

        indices: list[int] = []
        for key in triplet_keys:
            group = self.triplet_to_indices[key]
            indices.append(group[self.epoch % len(group)])

        if self.shuffle:
            perm = torch.randperm(len(indices), generator=generator).tolist()
            indices = [indices[i] for i in perm]

        if self.drop_last:
            indices = indices[: len(self)]

        yield from indices
