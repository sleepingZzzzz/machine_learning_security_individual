"""Explicit, deterministic class selection and dataset fingerprints."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_classes(labels, num_classes: int | None, seed: int) -> list[int]:
    available = sorted(set(int(label) for label in labels))
    count = len(available) if num_classes is None else num_classes
    if not 1 <= count <= len(available):
        raise ValueError(f"num_classes must be between 1 and {len(available)}, got {count}")
    if count == len(available):
        return available
    return sorted(random.Random(seed).sample(available, count))


def validate_imagenet_indices(rows, per_class: int) -> None:
    ids = [row.image_id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("ImageNet index contains duplicate image IDs")
    counts = Counter(row.class_idx for row in rows)
    if set(counts) != set(range(1000)) or set(counts.values()) != {per_class}:
        raise ValueError(f"Expected 1000 classes with exactly {per_class} image(s) each")
