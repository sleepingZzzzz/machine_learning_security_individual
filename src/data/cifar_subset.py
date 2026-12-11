"""Balanced CIFAR-10 test subset (deterministic), yielding [0,1] tensors.

Supplementary experiment with a separate dataset and model family. The CIFAR-10
test set is already 1000/class; we draw a deterministic balanced subset
(``per_class`` images per class, fixed seed) so the evaluated set is reproducible.
RobustBench CIFAR-10 models take [0,1] 32x32 input, so we only apply ToTensor.
"""

from __future__ import annotations

import random
from pathlib import Path

from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from src.config import CIFAR10_DIR, CIFAR10_PER_CLASS, DEFAULT_SEED
from src.data.selection import select_classes


class CIFAR10Balanced(Dataset):
    """Deterministic balanced subset of the CIFAR-10 test set ([0,1] tensors)."""

    def __init__(
        self,
        root: Path | str | None = None,
        per_class: int = CIFAR10_PER_CLASS,
        seed: int = DEFAULT_SEED,
        num_classes: int | None = None,
        selection_seed: int = DEFAULT_SEED,
    ):
        root = str(root or CIFAR10_DIR)
        self.base = CIFAR10(
            root=root, train=False, download=False, transform=transforms.ToTensor()
        )

        by_class: dict[int, list[int]] = {}
        for idx, label in enumerate(self.base.targets):
            by_class.setdefault(int(label), []).append(idx)

        rnd = random.Random(seed)
        selected: list[int] = []
        for cls in sorted(by_class):
            pool = sorted(by_class[cls])
            if not 1 <= per_class <= len(pool):
                raise ValueError(f"Invalid per_class={per_class} for class {cls}")
            selected.extend(sorted(rnd.sample(pool, per_class)))
        # Draw the original balanced subset first: class filtering must not change
        # the samples selected within the remaining classes.
        self.classes = select_classes(by_class, num_classes, selection_seed)
        self.selected = [i for i in selected if int(self.base.targets[i]) in self.classes]
        self.per_class = per_class
        self.sample_seed = seed

    def __len__(self) -> int:
        return len(self.selected)

    def __getitem__(self, i: int):
        return self.base[self.selected[i]]
