from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR100

from ssal.data.base import BaseDataModule
from ssal.data.transforms import (
    get_cifar100_test_transform,
    get_cifar100_train_transform,
)


class CIFAR100DataModule(BaseDataModule):
    """Data module for CIFAR-100.

    Expected root layout:
        root/
            cifar-100-python/
                train
                test
                meta

    The root is the parent directory of ``cifar-100-python``.
    """

    def __init__(
        self,
        root: str | Path,
        train_batch_size: int = 128,
        test_batch_size: int = 256,
        num_workers: int = 0,
        download: bool = False,
    ) -> None:
        self.root = Path(root).expanduser()
        self.train_batch_size = int(train_batch_size)
        self.test_batch_size = int(test_batch_size)
        self.num_workers = int(num_workers)
        self.download = bool(download)

        if self.train_batch_size <= 0 or self.test_batch_size <= 0:
            raise ValueError("Batch sizes must be positive.")

        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        self._train_dataset: CIFAR100 | None = None
        self._test_dataset: CIFAR100 | None = None

    def setup(self) -> None:
        """Load CIFAR-100 training and test datasets."""

        self._train_dataset = CIFAR100(
            root=str(self.root),
            train=True,
            transform=get_cifar100_train_transform(),
            download=self.download,
        )

        self._test_dataset = CIFAR100(
            root=str(self.root),
            train=False,
            transform=get_cifar100_test_transform(),
            download=self.download,
        )

    def train_dataset(self) -> Dataset:
        """Return the augmented CIFAR-100 training dataset."""

        if self._train_dataset is None:
            self.setup()

        return self._train_dataset

    def acquisition_dataset(self) -> Dataset:
        """Return the training images with deterministic transforms."""

        if self._train_dataset is None:
            self.setup()

        return CIFAR100(
            root=str(self.root),
            train=True,
            transform=get_cifar100_test_transform(),
            download=False,
        )

    def test_dataset(self) -> Dataset:
        """Return the CIFAR-100 test dataset."""

        if self._test_dataset is None:
            self.setup()

        return self._test_dataset

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled CIFAR-100 training loader."""

        return DataLoader(
            self.train_dataset(),
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def test_dataloader(self) -> DataLoader:
        """Return the CIFAR-100 test loader."""

        return DataLoader(
            self.test_dataset(),
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
