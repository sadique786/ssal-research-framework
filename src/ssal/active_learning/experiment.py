from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader, Dataset, Subset

from ssal.active_learning.base import BaseQueryStrategy
from ssal.active_learning.pool import ActiveLearningPool
from ssal.training import SupervisedTrainer


class ActiveLearningExperiment:
    """Coordinate training, evaluation, and querying for active learning."""

    def __init__(
        self,
        dataset: Dataset[Any],
        pool: ActiveLearningPool,
        strategy: BaseQueryStrategy,
        acquisition_dataset: Dataset[Any] | None = None,
    ) -> None:
        if len(dataset) != pool.dataset_size:
            raise ValueError("Dataset size must match the active learning pool size.")

        if acquisition_dataset is None:
            acquisition_dataset = dataset

        if len(acquisition_dataset) != pool.dataset_size:
            raise ValueError(
                "Acquisition dataset size must match the active learning pool size."
            )

        self.dataset = dataset
        self.acquisition_dataset = acquisition_dataset
        self.pool = pool
        self.strategy = strategy
        self.history: list[dict[str, float]] = []

    def create_labeled_dataloader(
        self,
        batch_size: int,
    ) -> DataLoader[Any]:
        """Create a data loader containing only labeled samples."""

        labeled_dataset = Subset(
            self.dataset,
            self.pool.labeled_indices,
        )

        return DataLoader(
            labeled_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

    def run_round(
        self,
        trainer: SupervisedTrainer,
        test_loader: DataLoader[Any],
        epochs: int,
        batch_size: int,
    ) -> dict[str, float]:
        """Train and evaluate for one active learning round."""

        if epochs <= 0:
            raise ValueError("Epochs must be greater than zero.")

        train_loader = self.create_labeled_dataloader(
            batch_size=batch_size,
        )

        train_metrics: dict[str, float] = {}

        for _ in range(epochs):
            train_metrics = trainer.train_epoch(
                train_loader,
            )

        test_metrics = trainer.evaluate(
            test_loader,
        )

        metrics = {
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        }

        self.history.append(metrics)

        return metrics

    def query(
        self,
        query_size: int,
        *,
        trainer: SupervisedTrainer | None = None,
        batch_size: int = 128,
    ) -> list[int]:
        """Select original dataset indices from the unlabeled pool."""

        kwargs: dict[str, Any] = {"batch_size": batch_size}
        if trainer is not None:
            kwargs["model"] = trainer.model
            kwargs["device"] = trainer.device

        selected = self.strategy.query(
            self.pool,
            query_size=query_size,
            dataset=self.acquisition_dataset,
            **kwargs,
        )
        return selected.tolist()

    def update_pool(
        self,
        selected_indices: list[int],
    ) -> None:
        """Move selected samples into the labeled pool."""

        self.pool.update(
            selected_indices,
        )
