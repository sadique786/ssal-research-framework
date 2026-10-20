"""Shared, label-free utilities for acquisition strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from ssal.active_learning.pool import ActiveLearningPool


def validate_query_context(
    pool: ActiveLearningPool,
    query_size: int,
    dataset: Dataset[Any] | None,
    model: nn.Module | None,
    device: torch.device | None,
    batch_size: int,
    strategy_name: str,
) -> None:
    """Validate the common requirements for model-based acquisition."""
    if query_size <= 0:
        raise ValueError("query_size must be greater than zero.")
    if query_size > pool.num_unlabeled:
        raise ValueError("query_size cannot exceed the number of unlabeled samples.")
    if dataset is None or model is None or device is None:
        raise ValueError(f"{strategy_name} requires dataset, model, and device.")
    if len(dataset) != pool.dataset_size:
        raise ValueError("Dataset size must match the active learning pool.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")


def collect_outputs(
    dataset: Dataset[Any],
    indices: np.ndarray,
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    *,
    include_probabilities: bool = True,
    include_features: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Collect predictions/features for explicit indices without reading labels."""
    if include_features and not callable(getattr(model, "extract_features", None)):
        raise ValueError("Strategy requires a model with extract_features().")

    loader = DataLoader(
        Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=False
    )
    was_training = model.training
    probability_batches: list[torch.Tensor] = []
    feature_batches: list[torch.Tensor] = []
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                images = batch[0].to(device)
                if include_probabilities:
                    probability_batches.append(
                        torch.softmax(model(images), dim=1).cpu()
                    )
                if include_features:
                    feature_batches.append(model.extract_features(images).cpu())
    finally:
        model.train(was_training)

    probabilities = torch.cat(probability_batches) if include_probabilities else None
    features = torch.cat(feature_batches) if include_features else None
    return probabilities, features


def select_by_score(
    indices: np.ndarray,
    scores: np.ndarray,
    query_size: int,
    *,
    largest: bool,
) -> np.ndarray:
    """Select stable score extrema and return sorted original dataset indices."""
    order = np.argsort(-scores if largest else scores, kind="stable")
    return np.sort(indices[order[:query_size]])


def normalized(values: np.ndarray) -> np.ndarray:
    """Min-max normalize safely for degenerate score vectors."""
    minimum = float(values.min())
    span = float(values.max()) - minimum
    if span == 0.0:
        return np.zeros_like(values, dtype=float)
    return (values - minimum) / span
