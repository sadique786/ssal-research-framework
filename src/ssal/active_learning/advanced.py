"""CPU-batched acquisition baselines for active-learning screening."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from ssal.active_learning.base import BaseQueryStrategy
from ssal.active_learning.utils import (
    collect_outputs,
    normalized,
    select_by_score,
    validate_query_context,
)


class _ModelStrategy(BaseQueryStrategy):
    strategy_name = "Strategy"

    def _validate(self, pool, query_size, dataset, model, device, batch_size) -> None:
        validate_query_context(
            pool, query_size, dataset, model, device, batch_size, self.strategy_name
        )


class EntropyStrategy(_ModelStrategy):
    """Select samples with maximum predictive entropy."""

    strategy_name = "Entropy"

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        indices = pool.unlabeled_indices
        probabilities, _ = collect_outputs(dataset, indices, model, device, batch_size)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(1)
        return select_by_score(indices, entropy.numpy(), query_size, largest=True)


class MarginStrategy(_ModelStrategy):
    """Select samples with the smallest top-two probability margin."""

    strategy_name = "Margin"

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        indices = pool.unlabeled_indices
        probabilities, _ = collect_outputs(dataset, indices, model, device, batch_size)
        if probabilities.shape[1] < 2:
            raise ValueError("Margin requires model outputs with at least two classes.")
        top_two = probabilities.topk(2, dim=1).values
        return select_by_score(
            indices, (top_two[:, 0] - top_two[:, 1]).numpy(), query_size, largest=False
        )


class KMeansStrategy(_ModelStrategy):
    """Select points nearest deterministic K-means centroids."""

    strategy_name = "K-means"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        indices = pool.unlabeled_indices
        _, features = collect_outputs(
            dataset,
            indices,
            model,
            device,
            batch_size,
            include_probabilities=False,
            include_features=True,
        )
        values = features.numpy()
        clusters = KMeans(n_clusters=query_size, random_state=self.seed, n_init=10).fit(
            values
        )
        selected: list[int] = []
        for centroid in clusters.cluster_centers_:
            distances = np.sum((values - centroid) ** 2, axis=1)
            for position in np.argsort(distances, kind="stable"):
                candidate = int(indices[position])
                if candidate not in selected:
                    selected.append(candidate)
                    break
        if len(selected) < query_size:
            for position in range(len(indices)):
                candidate = int(indices[position])
                if candidate not in selected:
                    selected.append(candidate)
                if len(selected) == query_size:
                    break
        return np.sort(np.asarray(selected, dtype=int))


class DensityStrategy(_ModelStrategy):
    """Select high local-density embeddings using k-nearest-neighbor distance."""

    strategy_name = "Density"

    def __init__(self, neighbors: int = 10) -> None:
        self.neighbors = neighbors

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        indices = pool.unlabeled_indices
        _, features = collect_outputs(
            dataset,
            indices,
            model,
            device,
            batch_size,
            include_probabilities=False,
            include_features=True,
        )
        count = len(indices)
        neighbors = min(max(2, self.neighbors + 1), count)
        if count == 1:
            density = np.ones(1)
        else:
            values = features.numpy()
            distances = (
                NearestNeighbors(n_neighbors=neighbors)
                .fit(values)
                .kneighbors(values, return_distance=True)[0]
            )
            density = 1.0 / (distances[:, 1:].mean(axis=1) + 1e-12)
        return select_by_score(indices, density, query_size, largest=True)


def _minimum_distances(
    points: torch.Tensor, centers: torch.Tensor, chunk_size: int = 1024
) -> torch.Tensor:
    """Compute nearest-center distances in chunks to avoid a full distance matrix."""
    values: list[torch.Tensor] = []
    for start in range(0, len(points), chunk_size):
        values.append(
            torch.cdist(points[start : start + chunk_size], centers).min(dim=1).values
        )
    return torch.cat(values)


class CoreSetStrategy(_ModelStrategy):
    """Greedy k-center coverage relative to labeled feature embeddings."""

    strategy_name = "Core-Set"

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        unlabeled = pool.unlabeled_indices
        labeled = pool.labeled_indices
        _, unlabeled_features = collect_outputs(
            dataset,
            unlabeled,
            model,
            device,
            batch_size,
            include_probabilities=False,
            include_features=True,
        )
        _, labeled_features = collect_outputs(
            dataset,
            labeled,
            model,
            device,
            batch_size,
            include_probabilities=False,
            include_features=True,
        )
        minimum = _minimum_distances(unlabeled_features, labeled_features)
        selected: list[int] = []
        for _ in range(query_size):
            position = int(torch.argmax(minimum).item())
            selected.append(position)
            update = _minimum_distances(
                unlabeled_features, unlabeled_features[position : position + 1]
            )
            minimum = torch.minimum(minimum, update)
            minimum[position] = -1
        return np.sort(unlabeled[np.asarray(selected, dtype=int)])


class BADGEStrategy(_ModelStrategy):
    """Seeded k-means++ selection over implicit predicted-gradient embeddings."""

    strategy_name = "BADGE"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        indices = pool.unlabeled_indices
        probabilities, features = collect_outputs(
            dataset, indices, model, device, batch_size, include_features=True
        )
        predicted = probabilities.argmax(1)
        residuals = probabilities.clone()
        residuals[torch.arange(len(indices)), predicted] -= 1
        norms = residuals.square().sum(1) * features.square().sum(1)
        rng = np.random.default_rng(self.seed)
        selected = (
            [int(rng.choice(len(indices), p=(norms / norms.sum()).numpy()))]
            if norms.sum() > 0
            else [0]
        )
        minimum = torch.full((len(indices),), torch.inf)
        for _ in range(1, query_size):
            center = selected[-1]
            distance = (
                norms
                + norms[center]
                - 2 * (residuals @ residuals[center]) * (features @ features[center])
            ).clamp_min(0)
            minimum = torch.minimum(minimum, distance)
            minimum[selected] = 0
            total = float(minimum.sum())
            if total == 0:
                choices = [
                    value for value in range(len(indices)) if value not in selected
                ]
                selected.append(choices[0])
            else:
                selected.append(
                    int(rng.choice(len(indices), p=(minimum / total).numpy()))
                )
        return np.sort(indices[np.asarray(selected, dtype=int)])


class HybridStrategy(_ModelStrategy):
    """Combine normalized entropy and distance from the labeled feature set."""

    strategy_name = "Hybrid"

    def __init__(self, entropy_weight: float = 0.5) -> None:
        if not 0.0 <= entropy_weight <= 1.0:
            raise ValueError("entropy_weight must be between zero and one.")
        self.entropy_weight = entropy_weight

    def query(
        self, pool, query_size, *, dataset=None, model=None, device=None, batch_size=128
    ):
        self._validate(pool, query_size, dataset, model, device, batch_size)
        unlabeled = pool.unlabeled_indices
        probabilities, features = collect_outputs(
            dataset, unlabeled, model, device, batch_size, include_features=True
        )
        _, labeled_features = collect_outputs(
            dataset,
            pool.labeled_indices,
            model,
            device,
            batch_size,
            include_probabilities=False,
            include_features=True,
        )
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(1).numpy()
        distance = _minimum_distances(features, labeled_features).numpy()
        score = self.entropy_weight * normalized(entropy) + (
            1 - self.entropy_weight
        ) * normalized(distance)
        return select_by_score(unlabeled, score, query_size, largest=True)
