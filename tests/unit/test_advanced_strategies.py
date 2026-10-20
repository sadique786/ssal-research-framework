import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from ssal.active_learning import (
    BADGEStrategy,
    CoreSetStrategy,
    DensityStrategy,
    EntropyStrategy,
    HybridStrategy,
    KMeansStrategy,
    MarginStrategy,
)
from ssal.active_learning.pool import ActiveLearningPool


class ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.register_buffer(
            "logits",
            torch.tensor(
                [
                    [8.0, 0.0],
                    [1.0, 0.9],
                    [0.0, 8.0],
                    [1.0, 1.0],
                    [5.0, 0.0],
                    [0.5, 0.4],
                    [2.0, 0.0],
                    [0.0, 2.0],
                ]
            ),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits[images[:, 0].long()] + self.anchor * 0

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return images[:, 1:]


def make_case(labels: torch.Tensor | None = None):
    features = torch.stack(
        [torch.arange(8, dtype=torch.float32), torch.arange(8, dtype=torch.float32)],
        dim=1,
    )
    dataset = TensorDataset(
        features, torch.zeros(8, dtype=torch.long) if labels is None else labels
    )
    return dataset, ActiveLearningPool(8, 2, seed=4), ToyModel()


@pytest.mark.parametrize(
    "strategy",
    [
        EntropyStrategy(),
        MarginStrategy(),
        KMeansStrategy(seed=7),
        DensityStrategy(neighbors=2),
        CoreSetStrategy(),
        BADGEStrategy(seed=7),
        HybridStrategy(),
    ],
)
def test_advanced_strategies_return_valid_indices_and_restore_state(strategy) -> None:
    dataset, pool, model = make_case()
    model.train()

    selected = strategy.query(
        pool,
        2,
        dataset=dataset,
        model=model,
        device=torch.device("cpu"),
        batch_size=2,
    )

    assert len(selected) == 2
    assert len(np.unique(selected)) == 2
    assert np.all(np.isin(selected, pool.unlabeled_indices))
    assert model.training


def test_entropy_and_margin_select_the_most_uncertain_pool_sample() -> None:
    dataset, pool, model = make_case()
    probabilities = torch.softmax(model(dataset.tensors[0]), dim=1)
    unlabeled = pool.unlabeled_indices
    entropy = -(probabilities * probabilities.log()).sum(1)
    margin = probabilities.topk(2, dim=1).values
    expected_entropy = int(unlabeled[entropy[unlabeled].argmax()])
    expected_margin = int(
        unlabeled[(margin[unlabeled, 0] - margin[unlabeled, 1]).argmin()]
    )

    entropy_selected = EntropyStrategy().query(
        pool, 1, dataset=dataset, model=model, device=torch.device("cpu")
    )
    margin_selected = MarginStrategy().query(
        pool, 1, dataset=dataset, model=model, device=torch.device("cpu")
    )

    assert entropy_selected.tolist() == [expected_entropy]
    assert margin_selected.tolist() == [expected_margin]


@pytest.mark.parametrize("strategy", [KMeansStrategy(9), BADGEStrategy(9)])
def test_seeded_strategies_are_reproducible(strategy) -> None:
    dataset, pool, model = make_case()
    duplicate = type(strategy)(9)
    first = strategy.query(
        pool, 2, dataset=dataset, model=model, device=torch.device("cpu")
    )
    second = duplicate.query(
        pool, 2, dataset=dataset, model=model, device=torch.device("cpu")
    )
    assert np.array_equal(first, second)


def test_feature_strategies_ignore_hidden_labels_and_handle_degenerate_features() -> (
    None
):
    dataset, pool, model = make_case()
    changed_labels = TensorDataset(dataset.tensors[0], torch.arange(8) % 2)
    for strategy in (DensityStrategy(), CoreSetStrategy(), HybridStrategy()):
        first = strategy.query(
            pool, 1, dataset=dataset, model=model, device=torch.device("cpu")
        )
        second = strategy.query(
            pool, 1, dataset=changed_labels, model=model, device=torch.device("cpu")
        )
        assert np.array_equal(first, second)


def test_model_strategies_reject_missing_context_and_invalid_size() -> None:
    dataset, pool, model = make_case()
    with pytest.raises(ValueError, match="requires dataset"):
        EntropyStrategy().query(pool, 1)
    with pytest.raises(ValueError, match="greater than zero"):
        MarginStrategy().query(
            pool, 0, dataset=dataset, model=model, device=torch.device("cpu")
        )


def test_density_handles_a_tiny_pool_with_zero_distances() -> None:
    class ZeroFeatureModel(ToyModel):
        def extract_features(self, images: torch.Tensor) -> torch.Tensor:
            return torch.zeros(len(images), 2)

    features = torch.arange(3, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(features, torch.tensor([9, 8, 7]))
    pool = ActiveLearningPool(3, 1, seed=1)

    selected = DensityStrategy(neighbors=10).query(
        pool,
        1,
        dataset=dataset,
        model=ZeroFeatureModel(),
        device=torch.device("cpu"),
    )

    assert len(selected) == 1
    assert selected[0] in pool.unlabeled_indices
