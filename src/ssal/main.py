from __future__ import annotations

from time import perf_counter

import hydra
import torch
from omegaconf import DictConfig

from ssal.active_learning import (
    ActiveLearningExperiment,
    ActiveLearningPool,
    BADGEStrategy,
    CoreSetStrategy,
    DensityStrategy,
    EntropyStrategy,
    HybridStrategy,
    KMeansStrategy,
    MarginStrategy,
    RandomSamplingStrategy,
)
from ssal.active_learning.least_confidence import LeastConfidenceStrategy
from ssal.data import CIFAR10DataModule, CIFAR100DataModule
from ssal.experiments import ExperimentLogger, ExperimentRun
from ssal.models import ResNet18Classifier
from ssal.training import SupervisedTrainer
from ssal.utils import get_device, set_seed


def run_active_learning(
    cfg: DictConfig,
    logger: ExperimentLogger,
    device: torch.device | None = None,
) -> ActiveLearningExperiment:
    """Run the configured active learning experiment."""

    if device is None:
        device = get_device(cfg.device)

    dataset_name = str(cfg.dataset.get("name", "cifar10")).lower()

    data_module_kwargs = {
        "root": cfg.dataset.root,
        "train_batch_size": cfg.dataset.train.batch_size,
        "test_batch_size": cfg.dataset.test.batch_size,
        "num_workers": cfg.dataset.train.num_workers,
    }

    if dataset_name == "cifar10":
        # Read from attached Kaggle Input/local dataset; never download.
        data = CIFAR10DataModule(
            **data_module_kwargs,
            download=bool(cfg.dataset.get("download", False)),
        )
    elif dataset_name == "cifar100":
        data = CIFAR100DataModule(
            **data_module_kwargs,
            download=bool(cfg.dataset.get("download", False)),
        )
    else:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            "Supported datasets: cifar10, cifar100."
        )

    configured_classes = cfg.dataset.get("num_classes")
    model_classes = cfg.model.get("num_classes")

    # Validate class counts when the configuration supplies both values.
    # Minimal legacy unit-test configurations may omit dataset.num_classes.
    if configured_classes is not None and model_classes is not None:
        if int(model_classes) != int(configured_classes):
            raise ValueError(
                f"Dataset/model class-count mismatch: "
                f"dataset.num_classes={configured_classes}, "
                f"model.num_classes={model_classes}."
            )

    train_dataset = data.train_dataset()
    acquisition_dataset = data.acquisition_dataset()
    test_loader = data.test_dataloader()

    model = ResNet18Classifier(
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.experiment.training.learning_rate,
    )

    trainer = SupervisedTrainer(
        model=model,
        device=device,
        optimizer=optimizer,
    )

    pool = ActiveLearningPool(
        dataset_size=len(train_dataset),
        initial_labeled_size=cfg.active_learning.initial_labeled_size,
        seed=cfg.active_learning.seed,
    )

    strategy_name = str(cfg.active_learning.name).lower()
    if strategy_name == "random":
        strategy = RandomSamplingStrategy(seed=cfg.active_learning.seed)
    elif strategy_name == "least_confidence":
        strategy = LeastConfidenceStrategy()
    elif strategy_name == "entropy":
        strategy = EntropyStrategy()
    elif strategy_name == "margin":
        strategy = MarginStrategy()
    elif strategy_name == "kmeans":
        strategy = KMeansStrategy(seed=cfg.active_learning.seed)
    elif strategy_name == "density":
        strategy = DensityStrategy()
    elif strategy_name == "core_set":
        strategy = CoreSetStrategy()
    elif strategy_name == "badge":
        strategy = BADGEStrategy(seed=cfg.active_learning.seed)
    elif strategy_name == "hybrid":
        strategy = HybridStrategy(
            entropy_weight=float(cfg.active_learning.get("entropy_weight", 0.5))
        )
    else:
        raise ValueError(f"Unsupported active-learning strategy: {strategy_name}")

    experiment = ActiveLearningExperiment(
        dataset=train_dataset,
        acquisition_dataset=acquisition_dataset,
        pool=pool,
        strategy=strategy,
    )

    num_rounds = cfg.active_learning.num_rounds
    epochs = cfg.experiment.training.epochs
    batch_size = cfg.dataset.train.batch_size
    query_size = cfg.active_learning.query_size

    print(f"Initial labeled: {pool.num_labeled:,}")
    print(f"Initial unlabeled: {pool.num_unlabeled:,}")

    for round_index in range(1, num_rounds + 1):
        round_start = perf_counter()
        metrics = experiment.run_round(
            trainer=trainer,
            test_loader=test_loader,
            epochs=epochs,
            batch_size=batch_size,
        )

        evaluated_labeled = pool.num_labeled
        evaluated_unlabeled = pool.num_unlabeled
        query_runtime = 0.0
        print(
            f"Round [{round_index}/{num_rounds}] | "
            f"Train Loss: {metrics['train_loss']:.4f} | "
            f"Train Acc: "
            f"{metrics['train_accuracy'] * 100:.2f}% | "
            f"Test Loss: {metrics['test_loss']:.4f} | "
            f"Test Acc: "
            f"{metrics['test_accuracy'] * 100:.2f}%"
        )

        if round_index < num_rounds:
            query_start = perf_counter()
            selected = experiment.query(
                query_size=query_size,
                trainer=trainer,
                batch_size=batch_size,
            )
            query_runtime = perf_counter() - query_start

            experiment.update_pool(selected)
            logger.log_query(
                round_index,
                selected,
                labeled_before=evaluated_labeled,
                unlabeled_before=evaluated_unlabeled,
                labeled_after=pool.num_labeled,
                unlabeled_after=pool.num_unlabeled,
            )

            print(
                f"After query | "
                f"Labeled: {pool.num_labeled:,} | "
                f"Unlabeled: {pool.num_unlabeled:,}"
            )

        metrics["round_runtime_seconds"] = perf_counter() - round_start
        metrics["acquisition_query_runtime_seconds"] = query_runtime
        logger.log_round(
            round_index=round_index,
            metrics=metrics,
            labeled_samples=evaluated_labeled,
            unlabeled_samples=evaluated_unlabeled,
        )

    return experiment


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Run the SSAL active learning experiment."""
    set_seed(cfg.seed)
    device = get_device(cfg.device)

    run = ExperimentRun(cfg)
    run.create()
    run.save_config()
    run.save_metadata(
        device=str(device),
    )

    logger = ExperimentLogger(
        run_dir=run.run_dir,
    )

    print("=" * 60)
    print("SSAL Research Framework")
    print("=" * 60)
    print(f"Experiment: {cfg.experiment.name}")
    print(f"Dataset: {cfg.dataset.name}")
    print(f"Model: {cfg.model.name}")
    print(f"Device: {device}")
    print(f"Seed: {cfg.seed}")
    print(f"Run directory: {run.run_dir}")
    print("=" * 60)

    run_active_learning(
        cfg=cfg,
        logger=logger,
        device=device,
    )

    logger.save()
    print(f"Metrics saved to: {run.run_dir}")


if __name__ == "__main__":
    main()
