# SSAL Research Framework

This repository is a research framework for studying active learning with limited labeled data, with a long-term goal of reproducing **Self-supervised Class-Balanced Active Learning with Uncertainty-Mastery Fusion (SSAL)** by Wu et al. (2024).

The intended experiment repeatedly trains an image classifier on a small labeled subset, scores examples in the unlabeled training pool, queries a batch for annotation, and adds those examples to the labeled subset. Experiments compare acquisition strategies under the same dataset, model, training schedule, seed, and query budget. The longer-term research target combines rotation-prediction self-supervision, Uncertainty-Mastery Fusion (UMF), and Class-Rebalanced Group Sampling (CReGS).

## Current implementation

The runnable pipeline currently supports CIFAR-10 with a CIFAR-adjusted ResNet-18 trained from scratch and these acquisition strategies:

- Random Sampling
- Least Confidence
- Entropy
- Margin
- K-means representative sampling
- Density sampling
- Core-Set (greedy k-center)
- BADGE
- Hybrid uncertainty and diversity

The repository also includes a deterministic four-rotation tensor helper and an optional four-class rotation head on ResNet-18. **Rotation SSL training is not connected to the active-learning loop. UMF and CReGS are not implemented.** This project is therefore an active-learning baseline and research scaffold, not yet a complete SSAL reproduction.

K-means, Density, and Hybrid use the operational definitions implemented here; their names do not imply exact reproduction of a particular published variant.

## Experiment flow

1. Create reproducible labeled and unlabeled index pools from the CIFAR-10 training split.
2. Train the classifier on labeled images with the existing random training augmentations.
3. Score unlabeled images using deterministic acquisition preprocessing. Acquisition methods use image inputs, model predictions, or model features, and do not use hidden labels.
4. Query original dataset indices and move those indices into the labeled pool.
5. Evaluate on the separate CIFAR-10 test split and save per-round metrics and query history.

## Requirements and installation

- Python `>=3.11,<3.12`
- PyTorch and torchvision
- CIFAR-10 data, downloaded by torchvision when absent or already available locally

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

The default dataset root is `${HOME}/datasets/CIFAR10`. Override it with Hydra, for example `dataset.root=/path/to/CIFAR10`.

## Run experiments

The default configuration runs the Random Sampling baseline:

```bash
python -m ssal.main
```

The CIFAR-10 screening profile sets 500 initial labeled examples, query size 100, three rounds, 50 training epochs per round, and seed 42:

```bash
python -m ssal.main experiment=screening_cifar10
```

Choose another strategy by overriding the Hydra strategy group. Since the strategy config has its own budget values, restate the screening budget in the command:

```bash
python -m ssal.main experiment=screening_cifar10 active_learning=least_confidence active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=entropy active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=margin active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=kmeans active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=density active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=core_set active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=badge active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
python -m ssal.main experiment=screening_cifar10 active_learning=hybrid active_learning.initial_labeled_size=500 active_learning.query_size=100 active_learning.num_rounds=3 active_learning.seed=42
```

All strategies use the configured CIFAR-10 transforms, ResNet-18 architecture, Adam optimizer, and training batch size. Hybrid's entropy weight defaults to 0.5 and can be set with `active_learning.entropy_weight=...`.

## Results and resource notes

Each run is saved under `experiments/<dataset>/<experiment>/<strategy>/seed_<seed>/`. The directory contains the resolved configuration, metadata, `metrics.csv`, `history.json`, and `queries.json`. Round metrics include train loss and accuracy, test loss and accuracy, test macro-F1, balanced accuracy, round runtime, and acquisition-query runtime. Query history stores the selected original dataset indices and pool counts before and after each query.

K-means, Core-Set, BADGE, and Hybrid can be slower and more memory-intensive than uncertainty-only strategies. They retain pool feature embeddings in CPU memory; Core-Set uses chunked distance calculations, and BADGE avoids materializing its full gradient-embedding matrix.

## Tests

Tests use synthetic CPU tensors and mocked CIFAR-10 datasets; they do not require a dataset download.

```bash
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

## Research reference

Wu, Yan-Xue, et al. “Self-supervised class-balanced active learning with uncertainty-mastery fusion.” *Knowledge-Based Systems*, vol. 300, 2024, article 112192. [https://doi.org/10.1016/j.knosys.2024.112192](https://doi.org/10.1016/j.knosys.2024.112192)
