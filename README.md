# SSAL Research Framework

A Python framework for CIFAR-10 supervised active-learning experiments and
incremental research toward self-supervised, class-balanced active learning.

> **Current scope:** the runnable pipeline provides a supervised ResNet-18
> active-learning baseline with Random Sampling, Least Confidence, Entropy,
> Margin, K-means representative sampling, Density, Core-Set, BADGE, and Hybrid
> acquisition. The repository also contains a deterministic four-rotation
> tensor helper and an optional ResNet-18 rotation head. Rotation SSL training,
> UMF, and CReGS are not integrated yet. The implemented screening variants
> should not be treated as a full reproduction of Wu et al. (2024).

## Requirements

- Python `>=3.11,<3.12`
- PyTorch and torchvision
- CIFAR-10 files available locally for a real experiment

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

The default CIFAR-10 root is `${HOME}/datasets/CIFAR10`. Set another location
with a Hydra override, for example `dataset.root=/path/to/CIFAR10`. The runner
allows torchvision to download CIFAR-10 when it is not already present, so
prepare the dataset before launching experiments on a network-restricted
server.

## Run the baseline

The default configuration uses Random Sampling:

```bash
python -m ssal.main
```

Each strategy can be selected through Hydra. For the screening budget (500
initial labels, 100 queried samples, three rounds, 50 epochs per round, seed
42), run Random with:

```bash
python -m ssal.main experiment=screening_cifar10
```

Strategy-group overrides replace that strategy group's values. The screening
profile is therefore paired with explicit budget overrides for the other
strategies:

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

The screening profile uses the existing CIFAR-10 transforms, ResNet-18 trained
from scratch, Adam optimizer, and configured training batch size. Hybrid's
default entropy weight is `0.5` and can be changed with
`active_learning.entropy_weight=...`.

## Results

Runs are written beneath `experiments/<dataset>/<experiment>/<strategy>/seed_<seed>/`.
The run directory contains the resolved configuration, environment metadata,
round metrics (`metrics.csv` and `history.json`), and `queries.json` with the
original dataset indices selected at each query plus before/after pool counts.
Metrics include train loss/accuracy, test loss/accuracy, test macro-F1 and
balanced accuracy, round runtime, and acquisition-query runtime.

## Strategy notes

- Entropy selects highest predictive entropy; Margin selects the smallest
  difference between the two largest class probabilities.
- K-means selects samples nearest cluster centroids. Density uses inverse mean
  distance to nearby unlabeled embeddings. Core-Set uses greedy k-center
  coverage relative to labeled embeddings.
- BADGE uses predicted-class gradient embeddings with seeded k-means++-style
  selection. Hybrid combines min-max normalized entropy and distance from the
  labeled feature set.
- These are operational screening definitions. K-means, Density, and Hybrid
  are not claims of exact published implementations.
- K-means, Core-Set, BADGE, and Hybrid can take considerably longer and use
  more memory than score-only methods. Feature vectors for the pool are held in
  CPU memory; Core-Set uses chunked distances, while BADGE computes its
  gradient distances without storing the full gradient-embedding matrix.

The active-learning pipeline ignores labels returned for unlabeled pool items
when computing acquisition scores. Selected values remain original dataset
indices.

## Tests and lint

The tests use synthetic tensors and mocked CIFAR-10 constructors; they do not
need a CIFAR-10 download.

```bash
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

## Project layout

```text
configs/                 Hydra dataset, model, experiment, and strategy configs
docs/                    Research roadmap and screening notes
src/ssal/active_learning  Pool, experiment loop, and acquisition strategies
src/ssal/data             CIFAR-10 data module and transforms
src/ssal/models           ResNet-18 classifier and optional rotation head
src/ssal/training         Supervised trainer and deterministic rotation helper
tests/unit                CPU-oriented unit tests
```

## Research reference

The project is motivated by Wu et al., “Self-supervised class-balanced active
learning with uncertainty-mastery fusion,” *Knowledge-Based Systems* 300
(2024), article 112192, [doi:10.1016/j.knosys.2024.112192](https://doi.org/10.1016/j.knosys.2024.112192).
The full SSAL method's rotation training, Uncertainty-Mastery Fusion, and
Class-Rebalanced Group Sampling remain future work in this repository.
