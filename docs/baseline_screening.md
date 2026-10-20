# CIFAR-10 active-learning baseline screening

The screening profile uses CIFAR-10, 500 initial labels, queries of 100,
three rounds, 50 epochs per round, and seed 42. It trains ResNet-18 from
scratch with the existing optimizer and transforms.

Run Random with the profile:

```bash
python -m ssal.main experiment=screening_cifar10
```

For another strategy, use the profile plus explicit screening-budget overrides
because a Hydra strategy-group override replaces its group values:

```bash
python -m ssal.main experiment=screening_cifar10 active_learning=entropy \
  active_learning.initial_labeled_size=500 active_learning.query_size=100 \
  active_learning.num_rounds=3 active_learning.seed=42
```

Replace `entropy` with `least_confidence`, `margin`, `kmeans`, `density`,
`core_set`, `badge`, or `hybrid`. Hybrid uses `entropy_weight=0.5` by default.

K-means, Core-Set, BADGE, and Hybrid retain feature embeddings for the current
pool on CPU. Core-Set uses chunked distances and BADGE uses implicit gradient
distances, but these strategies are substantially slower and more memory
intensive than score-only acquisition on large pools.
