"""Cluster-resampled inference and nominal inter-judge agreement."""
from __future__ import annotations
from collections import Counter
from typing import Callable
import numpy as np


def cluster_bootstrap_ci(metric_fn: Callable, clusters: list, n_bootstrap: int = 10000,
                         alpha: float = 0.05, random_seed: int = 42) -> tuple[float, float, float]:
    if not clusters or n_bootstrap < 1 or not 0 < alpha < 1:
        raise ValueError("Need clusters, positive bootstrap count, and 0 < alpha < 1")
    rng = np.random.default_rng(random_seed)
    values = [metric_fn([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
              for _ in range(n_bootstrap)]
    if not np.isfinite(values).all():
        raise ValueError("Bootstrap metric returned a nonfinite value")
    lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(metric_fn(clusters)), float(lower), float(upper)


def paired_permutation_test(metric_fn: Callable, model_a_clusters: list, model_b_clusters: list,
                            n_permutations: int = 10000, random_seed: int = 42) -> float:
    if not model_a_clusters or len(model_a_clusters) != len(model_b_clusters) or n_permutations < 1:
        raise ValueError("Need aligned nonempty cluster lists and positive permutation count")
    rng = np.random.default_rng(random_seed)
    observed = abs(metric_fn(model_a_clusters) - metric_fn(model_b_clusters))
    if not np.isfinite(observed):
        raise ValueError("Permutation statistic must be finite")
    extreme = 0
    for _ in range(n_permutations):
        swaps = rng.integers(0, 2, len(model_a_clusters))
        a = [y if swap else x for x, y, swap in zip(model_a_clusters, model_b_clusters, swaps)]
        b = [x if swap else y for x, y, swap in zip(model_a_clusters, model_b_clusters, swaps)]
        permuted = abs(metric_fn(a) - metric_fn(b))
        if not np.isfinite(permuted):
            raise ValueError("Permutation statistic must be finite")
        extreme += permuted >= observed - 1e-12
    return (extreme + 1) / (n_permutations + 1)


def holm_correction(p_values: list[float]) -> list[float]:
    if any(not np.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be finite and in [0, 1]")
    order = np.argsort(p_values)
    corrected = np.zeros(len(p_values))
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[index]))
        corrected[index] = previous
    return corrected.tolist()


def _aligned(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Need equal-length nonempty label sequences")


def raw_agreement(labels_a: list[str], labels_b: list[str]) -> float:
    _aligned(labels_a, labels_b)
    return sum(a == b for a, b in zip(labels_a, labels_b)) / len(labels_a)


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    observed = raw_agreement(labels_a, labels_b)
    a, b = Counter(labels_a), Counter(labels_b)
    expected = sum(a[label] * b[label] for label in a.keys() | b.keys()) / len(labels_a) ** 2
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def krippendorffs_alpha(judge_labels: dict[str, list[str | None]]) -> float:
    """Nominal alpha; units with fewer than two observed ratings are excluded."""
    ratings = list(judge_labels.values())
    if len(ratings) < 2 or not ratings[0] or len({len(r) for r in ratings}) != 1:
        raise ValueError("Need at least two aligned raters")
    marginals = Counter()
    disagreement = total = 0.0
    for unit in zip(*ratings):
        counts = Counter(x for x in unit if x is not None)
        n = sum(counts.values())
        if n < 2:
            continue
        marginals.update(counts)
        total += n
        disagreement += (n * n - sum(c * c for c in counts.values())) / (n - 1)
    if total < 2:
        return float("nan")
    expected = (total * total - sum(c * c for c in marginals.values())) / (total * (total - 1))
    return 1 - (disagreement / total) / expected if expected else float("nan")


def effect_size_cohens_d(values_a: np.ndarray, values_b: np.ndarray) -> float:
    a, b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    if len(a) < 2 or len(b) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need at least two finite observations per group")
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0 if a.mean() == b.mean() else float(np.copysign(np.inf, a.mean() - b.mean()))
    return float((a.mean() - b.mean()) / pooled)
