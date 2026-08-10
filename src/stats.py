"""Statistical routines: bootstrap, permutation tests, agreement metrics."""

from __future__ import annotations

from typing import Callable

import numpy as np


def cluster_bootstrap_ci(metric_fn: Callable, clusters: list,
                         n_bootstrap: int = 10000, alpha: float = 0.05,
                         random_seed: int = 42) -> tuple[float, float, float]:
    """Cluster-level bootstrap CI. Returns (estimate, lower, upper)."""
    raise NotImplementedError


def paired_permutation_test(metric_fn: Callable,
                            model_a_clusters: list, model_b_clusters: list,
                            n_permutations: int = 10000,
                            random_seed: int = 42) -> float:
    """Paired permutation test. Returns two-sided p-value."""
    raise NotImplementedError


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni correction for multiple comparisons."""
    raise NotImplementedError


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Cohen's kappa for pairwise inter-judge agreement."""
    raise NotImplementedError


def krippendorffs_alpha(judge_labels: dict[str, list[str]]) -> float:
    """Krippendorff's alpha across multiple judges."""
    raise NotImplementedError


def raw_agreement(labels_a: list[str], labels_b: list[str]) -> float:
    """Proportion of matching labels."""
    return sum(a == b for a, b in zip(labels_a, labels_b)) / len(labels_a)


def effect_size_cohens_d(values_a: np.ndarray, values_b: np.ndarray) -> float:
    """Cohen's d effect size."""
    pooled_std = np.sqrt((values_a.var() + values_b.var()) / 2)
    if pooled_std == 0:
        return 0.0
    return (values_a.mean() - values_b.mean()) / pooled_std
