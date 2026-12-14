import numpy as np
import pytest
from src.stats import *


def test_cluster_bootstrap_is_reproducible_and_keeps_clusters_intact():
    seen = []
    clusters = [[1,1], [0,0], [1,1]]
    def metric(sample):
        seen.extend(sample)
        return np.mean([np.mean(group) for group in sample])
    result = cluster_bootstrap_ci(metric,clusters,100,random_seed=42)
    assert result == cluster_bootstrap_ci(metric,clusters,100,random_seed=42)
    assert result[1] <= result[0] <= result[2]
    assert all(group in clusters for group in seen)


def test_paired_permutation_null_and_strong_difference():
    assert paired_permutation_test(np.mean,[1]*12,[1]*12,200) == 1
    assert paired_permutation_test(np.mean,[1]*12,[0]*12,1000) < .01


def test_holm_restores_original_order_and_is_monotone():
    assert holm_correction([.03,.01,.04]) == pytest.approx([.06,.03,.06])
    with pytest.raises(ValueError): holm_correction([float('nan')])


def test_nominal_agreement_against_known_values():
    assert raw_agreement(['a','a','b','b'],['a','b','a','b']) == .5
    assert cohens_kappa(['a','a','b','b'],['a','b','a','b']) == 0
    assert cohens_kappa(['a','b'],['a','b']) == 1
    assert krippendorffs_alpha({'a':['x','y','x'],'b':['x','y','x']}) == 1
    assert krippendorffs_alpha({'a':['x','x'],'b':['y','y']}) == pytest.approx(-.5)
    assert krippendorffs_alpha({'a':['x',None,'y'],'b':['x','y','y']}) == 1


def test_effect_size_uses_sample_pooled_variance():
    assert effect_size_cohens_d(np.array([1,2,3]),np.array([2,3,4])) == -1
    with pytest.raises(ValueError): effect_size_cohens_d(np.array([1]),np.array([2]))


def test_nonfinite_permutation_statistic_is_rejected():
    with pytest.raises(ValueError,match='finite'):
        paired_permutation_test(lambda _: float('nan'),[1],[2],10)
