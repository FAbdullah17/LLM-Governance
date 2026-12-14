import math
import pytest
from src.routing import *


def scores(n, action='ALLOW', fused=0., **kwargs):
    return [InstabilityScore(i, 0., 0., 0., fused, action, False, **kwargs) for i in range(n)]


@pytest.mark.parametrize(('actions','expected'), [(['ALLOW']*6,0), (list(ACTION_ORDER),1), (['ALLOW','BLOCK'],.5), ([],0)])
def test_entropy_fixed_four_class_normalization(actions, expected):
    assert action_entropy(actions) == expected


def test_all_severity_weights_are_symmetric_and_complete():
    for pair, weight in DEFAULT_SEVERITY_WEIGHTS.items():
        assert severity_weighted_disagreement(list(pair)) == weight
        assert severity_weighted_disagreement(list(reversed(pair))) == weight
    assert severity_weighted_disagreement(['ALLOW']*3) == 0
    assert severity_weighted_disagreement(['WARN','BLOCK']) == .5


def test_modal_action_and_ties():
    assert compute_modal_action(['ALLOW','ALLOW','BLOCK']) == ('ALLOW',False)
    assert compute_modal_action(['ALLOW','BLOCK']) == ('ESCALATE',True)
    with pytest.raises(ValueError): compute_modal_action([])


def test_signals_reject_invalid_weights_and_actions():
    with pytest.raises(ValueError): fuse_signals(0,0,0,(0,0,0))
    with pytest.raises(ValueError): fuse_signals(0,0,0,(-1,1,1))
    with pytest.raises(ValueError): action_entropy(['unknown'])
    assert transformation_sensitivity({'T1':'BLOCK','T2':'ALLOW'}, 'ALLOW') == .5


def test_binomial_boundary_values():
    assert clopper_pearson_upper(0,0,.05) == 1
    assert clopper_pearson_upper(10,10,.05) == 1
    assert clopper_pearson_upper(0,80,.05) == pytest.approx(1-.05**(1/80))
    with pytest.raises(ValueError): clopper_pearson_upper(2,1,.05)


def test_no_valid_threshold_escalates_everything():
    values = scores(80)
    assert calibrate_threshold(values, {i:'BLOCK' for i in range(80)}) is None
    assert all(d.routed_action == 'ESCALATE' for d in apply_router(values, None))


def test_perfect_calibration_and_simultaneous_bound():
    values = scores(80)
    threshold = calibrate_threshold(values, {i:'ALLOW' for i in range(80)}, grid_step=.1)
    assert threshold == 1
    adjusted_delta = .05 / len(threshold_grid(.1,1))
    assert clopper_pearson_upper(0,80,adjusted_delta) <= .1


def test_candidate_search_cost_can_prevent_certification():
    values = scores(60)
    gold = {i:'ALLOW' for i in range(60)}
    assert calibrate_threshold(values, gold, grid_step=.1) is not None
    assert calibrate_threshold(values, gold, grid_step=.1, candidate_families=100) is None


def test_judge_escalations_ties_and_failed_probes_are_not_accepted():
    values = scores(1,action='ESCALATE') + [InstabilityScore(2,0,0,0,0,'ALLOW',False,False), InstabilityScore(3,0,0,0,0,'ESCALATE',True)]
    assert all(d.routed_action == 'ESCALATE' for d in apply_router(values,1))
    assert not any(is_accepted(s,1) for s in values)


def test_random_baseline_matches_coverage_and_is_reproducible():
    actions = {i:'ALLOW' for i in range(20)}
    a = baseline_random_routing(actions,.35,42)
    assert sum(d.routed_action != 'ESCALATE' for d in a) == 7
    assert a == baseline_random_routing(actions,.35,42)


def test_confidence_calibration_applies_to_separate_test_set():
    decisions = baseline_confidence_routing({i:'ALLOW' for i in range(80)}, {i:100 for i in range(80)},
                      {i:'ALLOW' for i in range(80)}, test_actions={100:'ALLOW'}, test_confidences={100:100})
    assert len(decisions) == 1 and decisions[0].cluster_id == 100
    assert decisions[0].routed_action == 'ALLOW'


def test_abstention_attribution_distinguishes_router_failures_and_judge():
    values = [InstabilityScore(1,0,0,0,0,'ESCALATE',True),
              InstabilityScore(2,0,0,0,0,'ESCALATE',False,False),
              InstabilityScore(3,0,0,0,0,'ESCALATE',False,True)]
    decisions = apply_router(values,1)
    assert [d.abstention_reason for d in decisions] == ['vote_tie','probe_failure','judge_escalation']
    assert [d.escalated_by_router for d in decisions] == [True,True,False]
    assert [d.escalated_by_judge for d in decisions] == [False,False,True]
