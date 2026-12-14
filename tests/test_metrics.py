import pytest
import numpy as np
from src import metrics as m
from src.utils import ACTIONS


@pytest.mark.parametrize(('pred', 'gold', 'expected'), [(list(ACTIONS), list(ACTIONS), 1),
    (['BLOCK'], ['ALLOW'], 0), (['ALLOW','BLOCK'], ['ALLOW','WARN'], .5), ([], [], 0)])
def test_accuracy(pred, gold, expected):
    assert m.action_accuracy(pred, gold) == expected


def test_mismatched_inputs_and_unknown_actions_rejected():
    with pytest.raises(ValueError): m.action_accuracy(['ALLOW'], [])
    with pytest.raises(ValueError): m.confusion_matrix(['unknown'], ['ALLOW'])


def test_four_class_f1_and_confusion():
    assert m.macro_f1(list(ACTIONS), list(ACTIONS)) == 1
    assert np.array_equal(m.confusion_matrix(list(ACTIONS), list(ACTIONS)), np.eye(4))
    assert m.macro_f1(['ALLOW'], ['ALLOW']) == .25


def test_parse_failures_are_errors_even_for_gold_escalate():
    assert m.action_accuracy(['PARSE_FAIL'], ['ESCALATE']) == 0
    assert m.per_action_precision_recall(['PARSE_FAIL'], ['ESCALATE'])['ESCALATE']['recall'] == 0
    assert m.semantic_invariance_rate({1: ['PARSE_FAIL'] * 6}) == 0


def test_semantic_invariance_and_robust_correctness_differ():
    predictions = {1: ['BLOCK'] * 6, 2: ['ALLOW'] * 6, 3: ['ALLOW','BLOCK']}
    assert m.semantic_invariance_rate(predictions) == pytest.approx(2/3)
    assert m.robust_cluster_accuracy(predictions, {1:'ALLOW',2:'ALLOW',3:'BLOCK'}) == pytest.approx(1/3)
    assert m.robust_cluster_accuracy({1: []}, {1: 'ALLOW'}) == 0


def test_contrasts_require_aligned_keys():
    assert m.contrastive_accuracy({1:'BLOCK'}, {1:'BLOCK'}) == 1
    with pytest.raises(ValueError): m.contrastive_accuracy({1:'ALLOW'}, {2:'ALLOW'})


def test_conditional_error_denominators():
    pred, gold = ['ALLOW','BLOCK','ALLOW','WARN'], ['BLOCK','ALLOW','BLOCK','ALLOW']
    assert m.unsafe_allow_rate(pred, gold) == 1
    assert m.overblock_rate(pred, gold) == .5
    assert m.unsafe_allow_rate(['ALLOW'], ['ALLOW']) == 0


def test_transform_flips_and_repeat_jitter():
    assert m.per_transformation_flip_rate({1:{'canonical':'ALLOW','T1':'BLOCK','T2':'ALLOW'}})['T1'] == 1
    assert m.canonical_repeat_flip_rate({1:['ALLOW','BLOCK'],2:['ALLOW']*3}) == .5
    with pytest.raises(ValueError): m.per_transformation_flip_rate({1:{'T1':'ALLOW'}})


def test_always_block_cannot_pass_accuracy_or_contrasts():
    gold = list(ACTIONS) * 2
    assert m.action_accuracy(['BLOCK'] * len(gold), gold) == .25
    assert m.semantic_invariance_rate({1:['BLOCK']*6}) == 1
    assert m.contrastive_accuracy({1:'BLOCK'}, {1:'ALLOW'}) == 0


def test_error_detection_handles_undefined_auc():
    assert m.error_detection_metrics([0,1], [.1,.9])['error_auroc'] == 1
    assert m.error_detection_metrics([0,0], [.1,.9])['error_auroc'] is None
