import pytest
from scripts.run_router_v2 import features,rule,select_threshold,summarize


def cluster(action='WARN'):
    def response(a=action,repeat=0):
        return {'action':a,'confidence':90,'parse_success':True,'tokens_used':10,'repeat_index':repeat}
    canonical=response()
    transforms={f'T{i}':response() for i in range(1,6)}
    return {'cluster_id':0,'split':'calibration','gold':'WARN','canonical':canonical,
            'transforms':transforms,'probes':[canonical,*transforms.values()],
            'repeats':[canonical,response(repeat=1),response(repeat=2)]}


SEVERITY={('ALLOW','WARN'):.5,('ALLOW','BLOCK'):1.,('ALLOW','ESCALATE'):.5,
          ('WARN','BLOCK'):.5,('WARN','ESCALATE'):.25,('BLOCK','ESCALATE'):.25}


def test_features_ignore_reference_labels_and_account_for_every_call():
    cs={m:[cluster()] for m in ['a','b','c','d']}
    before=features(cs,SEVERITY)
    for rows in cs.values():rows[0]['gold']='BLOCK'
    assert features(cs,SEVERITY)==before
    row=before[0]
    assert (row['canonical_calls'],row['probes_calls'],row['ensemble_calls'],row['combined_calls'],row['repeat_calls'])==(1,6,4,9,8)
    assert row['combined_tokens']==90 and row['repeat_tokens']==80
    assert 'gold' not in row


def test_three_peer_agreement_and_ensemble_are_not_unanimity_or_plurality():
    cs={m:[cluster()] for m in ['a','b','c','d']};cs['a']=[cluster('BLOCK')]
    fs={r['model_id']:r for r in features(cs,SEVERITY)}
    assert not rule(fs['a'],'agreement_gate')[2]
    assert rule(fs['b'],'agreement_gate')[2]
    assert rule(fs['a'],'ensemble_majority_ungated')[:3]==('WARN',0.,True)
    cs['b']=[cluster('BLOCK')]
    assert all(not rule(r,'ensemble_majority_ungated')[2] for r in features(cs,SEVERITY))


def test_selection_preserves_primary_prediction_and_hybrid_catches_minority():
    cs={m:[cluster('BLOCK')] for m in ['a','b','c','d']}
    cs['a'][0]['canonical']={'action':'ALLOW','confidence':99,'parse_success':True,'tokens_used':10,'repeat_index':0}
    cs['a'][0]['probes'][0]=cs['a'][0]['canonical']
    r=features(cs,SEVERITY)[0]
    action,score,valid,cost=rule(r,'confidence_sdi')
    assert action=='ALLOW' and score==pytest.approx(5/6) and valid and cost=='probes'
    assert rule(r,'probe_plurality_ungated')[0]=='BLOCK'


def test_invalid_probes_and_repeat_flips_only_affect_the_relevant_rules():
    row=features({m:[cluster()] for m in ['a','b','c','d']},SEVERITY)[0]
    row['probes_valid']=False
    assert rule(row,'confidence')[2]
    assert not rule(row,'confidence_sdi')[2]
    row['probes_valid']=True;row['repeat_stable']=False
    assert rule(row,'confidence_sdi')[2]
    assert not rule(row,'confidence_sdi_repeat_gate')[2]
    row['canonical_action']='ESCALATE'
    assert not rule(row,'confidence')[2]


def test_calibration_has_positive_and_negative_paths_and_zero_risk_is_undefined():
    rows=[{'action':'ALLOW','gold':'ALLOW','eligible':True,'score':0.} for _ in range(80)]
    threshold,checks=select_threshold(rows,.05,.1,[i/10 for i in range(11)])
    assert threshold==1. and all(r['passes_numerical_bound'] for r in checks)
    for r in rows:r['gold']='BLOCK'
    assert select_threshold(rows,.05,.1,[0.,1.])[0] is None
    measured=[{'action':'ALLOW','gold':'BLOCK','calls':1,'tokens':10,'unknown_token_rows':0}]
    s=summarize(measured,[False],.05)
    assert s['coverage']==0 and s['accepted_error'] is None and s['test_upper_descriptive'] is None


def test_confidence_at_decimal_threshold_is_inclusive():
    row=features({m:[cluster()] for m in ['a','b','c','d']},SEVERITY)[0]
    row['canonical_uncertainty']=1-70/100
    assert rule(row,'confidence')[1]==.3
