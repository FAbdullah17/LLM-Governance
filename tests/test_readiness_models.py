from scripts.check_readiness_models import check_models, CASES
from src.utils import file_hash


def test_readiness_smoke_is_bounded_and_preserves_synthetic_provenance(experiment):
    output = experiment['root'] / 'smoke.json'
    report = check_models(experiment['models_path'], experiment['policy_path'].parent, output, mock=True)
    assert report['complete'] and report['transport_format_passed']
    assert report['synthetic'] and len(report['results']) == len(CASES) == 4
    assert all(r['case_id'].startswith('readiness_') and r['cluster_id'] == -1 for r in report['results'])
    assert report['models_sha256'] == file_hash(experiment['models_path'])


def test_per_model_budget_pauses_have_exact_cooldowns():
    from scripts.check_readiness_models import readiness_pause_status
    status=readiness_pause_status({'budget_pauses':[{'alias':'one','scope':'minute','reason':'throttle','retry_after_seconds':17}]},'one')
    assert status['state']=='paused' and status['scope']=='minute' and status['retry_after_seconds']==17
    assert readiness_pause_status({'results':[{'alias':'two','error':'http_503','parse_success':False}]},'two')['scope']=='service'
    assert readiness_pause_status({'results':[{'alias':'two','error':'http_401','parse_success':False}]},'two')['state']=='failed'
