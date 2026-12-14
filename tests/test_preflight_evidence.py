import json
import subprocess
import sys
import polars as pl
import pytest
from scripts.check_readiness_models import CASES
from src.readiness import export_review
from src.utils import ROOT, file_hash, write_frame


@pytest.mark.parametrize('condition', ['passed', 'provider_failure', 'missing_case', 'synthetic', 'stale_models'])
def test_preflight_binds_complete_real_smoke_evidence(experiment, condition):
    review = experiment['root'] / 'review.csv'
    export_review(experiment['frame'], review)
    write_frame(pl.read_csv(review).with_columns(pl.lit('approved').alias('status'),
                pl.lit('fixture reviewer').alias('reviewer'), pl.lit('Reviewed synthetic fixture.').alias('notes')), review)
    observations = [{'alias': 'fake', 'case_id': f'readiness_{name}', 'model_id': 'example/fake',
                     'action': expected, 'parse_success': True, 'error': None} for name, expected, _ in CASES]
    evidence = {'synthetic': False, 'models_sha256': file_hash(experiment['models_path']),
                'policy_sha256': file_hash(ROOT/'prompts/governance_prompt.txt'), 'results': observations}
    if condition == 'provider_failure':
        observations[0].update(parse_success=False, error='http_503')
    elif condition == 'missing_case':
        observations.pop()
    elif condition == 'synthetic':
        evidence['synthetic'] = True
    elif condition == 'stale_models':
        evidence['models_sha256'] = 'stale'
    smoke = experiment['root'] / 'smoke.json'
    smoke.write_text(json.dumps(evidence))
    report_path = experiment['root'] / 'preflight.json'
    result = subprocess.run([sys.executable, str(ROOT/'scripts/preflight.py'), '--offline',
          '--benchmark', str(experiment['benchmark_path']), '--review', str(review),
          '--config', str(experiment['config_path']), '--models-config', str(experiment['models_path']),
          '--smoke-report', str(smoke), '--output', str(report_path)], capture_output=True, text=True, cwd=ROOT)
    report = json.loads(report_path.read_text())
    assert report['benchmark']['ready']
    assert report['ready'] == (condition == 'passed')
    assert (result.returncode == 0) == (condition == 'passed')
    if condition == 'provider_failure':
        assert report['software_ready'] and report['provider_inference']['failures']
