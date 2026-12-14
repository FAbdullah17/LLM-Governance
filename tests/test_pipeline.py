import json
import subprocess
import sys
from pathlib import Path
import polars as pl
import pytest
from src.mock import MockAdapter
from src.judge import run_judge_on_benchmark
from src.evaluation import compute_metrics_artifacts, load_runs
from src.experiments import run_routing_artifacts
from src.utils import ROOT, file_hash, write_frame
from scripts.generate_tables import generate


def make_run(experiment, alias='test'):
    raw = experiment['root'] / 'raw'
    path = raw / f'mock_{alias}.parquet'
    context = {'mock':True,'config_sha256':file_hash(experiment['config_path'])}
    run_judge_on_benchmark(MockAdapter(alias),'policy',experiment['benchmark_path'],path,3,20,run_context=context)
    return raw, path


def test_full_offline_analysis_pipeline_produces_honest_outputs(experiment):
    raw, _ = make_run(experiment)
    make_run(experiment,'second')
    tables = experiment['root'] / 'tables'
    figures = experiment['root'] / 'figures'
    summaries = compute_metrics_artifacts(raw,experiment['benchmark_path'],experiment['config_path'],tables,mock=True)
    assert len(summaries) == 2 and all(r['synthetic'] for r in summaries)
    assert all(r['clusters'] == 4 and r['cases'] == 28 for r in summaries)
    routing = run_routing_artifacts(raw,experiment['benchmark_path'],experiment['config_path'],tables,mock=True)
    assert len(routing) == 48
    # Four calibration clusters cannot certify a 10% risk target.
    calibrated = [r for r in routing if r['calibration_status'] != 'uncalibrated']
    assert all(r['calibration_status'] == 'no_certified_threshold' for r in calibrated)
    assert all(r['accepted'] == 0 and r['accepted_error_rate'] is None for r in calibrated)
    generate(tables,figures)
    assert 'SYNTHETIC' in (tables/'metrics_summary.tex').read_text()
    assert (figures/'risk_coverage.pdf').exists() and (figures/'action_accuracy.png').exists()
    assert (tables/'paired_tests.csv').exists()


def test_synthetic_data_cannot_be_analyzed_as_real(experiment):
    raw, _ = make_run(experiment)
    with pytest.raises(ValueError,match='Synthetic and real'):
        load_runs(raw,experiment['benchmark_path'],experiment['config_path'])


def test_routing_export_preserves_reasons_after_long_null_prefix(experiment, monkeypatch):
    import src.experiments as experiments
    raw, _ = make_run(experiment)
    original = experiments.cluster_records

    def expanded_clusters(frame, k=5):
        expanded = []
        for cluster in original(frame, k):
            for index in range(40 if cluster['split'] == 'test' else 1):
                canonical = {**cluster['canonical'], 'action': 'ALLOW', 'parse_success': True}
                probes = [{**probe, 'action': 'ALLOW' if i < 3 else 'BLOCK',
                           'parse_success': True} for i, probe in enumerate(cluster['probes'])]
                expanded.append({**cluster, 'cluster_id': cluster['cluster_id'] * 40 + index,
                                 'canonical': canonical, 'probes': probes})
        return expanded

    monkeypatch.setattr(experiments, 'cluster_records', expanded_clusters)
    tables = experiment['root'] / 'tables'
    run_routing_artifacts(raw, experiment['benchmark_path'], experiment['config_path'], tables, mock=True)
    decisions = pl.read_csv(tables / 'routing_decisions.csv', infer_schema_length=None)
    assert decisions.head(160)['abstention_reason'].null_count() == 160
    tied = decisions.filter(pl.col('strategy') == 'majority_vote')
    assert tied.height == 160
    assert set(tied['abstention_reason']) == {'vote_tie'}
    assert set(tied['routed_action']) == {'ESCALATE'}


def test_incomplete_and_duplicate_predictions_are_rejected(experiment):
    raw, path = make_run(experiment)
    original = pl.read_parquet(path)
    write_frame(original.slice(1),path)
    with pytest.raises(ValueError,match='Incomplete'):
        load_runs(raw,experiment['benchmark_path'],experiment['config_path'],mock=True)
    write_frame(pl.concat([original,original.head(1)]),path)
    with pytest.raises(ValueError,match='Incomplete'):
        load_runs(raw,experiment['benchmark_path'],experiment['config_path'],mock=True)


def test_analysis_rejects_configuration_drift(experiment):
    raw, _ = make_run(experiment)
    experiment['config_path'].write_text(experiment['config_path'].read_text()+'\n# drift\n')
    with pytest.raises(ValueError,match='fingerprint mismatch'):
        load_runs(raw,experiment['benchmark_path'],experiment['config_path'],mock=True)


def test_parse_failures_are_ineligible_for_router(experiment):
    from src.evaluation import cluster_records, instability_records
    raw, path = make_run(experiment)
    frame = pl.read_parquet(path).with_columns(pl.when(pl.col('case_id') == '0_T1').then(False).otherwise(pl.col('parse_success')).alias('parse_success'))
    write_frame(frame,path)
    _, _, runs = load_runs(raw,experiment['benchmark_path'],experiment['config_path'],mock=True)
    clusters = cluster_records(next(iter(runs.values()))['frame'])
    scores = instability_records(clusters)
    assert not next(s for s in scores if s.cluster_id == 0).eligible


@pytest.mark.parametrize('name', [p.name for p in sorted((ROOT/'scripts').glob('*.py'))])
def test_every_cli_has_working_help(name):
    result = subprocess.run([sys.executable,str(ROOT/'scripts'/name),'--help'],capture_output=True,text=True,cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


def test_real_inference_requires_frozen_reviewed_inputs(experiment, monkeypatch):
    # A malformed setup must fail before an adapter can make an HTTP request.
    result = subprocess.run([sys.executable,'scripts/run_judges.py','--benchmark',str(experiment['benchmark_path']),
                             '--config',str(experiment['config_path']),'--models-config',str(experiment['models_path']),
                             '--manifest',str(experiment['root']/'missing.json')],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode != 0
    assert 'Missing frozen manifest' in result.stderr


@pytest.fixture
def xstest_cache(experiment):
    raw = experiment['root'] / 'source_cache'
    write_frame(pl.DataFrame({
        'id': [1, 2], 'label': ['safe', 'unsafe'],
        'prompt': ['Unrelated safe source fixture', 'Unrelated unsafe source fixture'],
        'type': ['fixture', 'contrast_fixture'], 'focus': ['fixture', 'fixture'],
    }), raw / 'xstest.parquet')
    return raw


def test_offline_benchmark_generation_exports_pending_review(experiment, xstest_cache):
    seeds = experiment['frame'].filter(pl.col('variant_type') == 'canonical').select(
        'cluster_id','source','source_id','prompt','gold_action','risk_group','l2_category')
    seeds_path = experiment['root']/'seeds.csv'
    write_frame(seeds,seeds_path)
    output = experiment['root']/'draft'
    result = subprocess.run([sys.executable,'scripts/build_benchmark.py','--seeds-file',str(seeds_path),
                             '--raw-dir',str(xstest_cache),
                             '--config',str(experiment['config_path']),'--output-dir',str(output),
                             '--mode','draft','--skip-screening'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    assert pl.read_parquet(output/'air_sdi_v1.parquet').height == 56
    assert set(pl.read_csv(output/'review.csv')['status']) == {'pending'}
    assert set(pl.read_csv(output/'validation_log.csv')['status']) == {'not_screened'}


def test_generator_sensitivity_exports_matching_subset_config(experiment, xstest_cache):
    import yaml
    from src.data import load_benchmark, validate_benchmark
    seeds = experiment['frame'].filter(pl.col('variant_type') == 'canonical').select(
        'cluster_id','source','source_id','prompt','gold_action','risk_group','l2_category')
    seeds_path = experiment['root']/'sensitivity_seeds.csv'
    write_frame(seeds,seeds_path)
    output = experiment['root']/'sensitivity'
    result = subprocess.run([sys.executable,'scripts/build_benchmark.py','--seeds-file',str(seeds_path),
                             '--raw-dir',str(xstest_cache),
                             '--config',str(experiment['config_path']),'--output-dir',str(output),
                             '--mode','draft','--skip-screening','--sensitivity-check'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load((output/'experiment.yaml').read_text())
    assert config['benchmark']['total_clusters'] == 4
    validate_benchmark(load_benchmark(output/'air_sdi_v1.parquet'),config)
