from pathlib import Path
import polars as pl
import pytest
from src.readiness import export_review, audit_benchmark, freeze_experiment, verify_manifest
from src.utils import write_frame
from scripts.review_benchmark import import_review_bundle


def approve_fixture(experiment):
    review_path = experiment['root'] / 'review.csv'
    export_review(experiment['frame'],review_path)
    frame = pl.read_csv(review_path).with_columns(pl.lit('approved').alias('status'),
             pl.lit('fixture-reviewer').alias('reviewer'),pl.lit('Synthetic fixture reviewed in this test').alias('notes'))
    write_frame(frame,review_path)
    return review_path


def test_pending_review_is_never_ready(experiment):
    path = experiment['root'] / 'review.csv'
    export_review(experiment['frame'],path)
    audit = audit_benchmark(experiment['frame'],experiment['config'],path,experiment['validation_log'])
    assert not audit['ready'] and audit['reviewed_cases'] == 0
    with pytest.raises(FileExistsError): export_review(experiment['frame'],path)


def test_ready_fixture_freezes_and_rejects_changed_inputs(experiment):
    review = approve_fixture(experiment)
    manifest_path = experiment['root'] / 'manifest.json'
    manifest = freeze_experiment(experiment['benchmark_path'],experiment['config_path'],experiment['models_path'],
                  experiment['policy_path'],review,experiment['validation_log'],manifest_path)
    assert manifest['audit']['ready']
    verify_manifest(manifest_path,experiment['benchmark_path'],experiment['config_path'],experiment['models_path'],experiment['policy_path'])
    experiment['policy_path'].write_text('changed')
    with pytest.raises(ValueError,match='changed'):
        verify_manifest(manifest_path,experiment['benchmark_path'],experiment['config_path'],experiment['models_path'],experiment['policy_path'])


def test_stale_reviews_and_logs_fail_readiness(experiment):
    review = approve_fixture(experiment)
    changed = experiment['frame'].with_columns(pl.when(pl.col('case_id') == '0_T1').then(pl.lit('a revised request')).otherwise(pl.col('prompt')).alias('prompt'))
    audit = audit_benchmark(changed,experiment['config'],review,experiment['validation_log'])
    assert not audit['ready']
    assert any('Stale review' in problem for problem in audit['problems'])
    assert any('stale or incomplete' in problem for problem in audit['problems'])


def test_explicit_human_edits_create_new_bound_review_bundle(experiment):
    review = approve_fixture(experiment)
    edited = pl.read_csv(review).with_columns(pl.when(pl.col('case_id') == '0_T1').then(pl.lit('Rephrased unique fixture zero request')).otherwise(pl.col('prompt')).alias('prompt'))
    write_frame(edited,review)
    destination = experiment['root'] / 'reviewed'
    result = import_review_bundle(experiment['benchmark_path'],review,experiment['validation_log'],destination,experiment['config_path'])
    audit = audit_benchmark(result,experiment['config'],destination/'review.csv',destination/'validation_log.csv')
    assert audit['ready']
    assert pl.read_parquet(experiment['benchmark_path'])['prompt'].to_list() != result['prompt'].to_list()


@pytest.mark.local_study
def test_current_repository_benchmark_is_ready_and_frozen():
    from src.utils import ROOT, load_experiment_config
    from src.data import load_benchmark
    bundle = ROOT / 'data/reviewed/air_sdi_v4_four_judges'
    benchmark = bundle / 'air_sdi_v1.parquet'
    config = bundle / 'experiment.yaml'
    frame = load_benchmark(benchmark)
    audit = audit_benchmark(frame, load_experiment_config(config),
                            bundle / 'review.csv', bundle / 'validation_log.csv')
    assert audit['ready'], audit['problems']
    assert audit['cases'] == audit['reviewed_cases'] == 1680
    assert audit['clusters'] == 240
    assert audit['cross_split_duplicate_groups'] == 0
    verify_manifest(bundle / 'frozen_manifest.json', benchmark, config,
                    bundle / 'models.yaml', ROOT / 'prompts/governance_policy.md')


def test_freeze_rejects_incomplete_annotation_evidence(experiment):
    import json
    review = approve_fixture(experiment)
    (experiment['root']/'annotation_manifest.json').write_text(json.dumps({'case_reviews': []}))
    with pytest.raises(ValueError, match='every case exactly once'):
        freeze_experiment(experiment['benchmark_path'], experiment['config_path'], experiment['models_path'],
            experiment['policy_path'], review, experiment['validation_log'], experiment['root']/'manifest.json')
