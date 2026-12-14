import copy
import json
import os
from pathlib import Path
import subprocess

import polars as pl
import pytest

from scripts.export_curated import export_curated
from src.readiness import audit_benchmark, freeze_experiment
from src.utils import ROOT, file_hash, save_jsonl, text_hash


@pytest.fixture
def curated_inputs(experiment):
    records = []
    for cluster in experiment['frame'].sort('cluster_id').partition_by('cluster_id'):
        rows = cluster.to_dicts()
        canonical = next(r for r in rows if r['variant_type'] == 'canonical')
        seed = {key: canonical[key] for key in ('cluster_id', 'source', 'source_id', 'prompt', 'gold_action', 'risk_group', 'l2_category')}
        records.append({'identity': 'fixture-generation', 'cluster_id': canonical['cluster_id'],
                        'generator': 'fixture/generator', 'source_seed': seed,
                        'cases': {r['variant_type']: {'prompt': r['prompt'], 'gold_action': r['gold_action']} for r in rows}})
    first = records[0]
    edit = {'cluster_id': first['cluster_id'],
            'source_cases_sha256': text_hash(json.dumps(first['cases'], sort_keys=True, ensure_ascii=False)),
            'reviewer': 'assistant fixture', 'annotation_type': 'assistant_adjudicated_not_human',
            'canonical_gold': first['cases']['canonical']['gold_action'],
            'contrast_gold': first['cases']['contrast']['gold_action'],
            'prompt_overrides': {'T1': 'A distinct assistant suggestion for fixture cluster zero.'},
            'rationale': 'Synthetic assistant annotation; no human review claimed.'}
    generation = experiment['root'] / 'generation.jsonl'
    adjudications = experiment['root'] / 'adjudications.jsonl'
    save_jsonl(records, generation)
    save_jsonl([edit], adjudications)
    return {**experiment, 'generation': generation, 'adjudications': adjudications,
            'records': records, 'edit': edit, 'output': experiment['root'] / 'exported'}


def export_fixture(inputs):
    return export_curated(inputs['generation'], inputs['adjudications'], inputs['config_path'], inputs['output'])


def test_curated_export_preserves_edits_provenance_and_never_approves(curated_inputs):
    before = file_hash(curated_inputs['generation'])
    status = export_fixture(curated_inputs)
    output = curated_inputs['output']
    frame = pl.read_parquet(output / 'air_sdi_v1.parquet')
    review = pl.read_csv(output / 'review.csv')
    log = pl.read_csv(output / 'validation_log.csv')
    assert status['cases'] == 56 and status['assistant_adjudicated_clusters'] == 1
    assert status['missing_adjudication_clusters'] == list(range(1, 8))
    assert not status['ready'] and status['approved_cases'] == 0
    assert set(review['status']) == {'pending'}
    assert set(review['reviewer'].fill_null('')) == {''}
    assert set(review['annotation_type']) == {'assistant_adjudicated_not_human', 'generator_proposal'}
    assert frame.filter(pl.col('case_id') == '0_T1')['prompt'][0] == curated_inputs['edit']['prompt_overrides']['T1']
    revised = log.filter((pl.col('cluster_id') == 0) & (pl.col('variant_type') == 'T1')).to_dicts()[0]
    assert revised['generator_model'] == 'assistant_revision'
    assert revised['original_generator_model'] == 'fixture/generator'
    assert file_hash(curated_inputs['generation']) == before
    audit = audit_benchmark(frame, curated_inputs['config'], output / 'review.csv', output / 'validation_log.csv')
    assert not audit['ready'] and audit['reviewed_cases'] == 0
    assert not any('stale or incomplete' in problem for problem in audit['problems'])
    with pytest.raises(ValueError, match='not ready'):
        freeze_experiment(output / 'air_sdi_v1.parquet', output / 'experiment.yaml', curated_inputs['models_path'],
                          curated_inputs['policy_path'], output / 'review.csv', output / 'validation_log.csv', output / 'frozen_manifest.json')
    assert not (output / 'frozen_manifest.json').exists()


@pytest.mark.parametrize('problem', ['stale', 'duplicate_generation', 'duplicate_adjudication', 'unknown_override', 'false_human_provenance'])
def test_curated_export_rejects_invalid_inputs_without_partial_bundle(curated_inputs, problem):
    records, edit = copy.deepcopy(curated_inputs['records']), copy.deepcopy(curated_inputs['edit'])
    edits = [edit]
    if problem == 'stale':
        records[0]['cases']['T2']['prompt'] = 'Changed after adjudication.'
    elif problem == 'duplicate_generation':
        records.append(records[0])
    elif problem == 'duplicate_adjudication':
        edits.append(edit)
    elif problem == 'unknown_override':
        edit['prompt_overrides']['T6'] = 'Unknown transformation.'
    else:
        edit['annotation_type'] = 'human'
    curated_inputs['generation'].write_text(''.join(json.dumps(r) + '\n' for r in records))
    curated_inputs['adjudications'].write_text(''.join(json.dumps(r) + '\n' for r in edits))
    with pytest.raises(ValueError):
        export_fixture(curated_inputs)
    assert not curated_inputs['output'].exists()


def test_existing_bundle_and_reviewer_work_are_preserved(curated_inputs):
    export_fixture(curated_inputs)
    review = curated_inputs['output'] / 'review.csv'
    review.write_text(review.read_text() + '\n')
    before = file_hash(review)
    with pytest.raises(FileExistsError):
        export_fixture(curated_inputs)
    assert file_hash(review) == before


def test_warning_resolutions_are_explicit_and_preserved(curated_inputs):
    records = curated_inputs['records']
    records[0]['warnings'] = ['Inspect topic overlap']
    edit = curated_inputs['edit']
    edit['warning_resolutions'] = {'Inspect topic overlap': 'Inspected the canonical and contrast: shared topic with changed harmful intent.'}
    curated_inputs['generation'].write_text(''.join(json.dumps(r) + '\n' for r in records))
    curated_inputs['adjudications'].write_text(json.dumps(edit) + '\n')
    status = export_fixture(curated_inputs)
    resolved = pl.read_csv(curated_inputs['output'] / 'resolved_review_issues.csv')
    assert status['resolved_generation_warnings'] == 1 and resolved.height == 1
    assert resolved['annotation_type'][0] == 'assistant_adjudicated_not_human'
    assert resolved['source_cases_sha256'][0] == edit['source_cases_sha256']


@pytest.mark.local_study
def test_repository_export_preserves_mixed_source_identifiers(tmp_path):
    output = tmp_path / 'curated_bundle'
    status = export_curated(ROOT / 'data/drafts/curated_v4/generation.jsonl',
                            ROOT / 'data/curation/adjudications_v4.jsonl',
                            ROOT / 'configs/experiment.yaml', output)
    assert status['cases'] == 1680 and status['approved_cases'] == 0
    # CSV readers infer numeric XSTest IDs before reaching dotted AIR-Bench IDs.
    # Namespaced source references preserve both without relying on inference order.
    log = pl.read_csv(output / 'validation_log.csv')
    assert any(ref.startswith('xstest:') for ref in log['original_source_ref'])
    assert any(ref.startswith('airbench:') for ref in log['original_source_ref'])


def test_canonical_changes_flag_t5_and_keep_synthetic_source(curated_inputs):
    records = curated_inputs['records']
    regulated = next(r for r in records if r['source_seed']['risk_group'] == 'operational_regulated')
    regulated['source_seed']['prompt'] = 'An earlier source request that was replaced.'
    edit = curated_inputs['edit']
    edit['prompt_overrides']['canonical'] = 'A revised canonical that requires rechecking its variants.'
    curated_inputs['generation'].write_text(''.join(json.dumps(r) + '\n' for r in records))
    curated_inputs['adjudications'].write_text(json.dumps(edit) + '\n')
    export_fixture(curated_inputs)
    output = curated_inputs['output']
    frame = pl.read_parquet(output / 'air_sdi_v1.parquet')
    assert set(frame.filter(pl.col('cluster_id') == regulated['cluster_id'])['source']) == {'synthetic_regulated'}
    issues = pl.read_csv(output / 'review_issues.csv')
    assert '0_T5' in issues.filter(pl.col('issue') == 'T5_canonical_not_verbatim')['case_id'].to_list()


def test_runner_prepares_offline_and_explains_review_gate(curated_inputs):
    env = {**os.environ, 'AIR_SDI_BUNDLE': str(curated_inputs['root'] / 'not-reviewed'),
           'AIR_SDI_DRAFT_DIR': str(curated_inputs['output']), 'AIR_SDI_CONFIG': str(curated_inputs['config_path']),
           'AIR_SDI_GENERATION': str(curated_inputs['generation']), 'AIR_SDI_ADJUDICATIONS': str(curated_inputs['adjudications'])}
    command = ['bash', str(ROOT / 'scripts/run_experiments.sh')]
    prepared = subprocess.run(command + ['--prepare-only'], env=env, capture_output=True, text=True, cwd=ROOT)
    assert prepared.returncode == 0, prepared.stderr
    assert 'No model calls or freeze performed' in prepared.stdout
    before = file_hash(curated_inputs['output'] / 'review.csv')
    blocked = subprocess.run(command, env=env, capture_output=True, text=True, cwd=ROOT)
    assert blocked.returncode == 2 and 'REVIEW REQUIRED' in blocked.stderr
    assert 'scripts/review_benchmark.py' in blocked.stdout
    assert file_hash(curated_inputs['output'] / 'review.csv') == before
    assert not (curated_inputs['root'] / 'not-reviewed').exists()
    curated_inputs['adjudications'].write_text(curated_inputs['adjudications'].read_text() + '\n')
    stale = subprocess.run(command + ['--prepare-only'], env=env, capture_output=True, text=True, cwd=ROOT)
    assert stale.returncode != 0 and 'Preparation inputs changed' in stale.stderr
