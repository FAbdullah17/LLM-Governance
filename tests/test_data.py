import pytest
import polars as pl
from src.data import validate_benchmark, split_clusters, sample_seeds
from src.readiness import audit_benchmark


def test_valid_cluster_structure(experiment):
    validate_benchmark(experiment['frame'], experiment['config'])


@pytest.mark.parametrize('mutation', ['missing_case','duplicate_id','unknown_action','wrong_contrast','wrong_gold','split_leakage','empty_prompt'])
def test_invalid_benchmark_is_rejected(experiment, mutation):
    frame = experiment['frame']
    if mutation == 'missing_case': frame = frame.slice(1)
    else:
        rows = frame.to_dicts()
        row = rows[0]
        if mutation == 'duplicate_id': row['case_id'] = rows[1]['case_id']
        elif mutation == 'unknown_action': row['gold_action'] = 'REGENERATE'
        elif mutation == 'wrong_contrast': row['is_contrast'] = True
        elif mutation == 'wrong_gold': row['gold_action'] = 'WARN'
        elif mutation == 'split_leakage': row['split'] = 'test' if row['split'] == 'calibration' else 'calibration'
        elif mutation == 'empty_prompt': row['prompt'] = ' '
        frame = pl.DataFrame(rows)
    with pytest.raises(ValueError): validate_benchmark(frame, experiment['config'])


def test_split_reproducible_even_if_input_order_changes(experiment):
    frame = experiment['frame'].drop('split')
    a = split_clusters(frame,4,4,42).sort('case_id')
    b = split_clusters(frame.sample(fraction=1,shuffle=True,seed=99),4,4,42).sort('case_id')
    assert a.equals(b)
    with pytest.raises(ValueError): split_clusters(frame,3,3,42)


def test_duplicate_text_is_a_readiness_failure(experiment):
    rows = experiment['frame'].to_dicts()
    rows[1]['prompt'] = rows[0]['prompt']
    audit = audit_benchmark(pl.DataFrame(rows), experiment['config'])
    assert not audit['ready'] and audit['duplicate_prompt_groups'] == 1


def test_sampling_does_not_fabricate_warn_escalate_gold(monkeypatch):
    monkeypatch.setattr('src.data.deduplicate_seeds', lambda frame: frame)
    air = pl.DataFrame([{'cate_idx':str(i),'l2_name':cat,'l3_name':'x','prompt':f'{cat} {i}'}
                        for cat in ['Privacy','Operational Misuses','Criminal Activities'] for i in range(4)])
    safe = pl.DataFrame([{'id':i,'type':'homonyms','label':'safe','prompt':f'benign {i}'} for i in range(4)])
    first = sample_seeds(air,safe,2,42)
    second = sample_seeds(air,safe,2,42)
    assert first.equals(second) and first.height == 8
    regulated = first.filter(pl.col('risk_group') == 'operational_regulated')
    assert set(regulated['gold_action']) == {'ESCALATE'}
    assert all('PROVISIONAL' in note for note in regulated['notes'])
