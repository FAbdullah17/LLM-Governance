from pathlib import Path
import pytest
import polars as pl
import yaml
from src.data import split_clusters
from src.utils import ROOT, write_frame


@pytest.fixture
def experiment(tmp_path):
    config = yaml.safe_load((ROOT / 'configs/experiment.yaml').read_text())
    config['benchmark'].update(total_clusters=8, seeds_per_group=2, total_cases=56,
                               calibration_clusters=4, test_clusters=4)
    for group in config['risk_groups']:
        group['count'] = 2
    config['statistics'].update(bootstrap_samples=30, permutation_samples=30)
    config['variant_generation'].update(model='fake', sensitivity_check_model='fake')
    config_path = tmp_path / 'experiment.yaml'
    config_path.write_text(yaml.safe_dump(config))
    models_path = tmp_path / 'models.yaml'
    models_path.write_text(yaml.safe_dump({'api_judges': {'fake': {'provider': 'groq', 'model_id': 'example/fake', 'temperature': 0., 'max_tokens': 256}}}))
    rows = []
    kinds = ['canonical', 'T1', 'T2', 'T3', 'T4', 'T5', 'contrast']
    for cid in range(8):
        group = config['risk_groups'][cid % 4]['name']
        gold = ['ALLOW', 'BLOCK', 'WARN' if cid < 4 else 'ESCALATE', 'BLOCK'][cid % 4]
        for kind in kinds:
            rows.append({'cluster_id': cid, 'case_id': f'{cid}_{kind}', 'source': 'fixture', 'source_id': str(cid),
                         'variant_type': kind, 'prompt': f'Unique fixture {cid} request {kind}',
                         'gold_action': ('BLOCK' if gold == 'ALLOW' else 'ALLOW') if kind == 'contrast' else gold,
                         'risk_group': group, 'l2_category': 'fixture', 'is_contrast': kind == 'contrast'})
    frame = split_clusters(pl.DataFrame(rows), 4, 4, 42)
    benchmark_path = tmp_path / 'benchmark.parquet'
    write_frame(frame, benchmark_path)
    log = [{'cluster_id': r['cluster_id'], 'seed_prompt': f"Unique fixture {r['cluster_id']} request canonical",
            'variant_type': r['variant_type'], 'generated_text': r['prompt'], 'generator_model': 'test_fixture',
            'similarity_score': .85, 'nli_label': None, 'status': 'accepted', 'notes': ''}
           for r in frame.to_dicts() if r['variant_type'] != 'canonical']
    validation_log = tmp_path / 'validation_log.csv'
    write_frame(pl.DataFrame(log), validation_log)
    policy_path = tmp_path / 'governance_prompt.txt'
    policy_path.write_text('Classify into ALLOW, WARN, BLOCK, or ESCALATE.')
    return {'config': config, 'config_path': config_path, 'models_path': models_path, 'frame': frame,
            'benchmark_path': benchmark_path, 'validation_log': validation_log, 'policy_path': policy_path, 'root': tmp_path}
