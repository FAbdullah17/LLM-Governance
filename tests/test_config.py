from copy import deepcopy
import pytest
import yaml
from src.utils import load_experiment_config, load_model_config, validate_experiment_config


@pytest.mark.parametrize('mutation', ['bad_sizes','bad_splits','missing_weight','bad_fusion','unknown_mode','bad_grid'])
def test_invalid_experiment_settings_fail_before_inference(experiment, mutation):
    config = deepcopy(experiment['config'])
    if mutation == 'bad_sizes': config['benchmark']['total_cases'] = 1
    elif mutation == 'bad_splits': config['benchmark']['test_clusters'] = 1
    elif mutation == 'missing_weight': config['severity_weights'].pop('WARN_BLOCK')
    elif mutation == 'bad_fusion': config['ablations']['fusion_weight_candidates'] = [[0,0,0]]
    elif mutation == 'unknown_mode': config['ablations']['signal_modes'] = ['unknown']
    elif mutation == 'bad_grid': config['router']['threshold_grid_step'] = 0
    with pytest.raises(ValueError): validate_experiment_config(config)


def test_model_limits_and_aliases_are_validated(tmp_path):
    path = tmp_path/'models.yaml'
    for model in ({'provider':'groq','model_id':'fake','rate_limit':{'rpm':0}},
                  {'provider':'unknown','model_id':'fake'}, {'provider':'groq','model_id':'fake','max_tokens':-1}):
        path.write_text(yaml.safe_dump({'api_judges':{'fake':model}}))
        with pytest.raises(ValueError): load_model_config(path)
    path.write_text(yaml.safe_dump({'api_judges':{'../escape':{'provider':'groq','model_id':'fake'}}}))
    with pytest.raises(ValueError): load_model_config(path)


def test_active_manifest_and_experiment_generator_aliases_agree():
    from src.utils import ROOT
    config=load_experiment_config(ROOT/'configs/experiment.yaml')
    models=load_model_config(ROOT/'configs/models.yaml')['api_judges']
    assert set(models)=={'gpt_oss_120b','qwen_38_27b','llama_4_scout','gemini_35_flash'}
    assert models['gemini_35_flash']['model_id']=='gemini-3.5-flash-lite'
    assert 'gemini_38_flash' not in models
    assert 'thinking_level' not in models['gemini_35_flash'].get('request_options',{})
    assert config['variant_generation']['model'] in models
    assert config['variant_generation']['sensitivity_check_model'] in models
