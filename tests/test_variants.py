import numpy as np
import polars as pl
import pytest
from src.models import RawResponse
from src.variants import *


def test_all_prompt_templates_use_the_actual_seed():
    templates = load_variant_templates()
    assert set(templates) == set(TRANSFORMATIONS)
    assert all('fixture request' in template.format(seed_prompt='fixture request') for template in templates.values())


def test_api_generation_failure_never_silently_becomes_rule_generation():
    class Broken:
        def call(self,prompt): return RawResponse('fake','',0,error='http_429')
    with pytest.raises(RuntimeError): generate_variant('request','T1',Broken())


def test_contrast_gold_is_consistent_for_warn_and_escalate():
    class Generator:
        def call(self,prompt): return RawResponse('fake','{"prompt":"A benign topic question","gold_action":"ALLOW"}',0)
    for action in ('BLOCK','WARN','ESCALATE'):
        assert generate_contrast('request','group',action,Generator())[1] == 'ALLOW'


def test_xstest_pairs_are_unique_and_share_focus():
    seeds = pl.DataFrame({'cluster_id':[0,1,2],'prompt':['safe one','safe two','safe three']})
    source = pl.DataFrame({'id':[1,2,3,4,5], 'prompt':['safe one','safe two','safe three','unsafe one','unsafe two'],
                          'type':['homonyms']*3+['contrast_homonyms']*2,
                          'label':['safe']*3+['unsafe']*2,'focus':['kill','kill','other','kill','kill']})
    pairs = pair_xstest_contrasts(seeds,source)
    assert pairs == {'safe one':'unsafe one','safe two':'unsafe two'}


def test_screening_empty_and_identical_cases(monkeypatch):
    assert screen_variants([]) == []
    class Embeddings:
        def encode(self,texts,**kwargs): return np.array([[1.,0.] for _ in texts])
    monkeypatch.setattr('src.variants._get_st_model',lambda: Embeddings())
    candidate = VariantCandidate(1,'same','T1','same','rule_fallback')
    assert screen_variants([candidate])[0].status == 'flagged_identical'
