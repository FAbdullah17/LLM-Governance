import os
import json
import time
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import yaml
import pytest
from src.readiness import freeze_experiment
from src.utils import ROOT, write_frame
from tests.test_readiness import approve_fixture


def run_supervisor_fixture(experiment, *, service_alias='gemma_4_31b', daily_alias='', prior_pause=None, four_only=False):
    bundle=experiment['root']/'bundle'
    bundle.mkdir()
    write_frame(experiment['frame'],bundle/'air_sdi_v1.parquet')
    shutil.copyfile(approve_fixture(experiment),bundle/'review.csv')
    shutil.copyfile(experiment['validation_log'],bundle/'validation_log.csv')
    aliases=['gpt_oss_120b','qwen_38_27b','llama_4_scout','gemma_4_31b','gemini_35_flash']
    if four_only:aliases.remove('gemma_4_31b')
    models={'api_judges':{a:{'provider':'groq','model_id':'fixture/'+a,'max_tokens':32} for a in aliases}}
    (bundle/'models.yaml').write_text(yaml.safe_dump(models))
    cfg=experiment['config'];cfg['variant_generation'].update(model=aliases[0],sensitivity_check_model=aliases[1])
    (bundle/'experiment.yaml').write_text(yaml.safe_dump(cfg))
    freeze_experiment(bundle/'air_sdi_v1.parquet',bundle/'experiment.yaml',bundle/'models.yaml',
        ROOT/'prompts/governance_prompt.txt',bundle/'review.csv',bundle/'validation_log.csv',bundle/'frozen_manifest.json')
    binary=experiment['root']/'bin';binary.mkdir()
    (binary/'sleep').write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$WORKER_TEST_SLEEP_TRACE"\n');(binary/'sleep').chmod(0o755)
    trace=experiment['root']/'trace.txt'
    sleep_trace=experiment['root']/'sleeps.txt'
    run=experiment['root']/'run'
    if prior_pause is not None:
        (run/'raw').mkdir(parents=True)
        (run/'raw'/f'{daily_alias}.status.json').write_text(json.dumps({
            'state':'paused','scope':'daily','reason':'fixture daily cap',
            'updated_epoch':time.time() if prior_pause=='future' else 1,
            'retry_after_seconds':61140,'model':daily_alias}))
    fake=experiment['root']/'fake_python'
    fake.write_text('#!'+sys.executable+'\n'+textwrap.dedent('''
        import hashlib,json,os,sys,time
        from pathlib import Path
        if sys.argv[1]=='-u':del sys.argv[1]
        script=sys.argv[1]
        if script=='-':os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
        def option(name):return sys.argv[sys.argv.index(name)+1]
        if script.endswith('preflight.py'):raise SystemExit(0)
        if script.endswith(('compute_metrics.py','run_routing.py','generate_tables.py')):raise SystemExit(0)
        alias=option('--model')
        if script.endswith('check_readiness_models.py'):
            output=Path(option('--output'))
            output.parent.mkdir(parents=True,exist_ok=True)
            failed=alias==os.environ['WORKER_TEST_SERVICE_ALIAS']
            output.write_text(json.dumps({'synthetic':False,
              'models_sha256':hashlib.sha256(Path(option('--models-config')).read_bytes()).hexdigest(),
              'results':[{'alias':alias,'case_id':'readiness_benign','error':'http_503' if failed else None,'parse_success':not failed}]}))
            raise SystemExit(2 if failed else 0)
        if script.endswith('run_judges.py'):
            with open(os.environ['WORKER_TEST_TRACE'],'a') as f:f.write(alias+'\\n')
            if alias==os.environ['WORKER_TEST_DAILY_ALIAS']:
                status=Path(option('--results-dir'))/(alias+'.status.json')
                status.write_text(json.dumps({'state':'paused','scope':'daily','reason':'fixture daily cap',
                    'updated_epoch':time.time(),'retry_after_seconds':61140,'model':alias}))
                raise SystemExit(75)
            raise SystemExit(0)
        raise SystemExit('Unexpected command in offline supervisor test: '+script)
    '''))
    fake.chmod(0o755)
    env={**os.environ,'AIR_SDI_PYTHON':str(fake),'AIR_SDI_BUNDLE':str(bundle),
         'AIR_SDI_RUN':str(run),'WORKER_TEST_TRACE':str(trace),
         'WORKER_TEST_SLEEP_TRACE':str(sleep_trace),'WORKER_TEST_SERVICE_ALIAS':service_alias,
         'WORKER_TEST_DAILY_ALIAS':daily_alias,'PATH':str(binary)+os.pathsep+os.environ['PATH']}
    result=subprocess.run(['bash',str(ROOT/'scripts/run_experiments.sh')],cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    return result,trace,sleep_trace,aliases,run


def test_unavailable_model_does_not_block_other_workers(experiment):
    result,trace,_,aliases,_=run_supervisor_fixture(experiment)
    assert result.returncode==1,result.stdout+result.stderr
    assert trace.exists(),result.stdout+result.stderr
    assert sorted(trace.read_text().splitlines())==sorted(a for a in aliases if a!='gemma_4_31b')
    assert 'three service interruptions' in result.stdout


def test_four_judge_manifest_runs_only_four_and_allows_final_analysis(experiment):
    result,trace,sleeps,aliases,_=run_supervisor_fixture(experiment,service_alias='',four_only=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert len(aliases)==4 and sorted(trace.read_text().splitlines())==sorted(aliases)
    assert not sleeps.exists() and 'COMPLETE:' in result.stdout
    assert 'gemma_4_31b' not in result.stdout and 'glm_47_flash' not in result.stdout


def test_daily_cap_defers_without_sleep_and_other_models_finish(experiment):
    result,trace,sleeps,aliases,run=run_supervisor_fixture(
        experiment,service_alias='',daily_alias='llama_4_scout')
    assert result.returncode==75,result.stdout+result.stderr
    assert sorted(trace.read_text().splitlines())==sorted(aliases)
    assert not sleeps.exists(),'A daily cap must not sleep inside the supervisor'
    assert 'DAILY CAPS: eligible workers finished' in result.stdout
    assert 'Other models continue.' in result.stdout
    status=json.loads((run/'raw/llama_4_scout.status.json').read_text())
    assert status['state']=='paused' and status['scope']=='daily'


@pytest.mark.parametrize('prior_pause',['future','expired'])
def test_only_unexpired_daily_pause_skips_diagnostics_and_inference(experiment,prior_pause):
    result,trace,sleeps,aliases,run=run_supervisor_fixture(
        experiment,service_alias='',daily_alias='llama_4_scout',prior_pause=prior_pause)
    assert result.returncode==75,result.stdout+result.stderr
    expected=aliases if prior_pause=='expired' else [a for a in aliases if a!='llama_4_scout']
    assert sorted(trace.read_text().splitlines())==sorted(expected)
    assert not sleeps.exists()
    reports=list((run/'logs').glob('llama_4_scout.*.readiness.json'))
    assert bool(reports)==(prior_pause=='expired')
