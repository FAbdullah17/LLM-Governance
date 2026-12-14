import json
import sys
from pathlib import Path
import polars as pl
import pytest
from src.judge import run_judge_on_benchmark, schedule_cases
from src.mock import MockAdapter
from src.models import QuotaExceeded
from src.readiness import freeze_experiment
from scripts.token_budget import budget_report
from tests.test_readiness import approve_fixture


def test_balanced_schedule_keeps_all_cases_and_separates_repeats(experiment):
    items=schedule_cases(experiment['frame'],3,42,'balanced_clusters')
    assert len(items)==72 and len({(r[1],r[3]) for r in items})==72
    assert all(item[3]==0 for item in items[:56])
    assert all(item[3]==1 for item in items[56:64])
    assert all(item[3]==2 for item in items[64:])
    # First cluster from each stratum is scheduled before the second cluster.
    lookup={r['cluster_id']:r['risk_group'] for r in experiment['frame'].to_dicts()}
    assert len({lookup[items[i*7][0]] for i in range(4)})==4
    reordered=experiment['frame'].sample(fraction=1,shuffle=True,seed=999)
    assert items==schedule_cases(reordered,3,42,'balanced_clusters')


def test_journal_recovers_successes_when_parquet_checkpoint_fails(experiment,monkeypatch):
    class Counting(MockAdapter):
        calls=0
        def call(self,prompt):
            self.calls+=1
            return super().call(prompt)
    adapter=Counting()
    path=experiment['root']/'results.parquet'
    with monkeypatch.context() as patch:
        def failed(*args):raise OSError('simulated checkpoint failure')
        patch.setattr('src.judge.write_frame',failed)
        with pytest.raises(OSError):
            run_judge_on_benchmark(adapter,'policy',experiment['benchmark_path'],path,3,7)
    assert adapter.calls==7 and not path.exists()
    journal=path.with_suffix('.parquet.journal.jsonl')
    # A crash during the following append must not lose the seven complete rows.
    with journal.open('ab') as stream:stream.write(b'{"incomplete":')
    results=run_judge_on_benchmark(adapter,'policy',experiment['benchmark_path'],path,3,7)
    assert len(results)==72 and adapter.calls==72
    assert pl.read_parquet(path).height==72
    before=adapter.calls
    path.unlink()  # The complete journal can rebuild a lost derived checkpoint.
    assert len(run_judge_on_benchmark(adapter,'policy',experiment['benchmark_path'],path,3,7))==72
    assert adapter.calls==before and pl.read_parquet(path).height==72


def test_budget_fitting_does_not_drop_or_duplicate_cases(experiment):
    class Packing(MockAdapter):
        calls=0
        def can_fit_today(self,prompt):
            return 'fixture 0 ' not in prompt.lower() or self.calls>=63
        def call(self,prompt):
            self.calls+=1
            return super().call(prompt)
    path=experiment['root']/'packed.parquet'
    results=run_judge_on_benchmark(Packing(),'policy',experiment['benchmark_path'],path,3,7,execution_order='balanced_clusters')
    assert len(results)==72 and len({(r.case_id,r.repeat_index) for r in results})==72


def test_cli_writes_structured_minute_pause_without_fabricated_judgment(experiment,monkeypatch):
    from scripts.run_judges import main
    review=approve_fixture(experiment)
    manifest=experiment['root']/'manifest.json'
    freeze_experiment(experiment['benchmark_path'],experiment['config_path'],experiment['models_path'],
                      experiment['policy_path'],review,experiment['validation_log'],manifest)
    class Paused(MockAdapter):
        def call(self,prompt):raise QuotaExceeded('minute limit',17,'minute')
    monkeypatch.setattr('scripts.run_judges.create_adapter',lambda *args:Paused('fake'))
    results=experiment['root']/'raw'
    monkeypatch.setattr(sys,'argv',['run_judges.py','--benchmark',str(experiment['benchmark_path']),
        '--config',str(experiment['config_path']),'--models-config',str(experiment['models_path']),
        '--prompts-dir',str(experiment['policy_path'].parent),'--manifest',str(manifest),'--results-dir',str(results)])
    with pytest.raises(SystemExit) as stopped:main()
    status=json.loads((results/'fake.status.json').read_text())
    assert stopped.value.code==75 and status['state']=='paused' and status['scope']=='minute'
    assert status['retry_after_seconds']==17 and not (results/'fake.parquet').exists()


def test_budget_report_is_offline_and_does_not_create_quota_state(experiment):
    state=experiment['root']/'quota'
    report=budget_report(experiment['models_path'],experiment['config_path'],experiment['benchmark_path'],
                         experiment['root']/'absent_results',state)
    assert report['models']['fake']['pending_cases']==72
    assert report['models']['fake']['account_credit_balance'] is None
    assert not state.exists()
