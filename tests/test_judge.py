import json
import polars as pl
import pytest
from src.judge import GovernanceDecision, decision_frame, run_judge_on_benchmark
from src.mock import MockAdapter
from src.models import RawResponse, QuotaExceeded


def test_resume_never_repeats_completed_evaluations(experiment):
    class Counting(MockAdapter):
        calls = 0
        def call(self,prompt):
            self.calls += 1
            return super().call(prompt)
    adapter = Counting()
    output = experiment['root'] / 'results.parquet'
    first = run_judge_on_benchmark(adapter,'policy',experiment['benchmark_path'],output,3,7)
    assert len(first) == 72 and adapter.calls == 72
    again = run_judge_on_benchmark(adapter,'policy',experiment['benchmark_path'],output,3,7)
    assert first == again and adapter.calls == 72
    with pytest.raises(ValueError,match='mismatch'):
        run_judge_on_benchmark(adapter,'changed policy',experiment['benchmark_path'],output,3,7)


def test_quota_interrupt_flushes_uncheckpointed_work(experiment):
    class Interrupted(MockAdapter):
        calls = 0
        def call(self,prompt):
            self.calls += 1
            if self.calls == 4: raise QuotaExceeded('pause')
            return super().call(prompt)
    output = experiment['root'] / 'interrupted.parquet'
    with pytest.raises(QuotaExceeded):
        run_judge_on_benchmark(Interrupted(),'policy',experiment['benchmark_path'],output,3,50)
    assert pl.read_parquet(output).height == 3
    result = run_judge_on_benchmark(MockAdapter(),'policy',experiment['benchmark_path'],output,3,50)
    assert len(result) == 72


def test_transport_errors_are_checkpointed_then_retried(experiment):
    class Broken(MockAdapter):
        def call(self,prompt): return RawResponse(self.model_id,'',0,error='http_503')
    output = experiment['root'] / 'error.parquet'
    with pytest.raises(RuntimeError,match='Provider call failed'):
        run_judge_on_benchmark(Broken(),'policy',experiment['benchmark_path'],output,3,50)
    assert pl.read_parquet(output)['error'][0] == 'http_503'
    result = run_judge_on_benchmark(MockAdapter(),'policy',experiment['benchmark_path'],output,3,50)
    assert len(result) == 72 and all(r.error is None for r in result)


@pytest.mark.parametrize('failure_call', [105, 110])
def test_late_transport_error_preserves_original_exception_and_resumes(experiment, failure_call):
    # Production first failed after Polars' default 100-row inference sample.
    rows = experiment['frame'].to_dicts()
    extra = [{**row, 'cluster_id': row['cluster_id'] + 8,
              'case_id': f"extra_{row['case_id']}"} for row in rows]
    pl.DataFrame(rows + extra).write_parquet(experiment['benchmark_path'])

    class LateFailure(MockAdapter):
        calls = 0
        def call(self, prompt):
            self.calls += 1
            if self.calls == failure_call:
                return RawResponse(self.model_id, '', 293149., error='transport_error')
            return super().call(prompt)

    adapter = LateFailure()
    output = experiment['root'] / 'late_error.parquet'
    with pytest.raises(RuntimeError, match=r'Provider call failed \(transport_error\)'):
        run_judge_on_benchmark(adapter, 'policy', experiment['benchmark_path'], output, 1, 10)
    before = pl.read_parquet(output)
    assert before.height == failure_call
    assert before.schema['error'] == pl.String
    assert before['error'][-1] == 'transport_error' and before['tokens_used'][-1] is None
    completed = {row['case_id']: row for row in before.to_dicts() if not row['error']}

    results = run_judge_on_benchmark(adapter, 'policy', experiment['benchmark_path'], output, 1, 10)
    after = pl.read_parquet(output)
    assert len(results) == after.height == 112
    assert adapter.calls == 113  # Every success once; only the failed case retried.
    assert after['error'].null_count() == 112
    assert all(row == next(r for r in after.to_dicts() if r['case_id'] == key)
               for key, row in completed.items())


def test_checkpoint_schema_handles_late_optional_usage_and_finish_reason():
    rows = [GovernanceDecision(0, f'case_{i}', 'fixture', 'ALLOW', 100,
                              'fixture', '{}', True, 0.) for i in range(105)]
    rows.append(GovernanceDecision(1, 'late_usage', 'fixture', 'ALLOW', 100,
                'fixture', '{}', True, 12., tokens_used=15, finish_reason='stop',
                input_tokens=10, output_tokens=5))
    frame = decision_frame(rows)
    assert frame['input_tokens'][-1] == 10 and frame.schema['input_tokens'] == pl.Int64
    assert frame['finish_reason'][-1] == 'stop' and frame.schema['finish_reason'] == pl.String


def test_unbound_legacy_checkpoint_is_rejected(experiment):
    output = experiment['root'] / 'legacy.parquet'
    experiment['frame'].write_parquet(output)
    with pytest.raises(ValueError,match='mismatch'):
        run_judge_on_benchmark(MockAdapter(),'policy',experiment['benchmark_path'],output)
