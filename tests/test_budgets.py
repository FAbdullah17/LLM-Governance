import json
from pathlib import Path
import httpx
import pytest
from src.models import RateLimiter, QuotaExceeded, GroqAdapter, GeminiAdapter, CloudflareAdapter, duration_seconds
from tests.test_models import Clock


def test_daily_tokens_reserve_reconcile_and_survive_restart(tmp_path, monkeypatch):
    clock=Clock();monkeypatch.setattr('src.models.time',clock)
    path=tmp_path/'quota.json'
    limiter=RateLimiter(tpd=100,state_path=path)
    limiter.wait_if_needed(80,input_tokens=60,output_tokens=20)
    limiter.reconcile_tokens(30,80,input_tokens=20,output_tokens=10)
    assert limiter.snapshot()['local']['tokens_remaining_today']==70
    resumed=RateLimiter(tpd=100,state_path=path)
    with pytest.raises(QuotaExceeded) as stopped:resumed.wait_if_needed(71)
    assert stopped.value.scope=='daily' and stopped.value.retry_after_seconds>86000
    resumed.wait_if_needed(70)
    assert resumed.snapshot()['local']['tokens_remaining_today']==0
    clock.now+=86400
    resumed.wait_if_needed(100)
    assert resumed.snapshot()['local']['tokens_used_today']==100


def test_legacy_history_is_unknown_not_zero(tmp_path,monkeypatch):
    clock=Clock();monkeypatch.setattr('src.models.time',clock)
    path=tmp_path/'legacy.json'
    path.write_text(json.dumps({'requests':[999.],'tokens':[[999.,25]],'daily_count':5,'day_start':900.}))
    limiter=RateLimiter(tpd=200000,daily_neurons=10000,state_path=path)
    assert limiter.snapshot()['local']['tokens_remaining_today'] is None
    assert limiter.snapshot()['local']['neurons_remaining_today'] is None
    with pytest.raises(QuotaExceeded,match='unknown'):limiter.wait_if_needed(10)


def test_calendar_migration_does_not_erase_recent_legacy_usage(tmp_path,monkeypatch):
    clock=Clock();clock.now=90000;monkeypatch.setattr('src.models.time',clock)
    path=tmp_path/'legacy.json'
    path.write_text(json.dumps({'requests':[89999.],'tokens':[[89999.,25]],'daily_count':5,'day_start':85000.}))
    limiter=RateLimiter(tpd=100,reset_timezone='UTC',state_path=path)
    assert limiter.snapshot()['local']['requests_used_today']==5
    assert limiter.snapshot()['local']['tokens_remaining_today'] is None
    clock.now=172801
    assert limiter.snapshot()['local']['tokens_remaining_today']==100


def test_split_minute_limits_and_input_basis(monkeypatch):
    clock=Clock();monkeypatch.setattr('src.models.time',clock)
    limiter=RateLimiter(tpm=100,itpm=100,otpm=100,tpm_basis='input')
    limiter.wait_if_needed(120,input_tokens=20,output_tokens=100)
    limiter.reconcile_tokens(30,120,input_tokens=10,output_tokens=20)
    assert limiter.snapshot()['local']['tokens_remaining_minute']==90
    limiter.wait_if_needed(100,input_tokens=10,output_tokens=90)
    assert clock.now>=1060  # Output quota, rather than combined TPM, caused the pause.


def test_observed_balances_are_timestamped_and_only_lower_limits(monkeypatch):
    clock=Clock();monkeypatch.setattr('src.models.time',clock)
    limiter=RateLimiter(rpd=1000,tpm=8000)
    limiter.observe_headers({'x-ratelimit-limit-requests':'1000','x-ratelimit-remaining-requests':'900',
      'x-ratelimit-reset-requests':'2h','x-ratelimit-limit-tokens':'4000','x-ratelimit-remaining-tokens':'20','x-ratelimit-reset-tokens':'5s'})
    assert limiter.tpm==4000
    snapshot=limiter.snapshot()
    assert snapshot['provider']['tokens']['reported_remaining']==20
    assert snapshot['account_credit_balance'] is None
    limiter.wait_if_needed(30)
    assert clock.now>=1005
    assert not limiter.snapshot()['provider']['tokens']['fresh']


@pytest.mark.parametrize(('value','expected'), [('2m59.56s',179.56),('150ms',.15),('5',5),('bad',None),('inf',None)])
def test_duration_parser(value,expected):
    assert duration_seconds(value)==expected


def test_minute_429_does_not_turn_into_daily_pause(monkeypatch):
    monkeypatch.setattr('src.models.time.sleep',lambda _:None)
    client=httpx.Client(transport=httpx.MockTransport(lambda _:httpx.Response(429,headers={'retry-after':'17'},json={'error':{'message':'Tokens per minute rate limit'}})))
    adapter=GroqAdapter('secret','fake',RateLimiter(),client=client,max_retries=1)
    with pytest.raises(QuotaExceeded) as stopped:adapter.call('hello')
    assert stopped.value.scope=='minute' and stopped.value.retry_after_seconds==17


def test_daily_429_honors_reset_and_does_not_retry(monkeypatch):
    calls=[]
    def handle(request):
        calls.append(request)
        return httpx.Response(429,headers={'retry-after':'3600'},json={'error':{'message':'Tokens per day quota reached'}})
    adapter=GroqAdapter('secret','fake',RateLimiter(),client=httpx.Client(transport=httpx.MockTransport(handle)))
    with pytest.raises(QuotaExceeded) as stopped:adapter.call('hello')
    assert len(calls)==1 and stopped.value.scope=='daily' and stopped.value.retry_after_seconds==3600
    assert 'secret' not in str(stopped.value)


def test_cloudflare_neuron_reservation_is_reconciled_from_split_usage():
    body={'success':True,'result':{'response':'ok','usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}}}
    limiter=RateLimiter(daily_neurons=100)
    adapter=CloudflareAdapter('secret','account','fake',limiter,max_tokens=32,
       neuron_rates={'input_per_million':24545,'output_per_million':77273},
       client=httpx.Client(transport=httpx.MockTransport(lambda _:httpx.Response(200,json=body))))
    response=adapter.call('hello')
    assert response.input_tokens==100 and response.output_tokens==20
    assert limiter.snapshot()['local']['neurons_used_today']==pytest.approx(3.99996)


def test_neuron_budget_without_pricing_fails_before_request():
    adapter=CloudflareAdapter('secret','account','fake',RateLimiter(daily_neurons=100))
    with pytest.raises(QuotaExceeded,match='pricing'):adapter.call('hello')


def test_generation_identity_does_not_change_when_provider_caps_change():
    limiter=RateLimiter(tpm=8000,rpd=1000)
    adapter=GroqAdapter('secret','fake',limiter)
    before=adapter.settings
    limiter.observe_headers({'x-ratelimit-limit-tokens':'1000','x-ratelimit-remaining-tokens':'500','x-ratelimit-reset-tokens':'10s'})
    assert adapter.settings==before
    adapter.close()


def test_one_process_per_actual_model_is_enforced_across_aliases(tmp_path,monkeypatch):
    from src.models import create_adapter
    monkeypatch.setenv('GROQ_API_KEY','fake-secret')
    config={'provider':'groq','model_id':'same/model','max_tokens':32}
    first=create_adapter('first',config,state_dir=tmp_path)
    try:
        with pytest.raises(RuntimeError,match='quota ledger'):
            create_adapter('second',config,state_dir=tmp_path)
    finally:
        first.close()
    resumed=create_adapter('second',config,state_dir=tmp_path)
    resumed.close()


def test_inconsistent_usage_cannot_refund_a_reserved_budget():
    limiter=RateLimiter(tpd=1000)
    body={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
          'usage':{'prompt_tokens':50,'completion_tokens':20,'total_tokens':1}}
    adapter=GroqAdapter('secret','fake',limiter,max_tokens=32,
             client=httpx.Client(transport=httpx.MockTransport(lambda _:httpx.Response(200,json=body))))
    response=adapter.call('hello')
    assert response.error=='invalid_provider_response'
    assert limiter.snapshot()['local']['tokens_used_today']>1
