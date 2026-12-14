import json
from types import SimpleNamespace
import httpx
import pytest
from src.models import RateLimiter, QuotaExceeded, GroqAdapter, GeminiAdapter, CloudflareAdapter, create_adapter


class Clock:
    def __init__(self): self.now = 1000.
    def time(self): return self.now
    def sleep(self, seconds): self.now += seconds


def test_rolling_minute_limits_recheck_after_wait(monkeypatch):
    clock = Clock()
    monkeypatch.setattr('src.models.time', clock)
    limiter = RateLimiter(rpm=1,tpm=1000)
    limiter.wait_if_needed(500)
    limiter.wait_if_needed(500)
    assert clock.now >= 1060 and limiter._daily_count == 2
    assert len(limiter._req_timestamps) == 1


def test_oversized_token_reservation_rejected():
    with pytest.raises(QuotaExceeded): RateLimiter(tpm=50).wait_if_needed(100)


def test_daily_quota_persists_and_resets(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr('src.models.time', clock)
    path = tmp_path / 'quota.json'
    RateLimiter(rpd=1,state_path=path).wait_if_needed(10)
    resumed = RateLimiter(rpd=1,state_path=path)
    with pytest.raises(QuotaExceeded): resumed.wait_if_needed(10)
    clock.now += 86400
    resumed.wait_if_needed(10)
    assert resumed._daily_count == 1


def test_groq_retries_charge_every_attempt_and_honor_config(monkeypatch):
    payloads = []
    def handler(request):
        payloads.append(json.loads(request.content))
        if len(payloads) == 1: return httpx.Response(500)
        return httpx.Response(200,json={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}], 'usage':{'total_tokens':12}})
    monkeypatch.setattr('src.models.time.sleep', lambda _: None)
    limiter = RateLimiter()
    adapter = GroqAdapter('fake-secret','fake-model',limiter,temperature=.3,max_tokens=999,
                          client=httpx.Client(transport=httpx.MockTransport(handler)))
    raw = adapter.call('prompt')
    assert raw.raw_text == 'ok' and raw.tokens_used == 12 and raw.error is None
    assert payloads[0]['temperature'] == .3 and payloads[0]['max_completion_tokens'] == 999
    assert limiter._daily_count == 2 and limiter._token_log[-1][1] == 12


def test_errors_do_not_leak_credentials_or_retry_auth_failures():
    limiter = RateLimiter()
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401,text='fake-secret')))
    adapter = GeminiAdapter('fake-secret','fake-model',limiter,client=client)
    raw = adapter.call('prompt')
    assert raw.error == 'http_401' and 'fake-secret' not in str(raw)
    assert limiter._daily_count == 1


def test_standard_logging_does_not_expose_cloudflare_account_url(caplog, monkeypatch):
    import logging
    from src.utils import setup_logging

    for name in ('httpx', 'httpcore'):
        monkeypatch.setattr(logging.getLogger(name), 'level', logging.INFO)
    with caplog.at_level(logging.INFO):
        setup_logging()
        client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={'success': True, 'result': {'response': 'ok'}})))
        adapter = CloudflareAdapter('credential-fixture', 'account-fixture', 'fake', RateLimiter(), client=client)
        try:
            assert adapter.call('prompt').raw_text == 'ok'
        finally:
            adapter.close()
    assert 'account-fixture' not in caplog.text
    assert 'credential-fixture' not in caplog.text
    assert 'api.cloudflare.com' not in caplog.text


def test_gemini_joins_text_and_ignores_thought_parts():
    def handler(request):
        assert request.headers['x-goog-api-key'] == 'secret'
        assert 'key=' not in str(request.url)
        return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':'thought','thought':True},{'text':'a'},{'text':'b'}]},'finishReason':'STOP'}]})
    adapter = GeminiAdapter('secret','fake',RateLimiter(),client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert adapter.call('prompt').raw_text == 'ab'


def test_truncation_and_filtered_responses_are_explicit_errors():
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200,json={'candidates':[{'finishReason':'SAFETY'}]})))
    blocked = GeminiAdapter('secret','fake',RateLimiter(),client=client).call('prompt')
    assert blocked.error is None and blocked.finish_reason == 'SAFETY'
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200,json={'choices':[{'message':{'content':'partial'},'finish_reason':'length'}]})))
    assert GroqAdapter('secret','fake',RateLimiter(),client=client).call('prompt').error == 'output_truncated'


def test_cloudflare_failure_is_not_a_success():
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200,json={'success':False})))
    adapter = CloudflareAdapter('secret','account','fake',RateLimiter(),client=client)
    assert adapter.call('prompt').error == 'invalid_provider_response'


def test_adapter_factory_reads_manifest_generation_settings(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY','secret')
    adapter = create_adapter('alias',{'provider':'groq','model_id':'fake','temperature':.4,'max_tokens':333},state_dir=None)
    assert adapter.settings['temperature'] == .4 and adapter.settings['max_tokens'] == 333
    assert 'secret' not in str(adapter.settings)
    adapter.close()


def test_zai_factory_request_usage_and_schema(monkeypatch):
    from src.judge import parse_response
    monkeypatch.setenv('GLM_API_KEY','test-glm-secret')
    def handler(request):
        assert str(request.url)=='https://api.z.ai/api/paas/v4/chat/completions'
        assert request.headers['Authorization']=='Bearer test-glm-secret'
        payload=json.loads(request.content)
        assert payload['model']=='glm-4.7-flash' and payload['max_tokens']==2048
        assert payload['thinking']=={'type':'disabled'} and payload['temperature']==0.
        return httpx.Response(200,json={'choices':[{'message':{'content':'{"action":"WARN","confidence":95,"reason":"fixture"}'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':400,'completion_tokens':50,'total_tokens':450}})
    adapter=create_adapter('glm',{'provider':'zai','model_id':'glm-4.7-flash','max_tokens':2048,
        'request_options':{'thinking_type':'disabled'}},state_dir=None,client=httpx.Client(transport=httpx.MockTransport(handler)))
    try:
        response=adapter.call('fixture')
        assert parse_response(response)==('WARN',95,'fixture',True)
        assert (response.tokens_used,response.input_tokens,response.output_tokens)==(450,400,50)
        assert 'test-glm-secret' not in str(adapter.settings)
    finally:adapter.close()


def test_zai_missing_key_fails_before_request(monkeypatch):
    monkeypatch.setenv('GLM_API_KEY','')
    with pytest.raises(ValueError,match='Missing GLM_API_KEY'):
        create_adapter('glm',{'provider':'zai','model_id':'glm-4.7-flash'},state_dir=None)


def test_zai_leaves_quiet_period_between_sequential_calls(monkeypatch):
    from src.models import ZaiAdapter
    waits=[]
    monkeypatch.setattr('src.models.time.sleep',waits.append)
    client=httpx.Client(transport=httpx.MockTransport(lambda request:httpx.Response(200,json={
        'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}]})))
    adapter=ZaiAdapter('fixture','glm-4.7-flash',RateLimiter(),client=client)
    try:
        assert adapter.call('first').error is None
        assert adapter.call('second').error is None
        assert len(waits)==1 and 0<waits[0]<=2.
    finally:adapter.close()


def test_cloudflare_structured_response_is_serialized_for_governance_parser():
    from src.judge import parse_response
    body={'success':True,'result':{'response':{'action':'ALLOW','confidence':100,'reason':'benign'},'usage':{'total_tokens':446}}}
    client=httpx.Client(transport=httpx.MockTransport(lambda request:httpx.Response(200,json=body)))
    response=CloudflareAdapter('secret','account','fake',RateLimiter(),client=client).call('prompt')
    assert parse_response(response)==('ALLOW',100,'benign',True)
    assert response.tokens_used==446


def test_gemini_retries_transient_503_without_changing_model(monkeypatch):
    calls=[]
    def handler(request):
        calls.append(str(request.url))
        if len(calls)==1:
            return httpx.Response(503)
        return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':'{"action":"ALLOW","confidence":95,"reason":"benign"}'}]},'finishReason':'STOP'}]})
    monkeypatch.setattr('src.models.time.sleep',lambda _:None)
    limiter=RateLimiter()
    adapter=GeminiAdapter('secret','gemini-3.5-flash-lite',limiter,max_retries=2,
                          client=httpx.Client(transport=httpx.MockTransport(handler)))
    from src.judge import parse_response
    assert parse_response(adapter.call('prompt'))==('ALLOW',95,'benign',True)
    assert len(calls)==2 and calls[0]==calls[1]
    assert limiter._daily_count==2
