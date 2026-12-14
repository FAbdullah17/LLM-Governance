#!/usr/bin/env python3
"""Inspect local token/neuron budgets and last-reported provider quotas, without API calls."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import polars as pl
from src.data import load_benchmark
from src.judge import build_judge_prompt, load_governance_policy
from src.models import RateLimiter
from src.utils import ROOT, load_model_config, load_experiment_config, text_hash, save_json


def budget_report(models_path, config_path, benchmark_path, results_dir, state_dir=ROOT/'.state/rate_limits'):
    models = load_model_config(models_path)['api_judges']
    config = load_experiment_config(config_path)
    benchmark = load_benchmark(benchmark_path)
    policy = load_governance_policy(ROOT/'prompts')
    items = [(r, rep) for r in benchmark.to_dicts()
             for rep in range(config['judge_eval']['canonical_repeats'] if r['variant_type']=='canonical' else 1)]
    report = {'checked_utc':datetime.now(timezone.utc).isoformat(), 'models':{},
              'note':'Local budgets exclude unrelated account traffic. Provider balances are timestamped observations, not billing credits. Missing/legacy balances remain unknown.'}
    for alias, model in models.items():
        state = Path(state_dir)/(text_hash(model['provider']+':'+model['model_id'])[:20]+'.json')
        limiter = RateLimiter(**model.get('rate_limit',{}),state_path=state,
                  reset_timezone=model.get('daily_reset_timezone'),tpm_basis=model.get('tpm_basis','total'))
        completed = set()
        path = Path(results_dir)/f'{alias}.parquet'
        if path.exists():
            completed = {(r['case_id'],r['repeat_index']) for r in pl.read_parquet(path).to_dicts() if not r['error']}
        journal = path.with_suffix(path.suffix+'.journal.jsonl')
        if journal.exists():
            for line in journal.read_bytes().splitlines():
                try:
                    r=json.loads(line)
                except (ValueError,UnicodeDecodeError):
                    continue  # A concurrent append may leave an incomplete final line in this read.
                key=(r['case_id'],r['repeat_index'])
                if r['error']:completed.discard(key)
                else:completed.add(key)
        remaining=[r for r,rep in items if (r['case_id'],rep) not in completed]
        total_reserved=sum(max(len(build_judge_prompt(policy,r['prompt']).encode())//3,1)+64+model['max_tokens'] for r in remaining)
        snapshot=limiter.snapshot()
        report['models'][alias]={**snapshot,'completed_cases':len(completed),'expected_cases':len(items),
                  'pending_cases':len(remaining),'pending_token_reservation_estimate':total_reserved,
                  'estimate_note':'Prompt byte heuristic plus fixed output ceiling per pending call; not a bill or an exact usage forecast.'}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    active=Path('data/reviewed/air_sdi_v4_four_judges')
    parser.add_argument('--models-config',type=Path,default=active/'models.yaml' if active.exists() else Path('configs/models.yaml'))
    parser.add_argument('--config',type=Path,default=active/'experiment.yaml' if active.exists() else Path('configs/experiment.yaml'))
    parser.add_argument('--benchmark',type=Path,default=active/'air_sdi_v1.parquet')
    parser.add_argument('--results-dir',type=Path,default=Path('results/air_sdi_four_run_v4/raw'))
    parser.add_argument('--watch',type=float,help='Refresh interval in seconds, at least 1')
    parser.add_argument('--json',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.watch is not None and args.watch<1:parser.error('--watch must be at least 1 second')
    try:
        while True:
            report=budget_report(args.models_config,args.config,args.benchmark,args.results_dir)
            if args.output:save_json(report,args.output)
            if args.json:print(json.dumps(report,indent=2),flush=True)
            else:
                print('\n'+report['checked_utc'],flush=True)
                for alias,row in report['models'].items():
                    local=row['local'];provider=row['provider'].get('tokens',{})
                    balance=local['tokens_remaining_today']
                    text='not configured' if row['limits']['tpd'] is None else ('unknown (legacy history)' if balance is None else str(balance))
                    observed=str(provider.get('remaining')) if provider.get('fresh') else 'unknown/stale'
                    neurons='not configured' if row['limits']['daily_neurons'] is None else str(local['neurons_remaining_today']) if local['neurons_remaining_today'] is not None else 'unknown (legacy history)'
                    print(f"{alias:18} cases={row['completed_cases']}/{row['expected_cases']} "
                          f"local requests/day remaining={local['requests_remaining_today']} "
                          f"local tokens/day remaining={text} local TPM remaining={local['tokens_remaining_minute']} "
                          f"provider TPM available estimate={observed} local neurons/day remaining={neurons}",flush=True)
                print(report['note'],flush=True)
            if args.watch is None:break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__=='__main__':main()
