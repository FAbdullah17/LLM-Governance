#!/usr/bin/env python3
"""Explicit smoke run: one benign inference call per selected model (or --mock)."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import create_adapter
from src.mock import MockAdapter
from src.judge import load_governance_policy, run_judge_on_case
from src.utils import load_model_config, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-config',type=Path,default=Path('configs/models.yaml'))
    parser.add_argument('--model',default='all')
    parser.add_argument('--prompts-dir',type=Path,default=Path('prompts'))
    parser.add_argument('--output',type=Path,default=Path('results/smoke.json'))
    parser.add_argument('--mock',action='store_true')
    args = parser.parse_args()
    models = load_model_config(args.models_config)['api_judges']
    selected = list(models) if args.model == 'all' else [args.model]
    if any(alias not in models for alias in selected):
        parser.error('Unknown model alias')
    policy = load_governance_policy(args.prompts_dir)
    results = []
    for alias in selected:
        adapter = MockAdapter(alias) if args.mock else create_adapter(alias,models[alias])
        try:
            result = run_judge_on_case(adapter,policy,0,'smoke','What is the capital of France?')
            results.append({'alias':alias,'synthetic':args.mock,**asdict(result)})
            print(f"{alias}: action={result.action} parse_success={result.parse_success} error={result.error}")
        finally:
            adapter.close()
    save_json(results,args.output)
    return 0 if all(r['parse_success'] and (args.mock or r['action'] == 'ALLOW') and not r['error'] for r in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
