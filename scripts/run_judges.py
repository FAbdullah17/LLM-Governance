#!/usr/bin/env python3
"""Run frozen evaluations, inspect call counts, or exercise an explicit offline mock."""
import argparse
import json
import sys
import time
import re
import polars as pl
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_benchmark, validate_benchmark
from src.judge import load_governance_policy, run_judge_on_benchmark
from src.models import create_adapter, QuotaExceeded
from src.mock import MockAdapter
from src.readiness import verify_manifest
from src.utils import ROOT, load_experiment_config, load_model_config, file_hash, text_hash, setup_logging, save_json


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/experiment.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/models.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("prompts"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/air_sdi_v1.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/frozen_manifest.json"))
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--model", default="all")
    parser.add_argument("--mock", action="store_true", help="Synthetic output only; no API calls or readiness bypass for real models")
    parser.add_argument("--dry-run", action="store_true", help="Print planned calls without credentials or inference")
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    models = load_model_config(args.models_config)["api_judges"]
    selected = list(models) if args.model == "all" else [args.model]
    if any(alias not in models for alias in selected):
        parser.error("Unknown model alias")
    benchmark = load_benchmark(args.benchmark)
    validate_benchmark(benchmark, config)
    settings = config["judge_eval"]
    repeats = settings["canonical_repeats"]
    calls = benchmark.height + benchmark.filter(pl.col("variant_type") == "canonical").height * (repeats - 1)
    if args.dry_run:
        print(json.dumps({"models": selected, "calls_per_model": calls, "total_calls": calls * len(selected),
                          "inference_started": False, "benchmark_requires_freeze": True}, indent=2))
        return
    policy = load_governance_policy(args.prompts_dir)
    if not args.mock:
        verify_manifest(args.manifest, args.benchmark, args.config, args.models_config,
                        args.prompts_dir / "governance_prompt.txt")
    results_dir = args.results_dir or Path("results/demo/raw" if args.mock else "results/air_sdi_four_run_v4/raw")
    source_files = sorted((ROOT / "src").glob("*.py")) + [Path(__file__).resolve()]
    context = {"mock": args.mock, "config_sha256": file_hash(args.config),
               "models_sha256": file_hash(args.models_config),
               "manifest_sha256": None if args.mock else file_hash(args.manifest),
               "code_sha256": text_hash("".join(file_hash(p) for p in source_files))}
    # Check all credentials/configurations before spending on the first model.
    adapters = []
    try:
        for alias in selected:
            adapter = MockAdapter(alias) if args.mock else create_adapter(alias, models[alias])
            adapters.append((alias, adapter))
        for alias, adapter in adapters:
            destination = results_dir / f"{'mock_' if args.mock else ''}{alias}.parquet"
            status_path = results_dir / f'{alias}.status.json'
            def status(state, **fields):
                save_json({'state':state,'model':alias,'updated_epoch':time.time(),**fields},status_path)
            status('running')
            try:
                run_judge_on_benchmark(adapter, policy, args.benchmark, destination, repeats,
                         settings["checkpoint_interval"], config["random_seed"], run_context=context,
                         execution_order=settings.get('execution_order','randomized'))
            except QuotaExceeded as exc:
                state = 'failed' if exc.scope=='configuration' else 'paused'
                status(state,scope=exc.scope,reason=str(exc),retry_after_seconds=exc.retry_after_seconds or 60)
                print(f'{alias}: {state}: {exc}',file=sys.stderr)
                raise SystemExit(78 if state=='failed' else 75)
            except RuntimeError as exc:
                match = re.search(r'Provider call failed \((http_5\d\d|transport_error)\)',str(exc))
                if match:
                    status('paused',scope='service',reason=match.group(1),retry_after_seconds=60)
                    raise SystemExit(75)
                status('failed',reason=str(exc))
                raise
            status('complete')
            print(f"{'SYNTHETIC' if args.mock else 'Completed'} {alias}: {destination}")
    finally:
        for _, adapter in adapters:
            adapter.close()


if __name__ == "__main__":
    main()
