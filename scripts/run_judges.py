#!/usr/bin/env python3
"""Run governance judge evaluations across the AIR-SDI benchmark."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_benchmark
from src.judge import load_governance_policy, run_judge_on_benchmark
from src.models import create_adapter
from src.utils import setup_logging, load_model_config


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Run AIR-SDI governance judge evaluation")
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("prompts"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/benchmark/air_sdi_v1.parquet"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--model", type=str, default="all", help="Specific model name or 'all'")
    parser.add_argument("--canonical-repeats", type=int, default=3)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    args = parser.parse_args()

    cfg = load_model_config(args.models_config)
    api_judges = cfg.get("api_judges", {})
    policy = load_governance_policy(args.prompts_dir)

    models_to_run = list(api_judges.keys()) if args.model == "all" else [args.model]

    for model_name in models_to_run:
        if model_name not in api_judges:
            print(f"Error: Model '{model_name}' not found in {args.models_config}")
            continue

        model_cfg = api_judges[model_name]
        adapter = create_adapter(model_name, model_cfg)
        output_path = args.results_dir / f"{model_name}.parquet"

        print(f"\n EVALUATING MODEL: {model_name} ({adapter.model_id})")
        run_judge_on_benchmark(
            adapter=adapter,
            policy=policy,
            benchmark_path=args.benchmark,
            output_path=output_path,
            canonical_repeats=args.canonical_repeats,
            checkpoint_interval=args.checkpoint_interval,
        )
        print(f"✓ Completed {model_name} → {output_path}")


if __name__ == "__main__":
    main()
