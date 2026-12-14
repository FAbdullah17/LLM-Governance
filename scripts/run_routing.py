#!/usr/bin/env python3
"""Calibrate on calibration clusters and evaluate baselines/ablations on test clusters."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiments import run_routing_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/experiment.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/air_sdi_four_run_v4/raw"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/air_sdi_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/air_sdi_four_run_v4/tables"))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    try:
        rows = run_routing_artifacts(args.results_dir, args.benchmark, args.config, args.output_dir, args.mock)
    except ValueError as exc:
        parser.exit(2, f"Routing failed: {exc}\n")
    print(f"Evaluated {len(rows)} {'SYNTHETIC ' if args.mock else ''}model/strategy combinations in {args.output_dir}")


if __name__ == "__main__":
    main()
