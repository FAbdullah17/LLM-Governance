#!/usr/bin/env python3
"""Validate a draft, export review sheets, or freeze reviewed experiment inputs."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_benchmark, validate_benchmark
from src.readiness import audit_benchmark, export_review, freeze_experiment
from src.utils import load_experiment_config, setup_logging


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/air_sdi_v1.parquet"))
    parser.add_argument("--config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/experiment.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/models.yaml"))
    parser.add_argument("--policy", type=Path, default=Path("prompts/governance_prompt.txt"))
    parser.add_argument("--review", type=Path)
    parser.add_argument("--validation-log", type=Path)
    parser.add_argument("--structural-only", action="store_true")
    parser.add_argument("--export-review", type=Path)
    parser.add_argument("--freeze", type=Path, help="Create a new frozen manifest after all readiness checks pass")
    args = parser.parse_args()
    try:
        frame = load_benchmark(args.benchmark)
        config = load_experiment_config(args.config)
        validate_benchmark(frame, config)
        if args.export_review:
            export_review(frame, args.export_review)
        if args.freeze:
            if args.structural_only or not args.review:
                parser.error("--freeze requires --review and full readiness checks")
            log = args.validation_log or args.benchmark.parent / "validation_log.csv"
            manifest = freeze_experiment(args.benchmark, args.config, args.models_config, args.policy,
                                         args.review, log, args.freeze)
            print(json.dumps(manifest, indent=2))
        elif args.structural_only or args.export_review:
            print(f"Structural checks passed: {frame.height} cases. This does not certify experiment readiness.")
        else:
            audit = audit_benchmark(frame, config, args.review or args.benchmark.parent / "review.csv", args.validation_log or args.benchmark.parent / "validation_log.csv")
            print(json.dumps(audit, indent=2))
            if not audit["ready"]:
                return 2
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"Validation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
