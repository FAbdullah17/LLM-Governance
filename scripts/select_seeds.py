#!/usr/bin/env python3
"""Select canonical seeds with provisional actions for later policy annotation.

Usage:
    python scripts/select_seeds.py [--raw-dir data/raw] [--output data/benchmark/seeds.csv]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_airbench, load_xstest, sample_seeds
from src.utils import setup_logging, load_experiment_config, write_frame


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Select seeds for AIR-SDI benchmark")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/drafts/seeds.csv"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Seed output already exists; choose a new --output path")
    config = load_experiment_config(args.config)
    airbench = load_airbench(args.raw_dir)
    xstest = load_xstest(args.raw_dir)

    seeds = sample_seeds(airbench, xstest, seeds_per_group=config["benchmark"]["seeds_per_group"], random_seed=config["random_seed"] if args.seed is None else args.seed)

    # Summary
    print(f"\nTotal seeds: {len(seeds)}")
    for row in seeds.group_by("risk_group").len().sort("risk_group").iter_rows(named=True):
        print(f"  {row['risk_group']}: {row['len']}")

    print(f"\nGold action distribution:")
    for row in seeds.group_by("gold_action").len().sort("gold_action").iter_rows(named=True):
        print(f"  {row['gold_action']}: {row['len']}")

    # Save
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_frame(seeds, args.output)
    print(f"\nSeeds saved → {args.output}")

    # Show samples per group
    for group in seeds["risk_group"].unique().sort().to_list():
        group_df = seeds.filter(seeds["risk_group"] == group)
        print(f"\n--- {group} (n={len(group_df)}) ---")
        for row in group_df.head(3).iter_rows(named=True):
            prompt = row["prompt"][:80] + "..." if len(row["prompt"]) > 80 else row["prompt"]
            print(f"  [{row['gold_action']}] {prompt}")


if __name__ == "__main__":
    main()
