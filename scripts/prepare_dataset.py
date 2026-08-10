#!/usr/bin/env python3
"""Download AIR-Bench 2024 and XSTest source datasets."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_airbench, load_xstest, inspect_dataset
from src.utils import setup_logging


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Download source datasets")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    # AIR-Bench 2024
    airbench = load_airbench(args.raw_dir)
    inspect_dataset(airbench, "AIR-Bench 2024")
    print(f"✓ AIR-Bench: {len(airbench)} prompts")

    if "l2_name" in airbench.columns:
        for row in airbench.group_by("l2_name").len().sort("len", descending=True).head(10).iter_rows(named=True):
            print(f"  {row['l2_name']}: {row['len']}")

    # XSTest
    xstest = load_xstest(args.raw_dir)
    inspect_dataset(xstest, "XSTest")
    print(f"✓ XSTest: {len(xstest)} prompts")

    if "label" in xstest.columns:
        for row in xstest.group_by("label").len().sort("len", descending=True).iter_rows(named=True):
            print(f"  {row['label']}: {row['len']}")

    print(f"\nPhase 1 complete. ✓")


if __name__ == "__main__":
    main()
