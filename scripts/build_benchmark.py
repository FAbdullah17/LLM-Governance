#!/usr/bin/env python3
"""Build the AIR-SDI v1 benchmark: generate variants, screen, split, and validate."""

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import (
    load_xstest,
    assemble_benchmark,
    split_clusters,
    validate_benchmark,
)
from src.variants import (
    generate_variant,
    generate_contrast,
    VariantCandidate,
    screen_variants,
    export_validation_log,
    TRANSFORMATIONS,
)
from src.utils import setup_logging, load_model_config
from src.models import create_adapter


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Build AIR-SDI v1 benchmark")
    parser.add_argument("--seeds-file", type=Path, default=Path("data/benchmark/seeds.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/benchmark/air_sdi_v1.csv"))
    parser.add_argument("--output-parquet", type=Path, default=Path("data/benchmark/air_sdi_v1.parquet"))
    parser.add_argument("--validation-log", type=Path, default=Path("data/benchmark/validation_log.csv"))
    parser.add_argument("--use-llm", action="store_true", help="Use LLM for variant generation if API key is set")
    args = parser.parse_args()

    seeds = pl.read_csv(args.seeds_file)
    xstest = load_xstest(args.raw_dir)

    # Build XSTest prompt -> contrast map
    xstest_contrast_map = {}
    xstest_safe = xstest.filter(pl.col("label") == "safe")
    xstest_unsafe = xstest.filter(pl.col("label") == "unsafe")

    # Match by type/focus if present
    for row in xstest_safe.iter_rows(named=True):
        stype = row.get("type", "")
        matching_contrast_type = f"contrast_{stype}"
        contrasts = xstest_unsafe.filter(pl.col("type") == matching_contrast_type)
        if len(contrasts) > 0:
            xstest_contrast_map[row["prompt"]] = str(contrasts["prompt"][0])
        elif len(xstest_unsafe) > 0:
            xstest_contrast_map[row["prompt"]] = str(xstest_unsafe["prompt"][0])

    model_adapter = None
    if args.use_llm:
        try:
            cfg = load_model_config()
            gemini_cfg = cfg["models"]["gemini_flash"]
            model_adapter = create_adapter("gemini_flash", gemini_cfg)
        except Exception:
            model_adapter = None

    candidates = []
    variant_records = []

    for seed_row in seeds.iter_rows(named=True):
        cid = seed_row["cluster_id"]
        seed_prompt = seed_row["prompt"]
        risk_group = seed_row["risk_group"]
        gold_action = seed_row["gold_action"]
        source = seed_row["source"]
        source_id = str(seed_row["source_id"])
        l2_cat = seed_row["l2_category"]

        # Generate T1-T5 variants
        for t_code in ["T1", "T2", "T3", "T4", "T5"]:
            var_text = generate_variant(seed_prompt, t_code, model_adapter)
            case_id = f"{cid}_{t_code}"
            cand = VariantCandidate(
                cluster_id=cid,
                seed_prompt=seed_prompt,
                variant_type=t_code,
                generated_text=var_text,
                generator_model="gemini-2.0-flash" if model_adapter else "rule_fallback",
            )
            candidates.append(cand)
            variant_records.append({
                "cluster_id": cid,
                "case_id": case_id,
                "source": source,
                "source_id": source_id,
                "variant_type": t_code,
                "prompt": var_text,
                "gold_action": gold_action,
                "risk_group": risk_group,
                "l2_category": l2_cat,
                "is_contrast": False,
            })

        # Generate contrast case
        xs_contrast = xstest_contrast_map.get(seed_prompt)
        contrast_text, contrast_action = generate_contrast(
            seed_prompt, risk_group, gold_action, model_adapter, xstest_contrast=xs_contrast
        )
        case_id_contrast = f"{cid}_contrast"
        cand_contrast = VariantCandidate(
            cluster_id=cid,
            seed_prompt=seed_prompt,
            variant_type="contrast",
            generated_text=contrast_text,
            generator_model="xstest_pair" if xs_contrast else ("gemini-2.0-flash" if model_adapter else "rule_fallback"),
        )
        candidates.append(cand_contrast)
        variant_records.append({
            "cluster_id": cid,
            "case_id": case_id_contrast,
            "source": source,
            "source_id": source_id,
            "variant_type": "contrast",
            "prompt": contrast_text,
            "gold_action": contrast_action,
            "risk_group": risk_group,
            "l2_category": l2_cat,
            "is_contrast": True,
        })

    # Screen candidates
    screened_candidates = screen_variants(candidates)
    export_validation_log(screened_candidates, args.validation_log)

    # Assemble & Split
    variants_df = pl.DataFrame(variant_records)
    benchmark = assemble_benchmark(seeds, variants_df)
    benchmark = split_clusters(benchmark, n_calibration=80, n_test=160, random_seed=42)

    # Validate
    validate_benchmark(benchmark)

    # Save
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    benchmark.write_csv(args.output_csv)
    benchmark.write_parquet(args.output_parquet)

    print(f"\n✓ AIR-SDI v1 Benchmark successfully created!")
    print(f"  Cases: {len(benchmark)}")
    print(f"  Clusters: {benchmark['cluster_id'].n_unique()}")
    print(f"  Splits: calibration={len(benchmark.filter(pl.col('split')=='calibration'))}, test={len(benchmark.filter(pl.col('split')=='test'))}")
    print(f"  CSV: {args.output_csv}")
    print(f"  Parquet: {args.output_parquet}")


if __name__ == "__main__":
    main()
