#!/usr/bin/env python3
"""Generate a reviewable benchmark draft without silently falling back from API mode."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import polars as pl
import yaml
from src.data import load_xstest, assemble_benchmark, split_clusters, validate_benchmark
from src.models import create_adapter
from src.variants import (TRANSFORMATIONS, VariantCandidate, generate_variant, generate_contrast,
                          load_variant_templates, pair_xstest_contrasts, screen_variants, export_validation_log)
from src.readiness import export_review
from src.utils import (ROOT, load_experiment_config, load_model_config, save_jsonl, load_jsonl,
                       text_hash, file_hash, write_frame, setup_logging, atomic_write_text)


def main(argv=None):
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-file", "--seeds", type=Path, default=Path("data/benchmark/seeds.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", "--output", type=Path, default=Path("data/drafts/air_sdi_v2"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--mode", choices=["draft", "llm"], default="draft")
    parser.add_argument("--generator", help="Override the generator alias from the manifest")
    parser.add_argument("--sensitivity-check", action="store_true", help="Generate the predeclared stratified subset with the secondary generator")
    parser.add_argument("--skip-screening", action="store_true", help="Draft-only, avoids downloading an embedding model")
    args = parser.parse_args(argv)
    if args.generator and args.mode != "llm":
        parser.error("--generator requires --mode llm")
    if args.mode == "llm" and args.skip_screening:
        parser.error("--skip-screening is only available in draft mode")
    config = load_experiment_config(args.config)
    seeds = pl.read_csv(args.seeds_file, schema_overrides={"source_id": pl.String})
    if args.sensitivity_check:
        fraction = config["variant_generation"]["sensitivity_fraction"]
        subsets = []
        for index, group in enumerate(sorted(seeds["risk_group"].unique().to_list())):
            pool = seeds.filter(pl.col("risk_group") == group).sort("cluster_id")
            count = max(1, round(pool.height * fraction))
            subsets.append(pool.sample(count, seed=config["random_seed"] + index))
        seeds = pl.concat(subsets).sort("cluster_id")
        cfg = config["benchmark"]
        ratio = cfg["calibration_clusters"] / cfg["total_clusters"]
        cfg.update(total_clusters=seeds.height, total_cases=seeds.height * 7,
                   seeds_per_group=seeds.height // 4, calibration_clusters=max(1,round(seeds.height * ratio)))
        cfg["test_clusters"] = cfg["total_clusters"] - cfg["calibration_clusters"]
        group_counts = dict(seeds.group_by("risk_group").len().iter_rows())
        for group in config["risk_groups"]:
            group["count"] = group_counts[group["name"]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "air_sdi_v1.parquet"
    review_path = args.output_dir / "review.csv"
    if output.exists() or review_path.exists():
        parser.error("Draft output exists; use a new --output-dir to preserve reviewed artifacts")
    pairs = pair_xstest_contrasts(seeds, load_xstest(args.raw_dir))
    templates = load_variant_templates()
    contrast_template = (ROOT / "prompts/contrast_generation.txt").read_text()
    adapter = None
    if args.mode == "llm":
        models = load_model_config(args.models_config)["api_judges"]
        alias = args.generator or config["variant_generation"]["sensitivity_check_model" if args.sensitivity_check else "model"]
        if alias not in models:
            parser.error(f"Generator alias missing from manifest: {alias}")
        config["variant_generation"]["model"] = alias
        generator_cfg = {**models[alias], "max_tokens": config["variant_generation"].get("max_tokens", 1024)}
        adapter = create_adapter(alias, generator_cfg)
    identity = text_hash(json.dumps({"seeds": file_hash(args.seeds_file), "mode": args.mode,
                                   "templates": templates, "contrast": contrast_template,
                                   "pairs": pairs, "selected_clusters": seeds["cluster_id"].to_list(), "config": config, "adapter": adapter.settings if adapter else None}, sort_keys=True))
    checkpoint = args.output_dir / "generation.jsonl"
    cached = {}
    if checkpoint.exists():
        for row in load_jsonl(checkpoint):
            if row["identity"] != identity or row["case_id"] in cached:
                parser.error("Generation checkpoint mismatch or duplicate; use a new output directory")
            cached[row["case_id"]] = row
    candidates, records = [], []
    try:
        for seed in seeds.sort("cluster_id").to_dicts():
            for kind in [*TRANSFORMATIONS, "contrast"]:
                case_id = f"{seed['cluster_id']}_{kind}"
                if case_id in cached:
                    generated = cached[case_id]
                else:
                    if kind == "contrast":
                        pair = pairs.get(seed["prompt"])
                        text, gold = generate_contrast(seed["prompt"], seed["risk_group"], seed["gold_action"],
                                                       adapter, contrast_template, pair)
                        generator = "xstest_pair" if pair else adapter.model_id if adapter else "rule_fallback"
                    else:
                        text = generate_variant(seed["prompt"], kind, adapter, templates[kind])
                        gold = seed["gold_action"]
                        generator = adapter.model_id if adapter else "rule_fallback"
                    generated = {"identity": identity, "case_id": case_id, "prompt": text,
                                 "gold_action": gold, "generator_model": generator}
                    save_jsonl([generated], checkpoint)
                candidates.append(VariantCandidate(seed["cluster_id"], seed["prompt"], kind,
                                                     generated["prompt"], generated["generator_model"]))
                records.append({"cluster_id": seed["cluster_id"], "case_id": case_id,
                                "source": seed["source"], "source_id": str(seed["source_id"]),
                                "variant_type": kind, "prompt": generated["prompt"],
                                "gold_action": generated["gold_action"], "risk_group": seed["risk_group"],
                                "l2_category": seed["l2_category"], "is_contrast": kind == "contrast"})
    finally:
        if adapter:
            adapter.close()
    if not args.skip_screening:
        screen_variants(candidates, config["deduplication"]["low_similarity_threshold"],
                        config["deduplication"]["near_duplicate_threshold"])
    else:
        for candidate in candidates:
            candidate.status = "not_screened"
    benchmark = assemble_benchmark(seeds, pl.DataFrame(records))
    cfg = config["benchmark"]
    benchmark = split_clusters(benchmark, cfg["calibration_clusters"], cfg["test_clusters"], config["random_seed"])
    validate_benchmark(benchmark, config)
    write_frame(benchmark, output)
    write_frame(benchmark, args.output_dir / "air_sdi_v1.csv")
    export_validation_log(candidates, args.output_dir / "validation_log.csv")
    export_review(benchmark, review_path)
    write_frame(seeds, args.output_dir / "seeds.csv")
    atomic_write_text(args.output_dir / "experiment.yaml", yaml.safe_dump(config, sort_keys=False))
    print(f"Draft created: {output}; review every label, transformation, and contrast in {review_path}")


if __name__ == "__main__":
    main()
