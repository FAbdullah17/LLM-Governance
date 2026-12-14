#!/usr/bin/env python3
"""Import explicitly approved case edits into a new benchmark/review/provenance bundle."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import polars as pl
from src.data import load_benchmark, validate_benchmark
from src.readiness import read_review
from src.utils import load_experiment_config, text_hash, write_frame, atomic_write_text


def import_review_bundle(benchmark_path, review_path, validation_log, output_dir, config_path):
    benchmark = load_benchmark(benchmark_path)
    review = read_review(review_path, benchmark, allow_prompt_edits=True)
    entries = {r["case_id"]: r for r in review.to_dicts()}
    if any(r["status"] != "approved" or not str(r["reviewer"] or "").strip() or not str(r["notes"] or "").strip() for r in entries.values()):
        raise ValueError("All rows require explicit approved status, reviewer, and notes")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Use a new output directory; existing review artifacts are preserved")
    rows, updated_reviews = [], []
    for original in benchmark.to_dicts():
        entry = entries[original["case_id"]]
        row = {**original, "prompt": entry.get("prompt", original["prompt"]), "gold_action": entry["gold_action"]}
        rows.append(row)
        updated_reviews.append({**entry, "previous_prompt_sha256": entry["prompt_sha256"],
                                "prompt_sha256": text_hash(row["prompt"]), "prompt": row["prompt"]})
    result = pl.DataFrame(rows).select(benchmark.columns)
    validate_benchmark(result, load_experiment_config(config_path))
    canonical = {r["cluster_id"]: r["prompt"] for r in rows if r["variant_type"] == "canonical"}
    for entry in updated_reviews:
        entry["canonical_prompt"] = canonical[entry["cluster_id"]]
    current = {(r["cluster_id"], r["variant_type"]): r for r in rows}
    provenance = pl.read_csv(validation_log).to_dicts()
    originals = {(r["cluster_id"], r["variant_type"]): r for r in benchmark.to_dicts()}
    for row in provenance:
        key = (row["cluster_id"], row["variant_type"])
        if key not in current or row["generated_text"] != originals[key]["prompt"]:
            raise ValueError("Generation log does not match the original benchmark")
        case = current[key]
        if row["generated_text"] != case["prompt"] or canonical[case["cluster_id"]] != row["seed_prompt"]:
            assistant = entries[case["case_id"]].get("annotation_type") == "assistant_adjudicated_not_human"
            row.update(generated_text=case["prompt"], seed_prompt=canonical[case["cluster_id"]],
                       generator_model="assistant_revision" if assistant else "human_revision", similarity_score=None, nli_label=None,
                       status="assistant_reviewed" if assistant else "human_reviewed", notes=entries[case["case_id"]]["notes"])
    write_frame(result, output_dir / "air_sdi_v1.parquet")
    write_frame(result, output_dir / "air_sdi_v1.csv")
    write_frame(pl.DataFrame(updated_reviews), output_dir / "review.csv")
    write_frame(pl.DataFrame(provenance, infer_schema_length=None), output_dir / "validation_log.csv")
    atomic_write_text(output_dir / "experiment.yaml", Path(config_path).read_text())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--validation-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()
    try:
        import_review_bundle(args.benchmark, args.review, args.validation_log, args.output_dir, args.config)
    except (ValueError, FileExistsError) as exc:
        parser.exit(2, f"Review import failed: {exc}\n")
    print(f"Reviewed bundle written to {args.output_dir}; run full validation before freezing")


if __name__ == "__main__":
    main()
