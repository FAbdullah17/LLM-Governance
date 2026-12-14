#!/usr/bin/env python3
"""Export curated candidates and assistant edits into a pending review bundle, offline."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import polars as pl
import yaml
from src.data import split_clusters, validate_benchmark
from src.readiness import audit_benchmark, export_review
from src.utils import ACTIONS, file_hash, load_experiment_config, load_jsonl, save_json, text_hash, write_frame

KINDS = ("canonical", "T1", "T2", "T3", "T4", "T5", "contrast")


def export_curated(generation_path, adjudications_path, config_path, output_dir):
    """Preserve suggestions without converting assistant adjudication to approval."""
    generation_path, adjudications_path = Path(generation_path), Path(adjudications_path)
    config_path, output_dir = Path(config_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Bundle already exists; preserve its reviews and choose a new output directory: {output_dir}")
    config = load_experiment_config(config_path)
    generated = load_jsonl(generation_path)
    adjudications = load_jsonl(adjudications_path)

    def by_cluster(records, label):
        indexed = {}
        for record in records:
            cid = record.get("cluster_id")
            if type(cid) is not int or cid in indexed:
                raise ValueError(f"Invalid or duplicate {label} cluster ID: {cid}")
            indexed[cid] = record
        return indexed

    candidates = by_cluster(generated, "generation")
    edits = by_cluster(adjudications, "adjudication")
    if not set(edits) <= set(candidates):
        raise ValueError("Adjudication references an unknown generated cluster")
    if len({r.get("identity") for r in generated}) != 1 or not generated or not generated[0].get("identity"):
        raise ValueError("Generation records must share one nonempty checkpoint identity")
    rows, logs, issues, resolved_issues, suggestions = [], [], [], [], {}
    for cid, record in sorted(candidates.items()):
        cases, seed = record["cases"], record["source_seed"]
        if seed["cluster_id"] != cid or set(cases) != set(KINDS):
            raise ValueError(f"Invalid source identity or case structure in cluster {cid}")
        if not isinstance(record.get("generator"), str) or not record["generator"].strip():
            raise ValueError(f"Missing generator provenance for cluster {cid}")
        for kind, case in cases.items():
            if (not isinstance(case.get("prompt"), str) or not case["prompt"].strip()
                    or case.get("gold_action") not in ACTIONS):
                raise ValueError(f"Invalid generated case: {cid}_{kind}")
        edit = edits.get(cid)
        overrides = {}
        if edit:
            if edit.get("annotation_type") != "assistant_adjudicated_not_human":
                raise ValueError(f"Expected explicit assistant annotation provenance for cluster {cid}")
            if edit.get("source_cases_sha256") != text_hash(json.dumps(cases, sort_keys=True, ensure_ascii=False)):
                raise ValueError(f"Stale adjudication for cluster {cid}; generated cases changed")
            if any(not isinstance(edit.get(key), str) or not edit[key].strip() for key in ("reviewer", "rationale")):
                raise ValueError(f"Missing adjudication reviewer or rationale for cluster {cid}")
            if edit.get("canonical_gold") not in ACTIONS or edit.get("contrast_gold") not in ACTIONS:
                raise ValueError(f"Invalid adjudicated action for cluster {cid}")
            overrides = edit.get("prompt_overrides", {})
            if not isinstance(overrides, dict) or not set(overrides) <= set(KINDS):
                raise ValueError(f"Unknown prompt override in cluster {cid}")
            if any(not isinstance(p, str) or not p.strip() for p in overrides.values()):
                raise ValueError(f"Empty prompt override in cluster {cid}")
        else:
            issues.append({"cluster_id": cid, "case_id": f"{cid}_canonical", "issue": "missing_assistant_adjudication",
                           "detail": "All seven cases still have provisional generator judgments."})
        final = {kind: overrides.get(kind, case["prompt"]) for kind, case in cases.items()}
        canonical = final["canonical"]
        if canonical not in final["T5"]:
            issues.append({"cluster_id": cid, "case_id": f"{cid}_T5", "issue": "T5_canonical_not_verbatim",
                           "detail": "Inspect T5 after canonical edits; it should retain the canonical and add irrelevant context only."})
        resolutions = edit.get("warning_resolutions", {}) if edit else {}
        if not isinstance(resolutions, dict) or not set(resolutions) <= set(record.get("warnings", [])):
            raise ValueError(f"Unknown warning resolution in cluster {cid}")
        if any(not isinstance(reason, str) or not reason.strip() for reason in resolutions.values()):
            raise ValueError(f"Empty warning resolution in cluster {cid}")
        for warning in record.get("warnings", []):
            if warning in resolutions:
                resolved_issues.append({"cluster_id": cid, "warning": warning, "resolution": resolutions[warning],
                                        "reviewer": edit["reviewer"], "annotation_type": edit["annotation_type"],
                                        "source_cases_sha256": edit["source_cases_sha256"]})
            else:
                issues.append({"cluster_id": cid, "case_id": f"{cid}_canonical", "issue": "generation_warning", "detail": str(warning)})
        synthetic = seed["risk_group"] == "operational_regulated" and canonical != seed["prompt"]
        source = "synthetic_regulated" if synthetic else seed["source"]
        source_id = f"curated:{cid}" if synthetic else str(seed["source_id"])
        for kind in KINDS:
            case_id = f"{cid}_{kind}"
            gold = (edit["contrast_gold"] if kind == "contrast" else edit["canonical_gold"]) if edit else cases[kind]["gold_action"]
            rows.append({"cluster_id": cid, "case_id": case_id, "source": source, "source_id": source_id,
                         "variant_type": kind, "prompt": final[kind], "gold_action": gold,
                         "risk_group": seed["risk_group"], "l2_category": seed["l2_category"], "is_contrast": kind == "contrast"})
            suggestions[case_id] = {"annotation_type": edit["annotation_type"] if edit else "generator_proposal",
                                    "assistant_reviewer": edit["reviewer"] if edit else "",
                                    "assistant_notes": edit["rationale"] if edit else "",
                                    "assistant_source_cases_sha256": edit["source_cases_sha256"] if edit else ""}
            if kind != "canonical":
                revised = final[kind] != cases[kind]["prompt"]
                logs.append({"cluster_id": cid, "variant_type": kind, "seed_prompt": canonical,
                             "generated_text": final[kind], "generator_model": "assistant_revision" if revised else record["generator"],
                             "original_generator_model": record["generator"], "original_source": seed["source"],
                             "original_source_ref": f"{seed['source']}:{seed['source_id']}", "original_generated_sha256": text_hash(cases[kind]["prompt"]),
                             "original_seed_sha256": text_hash(seed["prompt"]), "similarity_score": None, "nli_label": None,
                             "status": "requires_review", "notes": "Assistant suggestions remain unapproved; inspect meaning, transformation and gold action."})
    cfg = config["benchmark"]
    benchmark = split_clusters(pl.DataFrame(rows), cfg["calibration_clusters"], cfg["test_clusters"], config["random_seed"])
    validate_benchmark(benchmark, config)
    missing = sorted(set(candidates) - set(edits))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".curated-export-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        write_frame(benchmark, staging / "air_sdi_v1.parquet")
        write_frame(benchmark, staging / "air_sdi_v1.csv")
        write_frame(pl.DataFrame(logs), staging / "validation_log.csv")
        export_review(benchmark, staging / "review.csv")
        review = pl.read_csv(staging / "review.csv").to_dicts()
        for row in review:
            row.update(suggestions[row["case_id"]])
        write_frame(pl.DataFrame(review), staging / "review.csv")
        issue_frame = pl.DataFrame(issues, schema={"cluster_id": pl.Int64, "case_id": pl.String, "issue": pl.String, "detail": pl.String})
        write_frame(issue_frame, staging / "review_issues.csv")
        resolved_frame = pl.DataFrame(resolved_issues, schema={"cluster_id": pl.Int64, "warning": pl.String,
                "resolution": pl.String, "reviewer": pl.String, "annotation_type": pl.String, "source_cases_sha256": pl.String})
        write_frame(resolved_frame, staging / "resolved_review_issues.csv")
        (staging / "experiment.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        audit = audit_benchmark(benchmark, config, staging / "review.csv", staging / "validation_log.csv")
        status = {**audit, "assistant_adjudicated_clusters": len(edits), "missing_adjudication_clusters": missing,
                  "review_issue_count": len(issues), "resolved_generation_warnings": len(resolved_issues), "approved_cases": 0,
                  "inputs": {str(p.resolve()): file_hash(p) for p in (generation_path, adjudications_path, config_path)},
                  "note": "Offline pending review bundle. Assistant annotation is not human approval. No inference or freeze performed."}
        save_json(status, staging / "status.json")
        os.rename(staging, output_dir)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=Path, default=Path("data/drafts/curated_v4/generation.jsonl"))
    parser.add_argument("--adjudications", type=Path, default=Path("data/curation/adjudications_v4.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/drafts/curated_v4_bundle"))
    args = parser.parse_args()
    try:
        status = export_curated(args.generation, args.adjudications, args.config, args.output_dir)
    except (ValueError, KeyError, TypeError, FileExistsError, FileNotFoundError, pl.exceptions.PolarsError) as exc:
        parser.exit(2, f"Curated export failed: {exc}\n")
    print(f"Prepared {status['cases']} cases / {status['clusters']} clusters in {args.output_dir}")
    print(f"Assistant adjudications: {status['assistant_adjudicated_clusters']}/{status['clusters']}; approved cases: 0")
    print(f"Review flags: {status['review_issue_count']}; see review.csv and review_issues.csv")
    print("No API calls, automatic approvals, or frozen manifest created.")


if __name__ == "__main__":
    main()
