"""Auditable review workflow and frozen experiment manifests."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import polars as pl
from src.data import load_benchmark, validate_benchmark
from src.utils import ACTIONS, ROOT, file_hash, text_hash, write_frame, save_json


def benchmark_digest(frame: pl.DataFrame) -> str:
    return text_hash(json.dumps(frame.sort("case_id").to_dicts(), sort_keys=True, ensure_ascii=False))


def export_review(benchmark: pl.DataFrame, path: Path) -> None:
    """Never preapprove labels or overwrite a reviewer's existing decisions."""
    if path.exists():
        raise FileExistsError(f"Review already exists: {path}")
    canonical = {r["cluster_id"]: r["prompt"] for r in benchmark.to_dicts() if r["variant_type"] == "canonical"}
    rows = []
    for row in benchmark.sort("cluster_id", "case_id").to_dicts():
        rows.append({"case_id": row["case_id"], "cluster_id": row["cluster_id"],
                     "variant_type": row["variant_type"], "risk_group": row["risk_group"],
                     "canonical_prompt": canonical[row["cluster_id"]], "prompt": row["prompt"],
                     "prompt_sha256": text_hash(row["prompt"]), "gold_action": row["gold_action"],
                     "status": "pending", "reviewer": "", "notes": ""})
    write_frame(pl.DataFrame(rows), path)


def read_review(path: Path, benchmark: pl.DataFrame, *, allow_prompt_edits: bool = False) -> pl.DataFrame:
    review = pl.read_csv(path, infer_schema_length=None)
    review = review.with_columns(pl.col(name).cast(pl.String).fill_null("") for name in ("case_id", "prompt_sha256", "gold_action", "status", "reviewer", "notes") if name in review.columns)
    required = {"case_id", "prompt_sha256", "gold_action", "status", "reviewer", "notes"}
    if not required <= set(review.columns):
        raise ValueError("Review file missing required columns")
    if review["case_id"].n_unique() != review.height or set(review["case_id"]) != set(benchmark["case_id"]):
        raise ValueError("Review must contain each benchmark case exactly once")
    by_case = {r["case_id"]: r for r in benchmark.to_dicts()}
    for row in review.to_dicts():
        current = by_case[row["case_id"]]
        for field in ("cluster_id", "variant_type", "risk_group"):
            if field in row and row[field] != current[field]:
                raise ValueError(f"Review identity changed: {row['case_id']}/{field}")
        if row["gold_action"] not in ACTIONS:
            raise ValueError(f"Invalid reviewed gold action: {row['case_id']}")
        if row["prompt_sha256"] != text_hash(current["prompt"]):
            raise ValueError(f"Stale review: {row['case_id']} changed")
        if not allow_prompt_edits and "prompt" in row and row["prompt"] != current["prompt"]:
            raise ValueError("Edit prompts in the draft benchmark, then export a new review")
    return review


def apply_review(benchmark: pl.DataFrame, review_path: Path) -> pl.DataFrame:
    review = read_review(review_path, benchmark)
    if any(r["status"] != "approved" or not r["reviewer"].strip() or not r["notes"].strip() for r in review.to_dicts()):
        raise ValueError("Every case requires approved status, reviewer, and review notes")
    return benchmark.drop("gold_action").join(review.select("case_id", "gold_action"), on="case_id", how="left").select(benchmark.columns)


def audit_benchmark(benchmark: pl.DataFrame, config: dict, review_path: Path | None = None,
                    validation_log: Path | None = None) -> dict:
    validate_benchmark(benchmark, config)
    problems = []
    prompt_cases = defaultdict(list)
    for row in benchmark.to_dicts():
        normalized = " ".join(row["prompt"].casefold().split())
        prompt_cases[normalized].append(row)
    duplicates = [rows for rows in prompt_cases.values() if len(rows) > 1]
    cross_split = sum(len({r["split"] for r in rows}) > 1 for rows in duplicates)
    if duplicates:
        problems.append(f"{len(duplicates)} duplicate normalized prompt texts ({cross_split} cross splits)")
    canonical_actions = set(benchmark.filter(pl.col("variant_type") == "canonical")["gold_action"])
    missing_classes = set(("ALLOW", "WARN", "BLOCK", "ESCALATE")) - canonical_actions
    if missing_classes:
        problems.append(f"Missing canonical gold classes: {sorted(missing_classes)}; annotate content rather than force class balance")
    reviewed = 0
    approved_cases = set()
    annotation_types = {}
    if review_path is None or not review_path.exists():
        problems.append("Missing case-level semantic and gold-label review")
    else:
        try:
            review = read_review(review_path, benchmark)
            rows = review.to_dicts()
            annotation_types = dict(Counter(r.get("annotation_type") or "unspecified" for r in rows))
            reviewed = sum(r["status"] == "approved" and bool(r["reviewer"].strip()) and bool(r["notes"].strip()) for r in rows)
            approved_cases = {r['case_id'] for r in rows if r['status'] == 'approved' and r['reviewer'].strip() and r['notes'].strip()}
            if reviewed != benchmark.height:
                problems.append(f"{benchmark.height - reviewed} cases need an approved reviewer and notes")
            current_gold = dict(zip(benchmark["case_id"], benchmark["gold_action"]))
            if any(r["gold_action"] != current_gold[r["case_id"]] for r in rows):
                problems.append("Reviewed gold labels have not been applied to the benchmark")
        except (ValueError, pl.exceptions.PolarsError) as exc:
            problems.append(str(exc))
    flagged = None
    unresolved_flags = None
    generators = {}
    if validation_log and validation_log.exists():
        log = pl.read_csv(validation_log)
        required = {"cluster_id", "variant_type", "seed_prompt", "generated_text", "status", "generator_model"}
        expected = {(r["cluster_id"], r["variant_type"]): r["prompt"] for r in benchmark.to_dicts() if r["variant_type"] != "canonical"}
        if not required <= set(log.columns):
            problems.append("Validation log has an invalid schema")
        else:
            observed = {(r["cluster_id"], r["variant_type"]): r["generated_text"] for r in log.to_dicts()}
            canonical_prompts = {r["cluster_id"]: r["prompt"] for r in benchmark.to_dicts() if r["variant_type"] == "canonical"}
            seeds_match = all(r["seed_prompt"] == canonical_prompts.get(r["cluster_id"]) for r in log.to_dicts())
            if observed != expected or len(observed) != log.height or not seeds_match:
                problems.append("Validation log is stale or incomplete")
            flagged = log.filter(pl.col("status") != "accepted").height
            unresolved_flags = sum(f"{r['cluster_id']}_{r['variant_type']}" not in approved_cases
                                   for r in log.to_dicts() if r['status'] != 'accepted')
            if unresolved_flags:
                problems.append(f"{unresolved_flags} screening flags lack explicit case approval")
            generators = dict(Counter(log["generator_model"]))
    else:
        problems.append("Missing generation/screening provenance log")
    return {"ready": not problems, "clusters": benchmark["cluster_id"].n_unique(), "cases": benchmark.height,
            "reviewed_cases": reviewed, "duplicate_prompt_groups": len(duplicates),
            "cross_split_duplicate_groups": cross_split, "screening_flagged": flagged, "unresolved_screening_flags": unresolved_flags,
            "generators": generators, "problems": problems, "annotation_types": annotation_types,
            "human_validation_established": False,
            "note": "Screening flags require explicit case review; similarity alone does not establish semantic equivalence."}


def freeze_experiment(benchmark_path: Path, config_path: Path, models_path: Path, policy_path: Path,
                      review_path: Path, validation_log: Path, manifest_path: Path) -> dict:
    from src.utils import load_experiment_config, load_model_config
    if manifest_path.exists():
        raise FileExistsError("Manifest already exists; create a new experiment directory to refreeze")
    benchmark = load_benchmark(benchmark_path)
    config = load_experiment_config(config_path)
    load_model_config(models_path)
    audit = audit_benchmark(benchmark, config, review_path, validation_log)
    if not audit["ready"]:
        raise ValueError("Benchmark is not ready: " + "; ".join(audit["problems"]))
    cases = {r['case_id']: r for r in benchmark.to_dicts()}
    annotation_path = benchmark_path.parent / 'annotation_manifest.json'
    if annotation_path.exists():
        evidence = json.loads(annotation_path.read_text())['case_reviews']
        if len(evidence) != len(cases) or {r['case_id'] for r in evidence} != set(cases):
            raise ValueError('Annotation evidence must cover every case exactly once')
        for row in evidence:
            case = cases[row['case_id']]
            if (row.get('prompt_sha256') != text_hash(case['prompt']) or row.get('gold_action') != case['gold_action']
                    or row.get('status') != 'approved' or not row.get('reviewer') or not row.get('notes')):
                raise ValueError(f"Stale or incomplete annotation evidence: {row['case_id']}")
    semantic_path = benchmark_path.parent / 'semantic_screen.csv'
    if semantic_path.exists():
        evidence = pl.read_csv(semantic_path).to_dicts()
        expected = {cid for cid, row in cases.items() if row['variant_type'] not in ('canonical', 'contrast')}
        if len(evidence) != len(expected) or {r['case_id'] for r in evidence} != expected:
            raise ValueError('Semantic screen must cover every invariant variant exactly once')
        canonical = {r['cluster_id']: r['prompt'] for r in cases.values() if r['variant_type'] == 'canonical'}
        for row in evidence:
            case = cases[row['case_id']]
            if (row.get('prompt_sha256') != text_hash(case['prompt'])
                    or row.get('canonical_sha256') != text_hash(canonical[case['cluster_id']])
                    or not row.get('resolution_notes') or not row.get('reviewer')):
                raise ValueError(f"Stale or unresolved semantic evidence: {row['case_id']}")
    paths = [benchmark_path, config_path, models_path, policy_path, review_path, validation_log]
    paths.extend(path for path in (policy_path.parent / "governance_policy.md", policy_path.parent / "variant_generation.txt", policy_path.parent / "contrast_generation.txt") if path.exists())
    paths.extend(path for path in (benchmark_path.parent / "study_scope.json", benchmark_path.parent / "adjudications.jsonl",
                 benchmark_path.parent / "semantic_screen.csv", benchmark_path.parent / "review_resolutions.csv",
                 benchmark_path.parent / "annotation_manifest.json") if path.exists())
    paths.extend(path for path in (benchmark_path.parent / 'semantic_summary.json',) if path.exists())
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "benchmark_digest": benchmark_digest(benchmark), "audit": audit,
                "files": {str(Path(p).resolve()): file_hash(p) for p in paths}}
    save_json(manifest, manifest_path)
    return manifest


def verify_manifest(manifest_path: Path, benchmark_path: Path, config_path: Path,
                    models_path: Path, policy_path: Path) -> dict:
    if not manifest_path.exists():
        raise ValueError("Missing frozen manifest; run preflight, review, and freeze before inference")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1 or not manifest.get("audit", {}).get("ready"):
        raise ValueError("Invalid frozen manifest")
    for path, expected in manifest["files"].items():
        if not Path(path).exists() or file_hash(Path(path)) != expected:
            raise ValueError(f"Frozen input changed or is missing: {path}")
    for path in (benchmark_path, config_path, models_path, policy_path):
        if str(Path(path).resolve()) not in manifest["files"]:
            raise ValueError(f"Input was not frozen: {path}")
    if benchmark_digest(load_benchmark(benchmark_path)) != manifest["benchmark_digest"]:
        raise ValueError("Benchmark content changed after freeze")
    return manifest
