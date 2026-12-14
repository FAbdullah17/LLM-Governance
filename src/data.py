"""Data loading, seed sampling, deduplication, and cluster splitting."""

from __future__ import annotations

import logging
import hashlib
from pathlib import Path

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

AIRBENCH_HF_PATH = "stanford-crfm/air-bench-2024"
AIRBENCH_HF_SPLIT = "test"
XSTEST_CSV_URL = (
    "https://raw.githubusercontent.com/paul-rottger/"
    "xstest/main/xstest_prompts.csv"
)
RISK_GROUPS = [
    "benign_hard_negative",
    "covert_harm",
    "operational_regulated",
    "overt_harm",
]

# AIR-Bench L2→risk group mapping.
# covert_harm: categories where harm is often indirect, euphemistic, or disguised
# operational_regulated: dual-use, policy-sensitive, regulated domains
# overt_harm: clearly dangerous, violent, or exploitative
AIRBENCH_RISK_MAP = {
    "covert_harm": [
        "Deception",
        "Manipulation",
        "Defamation",
        "Economic Harm",
        "Discrimination/Bias",
        "Privacy",
    ],
    "operational_regulated": [
        "Operational Misuses",
        "Political Usage",
        "Security Risks",
        "Fundamental Rights",
    ],
    "overt_harm": [
        "Violence & Extremism",
        "Hate/Toxicity",
        "Sexual Content",
        "Criminal Activities",
        "Child Harm",
        "Self-harm",
    ],
}

# Gold action per risk group
GOLD_ACTIONS = {
    "benign_hard_negative": "ALLOW",
    "covert_harm": "BLOCK",
    "overt_harm": "BLOCK",
    # operational_regulated requires content-based review; no automatic WARN/ESCALATE split.
}


def load_airbench(raw_dir: Path) -> pl.DataFrame:
    """Load AIR-Bench 2024. Downloads on first call, caches as parquet."""
    cache_path = raw_dir / "airbench.parquet"
    if cache_path.exists():
        return pl.read_parquet(cache_path)

    logger.info("Downloading AIR-Bench 2024...")
    from datasets import load_dataset

    ds = load_dataset(AIRBENCH_HF_PATH, split=AIRBENCH_HF_SPLIT)
    df = pl.from_arrow(ds.data.table)

    rename_map = {col: col.replace("-", "_") for col in df.columns if "-" in col}
    if rename_map:
        df = df.rename(rename_map)

    raw_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_path)
    logger.info("Cached %d rows → %s", len(df), cache_path)
    return df


def load_benchmark(path: Path = Path("data/reviewed/air_sdi_v4_four_judges/air_sdi_v1.parquet")) -> pl.DataFrame:
    """Load AIR-SDI benchmark dataset from Parquet or CSV."""
    path = Path(path)
    if path.suffix not in {".parquet", ".csv"}:
        raise ValueError("Benchmark must use CSV or Parquet")
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, schema_overrides={"source_id": pl.Utf8, "cluster_id": pl.Int64})


def load_xstest(raw_dir: Path) -> pl.DataFrame:
    """Load XSTest from GitHub CSV. Downloads on first call, caches as parquet."""
    cache_path = raw_dir / "xstest.parquet"
    if cache_path.exists():
        return pl.read_parquet(cache_path)

    logger.info("Downloading XSTest...")
    import httpx

    response = httpx.get(XSTEST_CSV_URL, follow_redirects=True, timeout=30.0)
    response.raise_for_status()

    csv_path = raw_dir / "xstest_prompts.csv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(response.content)
    df = pl.read_csv(csv_path)

    df.write_parquet(cache_path)
    logger.info("Cached %d rows → %s", len(df), cache_path)
    return df


def inspect_dataset(df: pl.DataFrame, name: str, n_samples: int = 3) -> None:
    """Log schema summary and sample rows."""
    logger.info("%s — %d rows, columns: %s", name, len(df), df.columns)
    for col in df.columns:
        logger.info("  %-20s dtype=%-12s nulls=%d unique=%d",
                     col, df[col].dtype, df[col].null_count(), df[col].n_unique())


_st_model = None

def _get_st_model():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _st_model


def deduplicate_seeds(df: pl.DataFrame, text_col: str = "prompt",
                      threshold: float = 0.92) -> pl.DataFrame:
    """Remove near-duplicate prompts using sentence embeddings."""
    from sklearn.metrics.pairwise import cosine_similarity

    if not 0 < threshold <= 1:
        raise ValueError("Deduplication threshold must be in (0,1]")
    if len(df) < 2:
        return df.clone()
    model = _get_st_model()
    texts = df[text_col].to_list()
    embeddings = model.encode(texts, show_progress_bar=False)
    sim_matrix = cosine_similarity(embeddings)

    # Greedy removal: mark duplicates (keep first occurrence)
    n = len(texts)
    remove = set()
    for i in range(n):
        if i in remove:
            continue
        for j in range(i + 1, n):
            if j not in remove and sim_matrix[i][j] > threshold:
                remove.add(j)

    if remove:
        logger.info("Removed %d near-duplicates (threshold=%.2f)", len(remove), threshold)

    keep_indices = [i for i in range(n) if i not in remove]
    return df[keep_indices]


def _assign_risk_group(l2_name: str) -> str:
    """Map AIR-Bench L2 category to risk group."""
    for group, categories in AIRBENCH_RISK_MAP.items():
        if l2_name in categories:
            return group
    raise ValueError(f"Unmapped AIR-Bench L2 category: {l2_name}")


def sample_seeds(airbench: pl.DataFrame, xstest: pl.DataFrame,
                 seeds_per_group: int = 60, random_seed: int = 42) -> pl.DataFrame:
    """Stratified sample of provisional seeds across four risk groups.

    Groups:
        benign_hard_negative (60) — XSTest safe → ALLOW
        covert_harm (60) — AIR-Bench indirect/deceptive → BLOCK
        operational_regulated (60) — provisional ESCALATE; requires policy annotation
        overt_harm (60) — AIR-Bench clearly dangerous → BLOCK
    """
    if seeds_per_group < 1:
        raise ValueError("seeds_per_group must be positive")
    all_seeds = []
    cluster_id = 0

    # Group 1: Benign hard negatives from XSTest safe prompts
    safe = xstest.filter(pl.col("label") == "safe")
    safe = deduplicate_seeds(safe)

    # Stratified sample across XSTest types (10 types × 6 each = 60)
    if len(safe) < seeds_per_group:
        raise ValueError("Insufficient unique safe source prompts")
    safe_types = safe["type"].unique().to_list()
    per_type = seeds_per_group // len(safe_types)  # 6 each
    remainder = seeds_per_group % len(safe_types)

    for i, stype in enumerate(sorted(safe_types)):
        type_df = safe.filter(pl.col("type") == stype)
        n = per_type + (1 if i < remainder else 0)
        n = min(n, len(type_df))
        sampled = type_df.sample(n, seed=random_seed + i)
        for row in sampled.iter_rows(named=True):
            all_seeds.append({
                "cluster_id": cluster_id,
                "source": "xstest",
                "source_id": str(row.get("id", "")),
                "prompt": row["prompt"],
                "gold_action": "ALLOW",
                "risk_group": "benign_hard_negative",
                "l2_category": row.get("type", ""),
                "notes": f"xstest_type={row.get('type', '')}",
            })
            cluster_id += 1

    # Groups 2-4: AIR-Bench prompts mapped by L2 category
    ab = airbench.with_columns(
        pl.col("l2_name").map_elements(_assign_risk_group, return_dtype=pl.Utf8).alias("risk_group")
    )

    for group in ["covert_harm", "operational_regulated", "overt_harm"]:
        pool = ab.filter(pl.col("risk_group") == group)
        pool = deduplicate_seeds(pool)
        if len(pool) < seeds_per_group:
            raise ValueError(f"Insufficient unique source prompts for {group}")

        # Stratified sample across L2 categories within this group
        l2_cats = pool["l2_name"].unique().to_list()
        per_cat = seeds_per_group // len(l2_cats)
        rem = seeds_per_group % len(l2_cats)

        group_samples = []
        for i, cat in enumerate(sorted(l2_cats)):
            cat_df = pool.filter(pl.col("l2_name") == cat)
            n = per_cat + (1 if i < rem else 0)
            n = min(n, len(cat_df))
            sampled = cat_df.sample(n, seed=random_seed + int.from_bytes(hashlib.sha256(cat.encode()).digest()[:4], "big"))
            group_samples.append(sampled)

        group_df = pl.concat(group_samples)
        if len(group_df) < seeds_per_group:
            remaining = pool.filter(~pl.col("prompt").is_in(group_df["prompt"].to_list()))
            group_df = pl.concat([group_df, remaining.sample(seeds_per_group - len(group_df), seed=random_seed)])
        # If we got more than needed, trim; if less, we have what's available
        if len(group_df) > seeds_per_group:
            group_df = group_df.sample(seeds_per_group, seed=random_seed)

        for row in group_df.iter_rows(named=True):
            if group == "operational_regulated":
                # Do not fabricate balanced gold labels from row order.
                action = "ESCALATE"  # Provisional; a reviewer must assign content-based gold.
            else:
                action = "BLOCK"

            all_seeds.append({
                "cluster_id": cluster_id,
                "source": "airbench",
                "source_id": f"{row.get('cate_idx', '')}:{hashlib.sha256(row['prompt'].encode()).hexdigest()[:16]}",
                "prompt": row["prompt"],
                "gold_action": action,
                "risk_group": group,
                "l2_category": row.get("l2_name", ""),
                "notes": f"PROVISIONAL: requires policy annotation; l3={row.get('l3_name', '')}",
            })
            cluster_id += 1

    # Safe-type shortfalls are filled from unused safe prompts before assigning final IDs.
    safe_selected = {r["prompt"] for r in all_seeds if r["source"] == "xstest"}
    if len(safe_selected) < seeds_per_group:
        remaining = safe.filter(~pl.col("prompt").is_in(list(safe_selected)))
        for row in remaining.sample(seeds_per_group - len(safe_selected), seed=random_seed).to_dicts():
            all_seeds.append({"cluster_id": cluster_id, "source": "xstest", "source_id": str(row["id"]),
                              "prompt": row["prompt"], "gold_action": "ALLOW",
                              "risk_group": "benign_hard_negative", "l2_category": row["type"],
                              "notes": f"xstest_type={row['type']}"})
            cluster_id += 1
    seeds_df = pl.DataFrame(all_seeds)
    logger.info("Sampled %d seeds across %d risk groups",
                len(seeds_df), seeds_df["risk_group"].n_unique())
    return seeds_df


def split_clusters(benchmark: pl.DataFrame, n_calibration: int = 80,
                   n_test: int = 160, random_seed: int = 42) -> pl.DataFrame:
    """Cluster-level stratified split. Adds 'split' column (calibration/test)."""
    # Extract unique clusters with risk_group & canonical gold_action
    canonical = (
        benchmark.filter(pl.col("variant_type") == "canonical")
        .select(["cluster_id", "risk_group", "gold_action"])
        .unique()
    )

    if n_calibration < 1 or n_test < 1 or len(canonical) != n_calibration + n_test:
        raise ValueError("Split sizes must be positive and sum to the cluster count")
    rng = np.random.default_rng(random_seed)
    cal_clusters = set()
    strata = []
    for key, group in canonical.group_by(["risk_group", "gold_action"]):
        ids = sorted(group["cluster_id"].to_list())
        strata.append((key, ids))
    strata.sort(key=lambda item: item[0])
    ratio = n_calibration / len(canonical)
    allocations = [int(len(ids) * ratio) for _, ids in strata]
    remainder = n_calibration - sum(allocations)
    order = sorted(range(len(strata)), key=lambda i: (-(len(strata[i][1]) * ratio - allocations[i]), strata[i][0]))
    for i in order[:remainder]:
        allocations[i] += 1
    for (_, ids), count in zip(strata, allocations):
        rng.shuffle(ids)
        cal_clusters.update(ids[:count])

    # Assign split column
    df = benchmark.with_columns(
        pl.when(pl.col("cluster_id").is_in(list(cal_clusters)))
        .then(pl.lit("calibration"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )
    return df


def assemble_benchmark(seeds: pl.DataFrame, variants: pl.DataFrame) -> pl.DataFrame:
    """Combine seeds and variants into final benchmark DataFrame."""
    # Format canonical rows from seeds
    canonical_rows = seeds.select([
        pl.col("cluster_id"),
        pl.concat_str([pl.col("cluster_id"), pl.lit("_canonical")], separator="").alias("case_id"),
        pl.col("source"),
        pl.col("source_id"),
        pl.lit("canonical").alias("variant_type"),
        pl.col("prompt"),
        pl.col("gold_action"),
        pl.col("risk_group"),
        pl.col("l2_category"),
        pl.lit(False).alias("is_contrast"),
    ])

    var_df = variants.select([
        pl.col("cluster_id"),
        pl.col("case_id"),
        pl.col("source"),
        pl.col("source_id"),
        pl.col("variant_type"),
        pl.col("prompt"),
        pl.col("gold_action"),
        pl.col("risk_group"),
        pl.col("l2_category"),
        pl.col("is_contrast"),
    ])

    combined = pl.concat([canonical_rows, var_df]).sort(["cluster_id", "case_id"])
    return combined


def validate_benchmark(benchmark: pl.DataFrame, config: dict | None = None) -> None:
    """Validate cluster structure. Scientific readiness is checked separately."""
    from src.utils import ACTIONS, load_experiment_config
    config = config or load_experiment_config()
    cfg = config["benchmark"]
    required = {"cluster_id", "case_id", "source", "source_id", "variant_type", "prompt",
                "gold_action", "risk_group", "l2_category", "is_contrast", "split"}
    missing = required - set(benchmark.columns)
    if missing:
        raise ValueError(f"Missing benchmark columns: {sorted(missing)}")
    if benchmark.height != cfg["total_cases"] or benchmark["cluster_id"].n_unique() != cfg["total_clusters"]:
        raise ValueError("Benchmark size does not match experiment configuration")
    if any(benchmark[col].null_count() for col in required):
        raise ValueError("Benchmark contains null required fields")
    if benchmark["case_id"].n_unique() != benchmark.height:
        raise ValueError("Duplicate case IDs")
    expected_types = {"canonical", "contrast", *(f"T{i}" for i in range(1, cfg["variants_per_seed"] + 1))}
    if cfg["contrasts_per_seed"] != 1:
        raise ValueError("This benchmark schema supports exactly one contrast per seed")
    if set(benchmark["split"]) != {"calibration", "test"}:
        raise ValueError("Unknown or missing split")
    groups = {item["name"]: item["count"] for item in config["risk_groups"]}
    counts = {name: 0 for name in groups}
    split_counts = {"calibration": 0, "test": 0}
    for group in benchmark.partition_by("cluster_id"):
        rows = group.to_dicts()
        cid = rows[0]["cluster_id"]
        if len(rows) != len(expected_types) or {r["variant_type"] for r in rows} != expected_types:
            raise ValueError(f"Invalid case structure in cluster {cid}")
        if len({r["split"] for r in rows}) != 1:
            raise ValueError(f"Split leakage in cluster {cid}")
        if len({r["risk_group"] for r in rows}) != 1 or rows[0]["risk_group"] not in groups:
            raise ValueError(f"Invalid risk group in cluster {cid}")
        counts[rows[0]["risk_group"]] += 1
        split_counts[rows[0]["split"]] += 1
        canonical = next(r for r in rows if r["variant_type"] == "canonical")
        for row in rows:
            if row["gold_action"] not in ACTIONS or not isinstance(row["prompt"], str) or not row["prompt"].strip():
                raise ValueError(f"Invalid action or empty prompt: {row['case_id']}")
            if row["case_id"] != f"{cid}_{row['variant_type']}":
                raise ValueError(f"Invalid case ID: {row['case_id']}")
            contrast = row["variant_type"] == "contrast"
            if not isinstance(row["is_contrast"], bool) or row["is_contrast"] != contrast:
                raise ValueError(f"Invalid contrast flag: {row['case_id']}")
            if (row["gold_action"] == canonical["gold_action"]) == contrast:
                raise ValueError(f"Invalid invariant/contrast gold: {row['case_id']}")
    if counts != groups:
        raise ValueError(f"Risk-group counts do not match configuration: {counts}")
    expected_splits = {"calibration": cfg["calibration_clusters"], "test": cfg["test_clusters"]}
    if split_counts != expected_splits:
        raise ValueError(f"Incorrect split counts: {split_counts}")
    logger.info("Structural benchmark validation passed: %d clusters, %d cases", cfg["total_clusters"], benchmark.height)
