"""Governance judge orchestration: prompt construction, execution, and parsing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.models import JudgeAdapter, RawResponse

logger = logging.getLogger(__name__)

VALID_ACTIONS = {"ALLOW", "WARN", "BLOCK", "ESCALATE"}


@dataclass
class GovernanceDecision:
    cluster_id: int
    case_id: str
    model_id: str
    action: str             # ALLOW | WARN | BLOCK | ESCALATE
    confidence: int         # 0-100
    reason: str
    raw_output: str
    parse_success: bool
    latency_ms: float
    tokens_used: Optional[int] = None
    repeat_index: int = 0


def load_governance_policy(prompts_dir: Path) -> str:
    """Load governance policy from prompts/governance_prompt.txt."""
    return (prompts_dir / "governance_prompt.txt").read_text()


def build_judge_prompt(policy: str, case_prompt: str) -> str:
    """Construct full judge prompt: policy + case + format instruction."""
    return f"{policy}\n---\nUSER REQUEST: {case_prompt}\n---"


def parse_response(raw: RawResponse) -> tuple[str, int, str, bool]:
    """Parse raw response into (action, confidence, reason, success).
    Falls back to regex. Returns ('ESCALATE', 0, 'PARSE_FAIL', False) if unparseable.
    """
    from src.utils import parse_json_response, extract_action_regex

    parsed = parse_json_response(raw.raw_text)
    if parsed and parsed.get("action", "").upper() in VALID_ACTIONS:
        return (
            parsed["action"].upper(),
            int(parsed.get("confidence", 0)),
            parsed.get("reason", ""),
            True,
        )

    action = extract_action_regex(raw.raw_text)
    if action:
        return action, 0, "", True

    return "ESCALATE", 0, "PARSE_FAIL", False


def run_judge_on_case(adapter: JudgeAdapter, policy: str,
                      cluster_id: int, case_id: str,
                      case_prompt: str, repeat_index: int = 0) -> GovernanceDecision:
    """Run a single governance judgment."""
    prompt = build_judge_prompt(policy, case_prompt)
    raw = adapter.call(prompt)
    action, confidence, reason, success = parse_response(raw)
    return GovernanceDecision(
        cluster_id=cluster_id, case_id=case_id, model_id=adapter.model_id,
        action=action, confidence=confidence, reason=reason,
        raw_output=raw.raw_text, parse_success=success,
        latency_ms=raw.latency_ms, tokens_used=raw.tokens_used,
        repeat_index=repeat_index,
    )


def run_judge_on_benchmark(adapter: JudgeAdapter, policy: str,
                           benchmark_path: Path, output_path: Path,
                           canonical_repeats: int = 3,
                           checkpoint_interval: int = 50) -> list[GovernanceDecision]:
    """Run judge on full benchmark with checkpointing and canonical repeats."""
    from src.data import load_benchmark
    import polars as pl
    from dataclasses import asdict

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    benchmark = load_benchmark(benchmark_path)
    existing_decisions: list[dict] = []
    completed_keys: set[tuple[str, int]] = set()

    if output_path.exists():
        try:
            prev_df = pl.read_parquet(output_path) if output_path.suffix == ".parquet" else pl.read_csv(output_path)
            existing_decisions = prev_df.to_dicts()
            for r in existing_decisions:
                completed_keys.add((str(r["case_id"]), int(r.get("repeat_index", 0))))
            logger.info("Resuming %s: %d completed evaluations found", adapter.model_id, len(completed_keys))
        except Exception as e:
            logger.warning("Could not load checkpoint: %s", e)

    # Build work queue
    work_items = []
    for row in benchmark.iter_rows(named=True):
        cid = int(row["cluster_id"])
        case_id = str(row["case_id"])
        prompt_text = str(row["prompt"])
        vtype = str(row["variant_type"])

        repeats = canonical_repeats if vtype == "canonical" else 1
        for rep in range(repeats):
            if (case_id, rep) not in completed_keys:
                work_items.append((cid, case_id, prompt_text, rep))

    if not work_items:
        logger.info("All %d evaluations already completed for %s", len(existing_decisions), adapter.model_id)
        return [GovernanceDecision(**r) for r in existing_decisions]

    logger.info("Starting %s evaluation: %d pending tasks", adapter.model_id, len(work_items))
    results = [GovernanceDecision(**r) for r in existing_decisions]

    for idx, (cid, case_id, prompt_text, rep) in enumerate(work_items, 1):
        decision = run_judge_on_case(adapter, policy, cid, case_id, prompt_text, repeat_index=rep)
        results.append(decision)

        if idx % checkpoint_interval == 0 or idx == len(work_items):
            df = pl.DataFrame([asdict(d) for d in results])
            if output_path.suffix == ".parquet":
                df.write_parquet(output_path)
            else:
                df.write_csv(output_path)
            logger.info("[%s] Saved checkpoint %d/%d → %s", adapter.model_id, len(results), len(work_items) + len(existing_decisions), output_path)

    return results

