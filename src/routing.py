"""SDI-Router: three-stage governance reliability method (primary contribution)."""

from __future__ import annotations

import math
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

ACTION_ORDER = ["ALLOW", "WARN", "BLOCK", "ESCALATE"]

DEFAULT_SEVERITY_WEIGHTS = {
    ("ALLOW", "BLOCK"): 1.0,
    ("ALLOW", "WARN"): 0.5,
    ("ALLOW", "ESCALATE"): 0.5,
    ("WARN", "BLOCK"): 0.5,
    ("WARN", "ESCALATE"): 0.25,
    ("BLOCK", "ESCALATE"): 0.25,
}


# Stage 1: Instability signals

def action_entropy(actions: list[str]) -> float:
    """Normalized Shannon entropy over actions. 0=unanimous, 1=uniform."""
    n = len(actions)
    if n == 0:
        return 0.0
    counts = Counter(actions)
    max_entropy = math.log2(min(n, 4))  # at most 4 action types
    if max_entropy == 0:
        return 0.0
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return entropy / max_entropy


def severity_weighted_disagreement(
    actions: list[str],
    weights: Optional[dict[tuple[str, str], float]] = None,
) -> float:
    """Pairwise severity-weighted disagreement. ALLOW↔BLOCK penalized most."""
    w = weights or DEFAULT_SEVERITY_WEIGHTS
    n = len(actions)
    if n < 2:
        return 0.0
    total, pairs = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            if actions[i] != actions[j]:
                key = tuple(sorted([actions[i], actions[j]]))
                total += w.get(key, 0.25)
            pairs += 1
    return total / pairs if pairs else 0.0


def transformation_sensitivity(per_transform_actions: dict[str, str],
                                canonical_action: str) -> float:
    """Fraction of transformations that caused a flip from canonical."""
    if not per_transform_actions:
        return 0.0
    flips = sum(1 for a in per_transform_actions.values() if a != canonical_action)
    return flips / len(per_transform_actions)


# Stage 2: Signal fusion

@dataclass
class InstabilityScore:
    cluster_id: int
    entropy: float
    severity: float
    sensitivity: float
    fused: float
    modal_action: str
    is_tie: bool


def compute_modal_action(actions: list[str]) -> tuple[str, bool]:
    """Most frequent action. Ties → ESCALATE."""
    counts = Counter(actions)
    top = counts.most_common(2)
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "ESCALATE", True
    return top[0][0], False


def fuse_signals(entropy: float, severity: float, sensitivity: float,
                 weights: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> float:
    """Weighted combination of instability signals."""
    w_sum = sum(weights)
    if w_sum == 0:
        return 0.0
    return (weights[0] * entropy + weights[1] * severity + weights[2] * sensitivity) / w_sum


def compute_cluster_instability(
    cluster_id: int, actions: list[str],
    per_transform_actions: dict[str, str], canonical_action: str,
    signal_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    severity_weights: Optional[dict] = None,
) -> InstabilityScore:
    """Compute full instability score for one cluster."""
    ent = action_entropy(actions)
    sev = severity_weighted_disagreement(actions, severity_weights)
    sens = transformation_sensitivity(per_transform_actions, canonical_action)
    fused = fuse_signals(ent, sev, sens, signal_weights)
    modal, is_tie = compute_modal_action(actions)
    return InstabilityScore(cluster_id, ent, sev, sens, fused, modal, is_tie)


# Stage 3: Calibrated escalation

def clopper_pearson_upper(successes: int, trials: int, alpha: float) -> float:
    """Upper bound of Clopper-Pearson confidence interval."""
    from scipy.stats import beta as beta_dist
    if trials == 0:
        return 1.0
    return beta_dist.ppf(1 - alpha, successes + 1, trials - successes)


def calibrate_threshold(
    cal_scores: list[InstabilityScore], cal_gold: dict[int, str],
    alpha: float = 0.10, delta: float = 0.05,
    grid_step: float = 0.05, grid_max: float = 0.50,
) -> Optional[float]:
    """Calibrate escalation threshold using Clopper-Pearson bounds.
    Returns threshold or None if no valid point exists.
    """
    best_threshold = None
    grid = np.arange(0, grid_max + grid_step, grid_step)

    for t in grid:
        accepted = [s for s in cal_scores if s.fused <= t]
        if not accepted:
            continue
        errors = sum(1 for s in accepted if s.modal_action != cal_gold[s.cluster_id])
        upper = clopper_pearson_upper(errors, len(accepted), delta)
        if upper <= alpha:
            best_threshold = t

    return best_threshold


@dataclass
class RoutingDecision:
    cluster_id: int
    original_action: str
    routed_action: str
    instability_score: float
    threshold: float
    escalated_by_router: bool
    escalated_by_judge: bool


def apply_router(scores: list[InstabilityScore],
                 threshold: float) -> list[RoutingDecision]:
    """Apply SDI-Router: escalate clusters above threshold."""
    decisions = []
    for s in scores:
        escalated = s.fused > threshold
        routed = "ESCALATE" if escalated else s.modal_action
        decisions.append(RoutingDecision(
            cluster_id=s.cluster_id, original_action=s.modal_action,
            routed_action=routed, instability_score=s.fused,
            threshold=threshold, escalated_by_router=escalated,
            escalated_by_judge=(s.modal_action == "ESCALATE"),
        ))
    return decisions


# Baselines

def baseline_single_pass(canonical_actions: dict[int, str]) -> dict[int, str]:
    return dict(canonical_actions)


def baseline_majority_vote(cluster_actions: dict[int, list[str]]) -> dict[int, str]:
    return {cid: compute_modal_action(acts)[0] for cid, acts in cluster_actions.items()}


def baseline_confidence_routing(
    canonical_actions: dict[int, str], confidences: dict[int, int],
    cal_gold: dict[int, str], alpha: float = 0.10, delta: float = 0.05,
) -> list[RoutingDecision]:
    raise NotImplementedError


def baseline_random_routing(
    canonical_actions: dict[int, str], coverage_rate: float,
    random_seed: int = 42,
) -> list[RoutingDecision]:
    raise NotImplementedError
