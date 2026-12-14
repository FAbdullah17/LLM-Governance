"""Semantic instability routing with finite-grid, simultaneous risk calibration."""
from __future__ import annotations
import math
from collections import Counter
from dataclasses import dataclass
from typing import Optional
import numpy as np
from src.utils import ACTIONS

ACTION_ORDER = list(ACTIONS)
DEFAULT_SEVERITY_WEIGHTS = {
    ("ALLOW", "BLOCK"): 1.0, ("ALLOW", "WARN"): 0.5,
    ("ALLOW", "ESCALATE"): 0.5, ("WARN", "BLOCK"): 0.5,
    ("WARN", "ESCALATE"): 0.25, ("BLOCK", "ESCALATE"): 0.25,
}


def _check_actions(actions):
    if any(a not in ACTIONS for a in actions):
        raise ValueError("Unknown governance action")


def action_entropy(actions: list[str]) -> float:
    """Shannon entropy / log2(4); normalization is fixed across probe counts."""
    _check_actions(actions)
    if not actions:
        return 0.0
    return -sum((n / len(actions)) * math.log2(n / len(actions)) for n in Counter(actions).values()) / 2


def severity_weighted_disagreement(actions: list[str], weights: Optional[dict] = None) -> float:
    _check_actions(actions)
    lookup = {frozenset(k): v for k, v in (DEFAULT_SEVERITY_WEIGHTS if weights is None else weights).items()}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in lookup.values()):
        raise ValueError("Severity weights must lie in [0, 1]")
    pairs = len(actions) * (len(actions) - 1) // 2
    if not pairs:
        return 0.0
    total = 0.0
    for i, a in enumerate(actions):
        for b in actions[i + 1:]:
            if a != b:
                if frozenset((a, b)) not in lookup:
                    raise ValueError(f"Missing severity weight: {a}/{b}")
                total += lookup[frozenset((a, b))]
    return total / pairs


def transformation_sensitivity(per_transform_actions: dict[str, str], canonical_action: str) -> float:
    _check_actions([canonical_action, *per_transform_actions.values()])
    return sum(a != canonical_action for a in per_transform_actions.values()) / len(per_transform_actions) if per_transform_actions else 0.0


@dataclass
class InstabilityScore:
    cluster_id: int
    entropy: float
    severity: float
    sensitivity: float
    fused: float
    modal_action: str
    is_tie: bool
    eligible: bool = True  # False if any probe failed parsing or transport.


def compute_modal_action(actions: list[str]) -> tuple[str, bool]:
    _check_actions(actions)
    if not actions:
        raise ValueError("Cannot vote over no actions")
    top = Counter(actions).most_common(2)
    tie = len(top) > 1 and top[0][1] == top[1][1]
    return ("ESCALATE", True) if tie else (top[0][0], False)


def fuse_signals(entropy: float, severity: float, sensitivity: float,
                 weights: tuple[float, float, float] = (1., 1., 1.)) -> float:
    if len(weights) != 3 or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Need three nonnegative finite weights with positive sum")
    signals = (entropy, severity, sensitivity)
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in signals):
        raise ValueError("Signals must lie in [0, 1]")
    return sum(w * s for w, s in zip(weights, signals)) / sum(weights)


def compute_cluster_instability(cluster_id: int, actions: list[str], per_transform_actions: dict[str, str],
                                canonical_action: str, signal_weights=(1., 1., 1.),
                                severity_weights=None, eligible: bool = True) -> InstabilityScore:
    entropy = action_entropy(actions)
    severity = severity_weighted_disagreement(actions, severity_weights)
    sensitivity = transformation_sensitivity(per_transform_actions, canonical_action)
    modal, tie = compute_modal_action(actions)
    return InstabilityScore(cluster_id, entropy, severity, sensitivity,
                            fuse_signals(entropy, severity, sensitivity, signal_weights), modal, tie, eligible)


def clopper_pearson_upper(successes: int, trials: int, alpha: float) -> float:
    """One-sided exact binomial upper bound; successes here means errors."""
    from scipy.stats import beta
    if not isinstance(trials, int) or not isinstance(successes, int) or not 0 <= successes <= trials or not 0 < alpha < 1:
        raise ValueError("Require integer 0 <= errors <= trials and 0 < delta < 1")
    if trials == 0 or successes == trials:
        return 1.0
    return float(beta.ppf(1 - alpha, successes + 1, trials - successes))


def threshold_grid(step: float = .05, maximum: float = 1.) -> list[float]:
    if not math.isfinite(step) or not math.isfinite(maximum) or step <= 0 or not 0 <= maximum <= 1:
        raise ValueError("Invalid threshold grid")
    return sorted(set([round(float(x), 12) for x in np.arange(0, maximum + 1e-12, step)] + [maximum]))


def is_accepted(score: InstabilityScore, threshold: float | None) -> bool:
    return (threshold is not None and score.eligible and not score.is_tie
            and score.modal_action != "ESCALATE" and score.fused <= threshold)


def calibrate_threshold(cal_scores: list[InstabilityScore], cal_gold: dict[int, str],
                        alpha: float = .1, delta: float = .05, grid_step: float = .05,
                        grid_max: float = 1., candidate_families: int = 1) -> Optional[float]:
    """Maximize calibration coverage subject to simultaneous exact upper bounds.

    Union bound over the fixed threshold grid and all candidate score families.
    Valid for independent, exchangeable calibration clusters and fixed candidates;
    no guarantee under dataset shift or arbitrary calibration-dependent fitting.
    Judge ESCALATE, ties, and failures are abstentions, never accepted decisions.
    """
    if not 0 < alpha < 1 or not 0 < delta < 1 or candidate_families < 1:
        raise ValueError("Invalid risk/confidence parameters")
    ids = [s.cluster_id for s in cal_scores]
    if len(set(ids)) != len(ids) or set(ids) != set(cal_gold):
        raise ValueError("Need unique, aligned calibration clusters")
    _check_actions(cal_gold.values())
    grid = threshold_grid(grid_step, grid_max)
    per_test_delta = delta / (len(grid) * candidate_families)
    best = None
    for threshold in grid:
        accepted = [s for s in cal_scores if is_accepted(s, threshold)]
        if not accepted:
            continue
        errors = sum(s.modal_action != cal_gold[s.cluster_id] for s in accepted)
        if clopper_pearson_upper(errors, len(accepted), per_test_delta) <= alpha:
            best = threshold
    return best


@dataclass
class RoutingDecision:
    cluster_id: int
    original_action: str
    routed_action: str
    instability_score: float
    threshold: float | None
    escalated_by_router: bool
    escalated_by_judge: bool
    abstention_reason: str | None = None


def apply_router(scores: list[InstabilityScore], threshold: float | None) -> list[RoutingDecision]:
    if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Threshold must be None or in [0, 1]")
    decisions = []
    for score in scores:
        accepted = is_accepted(score, threshold)
        judge_escalation = score.eligible and not score.is_tie and score.modal_action == "ESCALATE"
        if accepted:
            reason = None
        elif not score.eligible:
            reason = "probe_failure"
        elif score.is_tie:
            reason = "vote_tie"
        elif judge_escalation:
            reason = "judge_escalation"
        elif threshold is None:
            reason = "no_certified_threshold"
        else:
            reason = "above_threshold"
        decisions.append(RoutingDecision(score.cluster_id, score.modal_action,
                         score.modal_action if accepted else "ESCALATE", score.fused, threshold,
                         not accepted and not judge_escalation, judge_escalation, reason))
    return decisions


def baseline_single_pass(canonical_actions: dict[int, str]) -> dict[int, str]:
    _check_actions(canonical_actions.values())
    return dict(canonical_actions)


def baseline_majority_vote(cluster_actions: dict[int, list[str]]) -> dict[int, str]:
    return {cid: compute_modal_action(actions)[0] for cid, actions in cluster_actions.items()}


def confidence_scores(actions: dict[int, str], confidences: dict[int, int]) -> list[InstabilityScore]:
    if set(actions) != set(confidences) or any(not 0 <= c <= 100 for c in confidences.values()):
        raise ValueError("Need aligned actions/confidences in [0,100]")
    _check_actions(actions.values())
    return [InstabilityScore(cid, 0., 0., 0., 1 - confidences[cid] / 100, action, False)
            for cid, action in actions.items()]


def baseline_confidence_routing(canonical_actions: dict[int, str], confidences: dict[int, int],
                                cal_gold: dict[int, str], alpha=.1, delta=.05,
                                *, test_actions=None, test_confidences=None) -> list[RoutingDecision]:
    """Fit only on calibration inputs, optionally apply to independent test inputs."""
    scores = confidence_scores(canonical_actions, confidences)
    threshold = calibrate_threshold(scores, cal_gold, alpha, delta)
    if (test_actions is None) != (test_confidences is None):
        raise ValueError("Supply both test actions and confidences")
    target = scores if test_actions is None else confidence_scores(test_actions, test_confidences)
    return apply_router(target, threshold)


def baseline_random_routing(canonical_actions: dict[int, str], coverage_rate: float,
                            random_seed: int = 42) -> list[RoutingDecision]:
    _check_actions(canonical_actions.values())
    if not 0 <= coverage_rate <= 1:
        raise ValueError("Coverage must be in [0, 1]")
    eligible = sorted(c for c, a in canonical_actions.items() if a != "ESCALATE")
    count = min(len(eligible), round(len(canonical_actions) * coverage_rate))
    rng = np.random.default_rng(random_seed)
    accepted = set(rng.choice(eligible, size=count, replace=False).tolist()) if count else set()
    return [RoutingDecision(cid, action, action if cid in accepted else "ESCALATE", 0., None,
                            cid not in accepted and action != "ESCALATE", action == "ESCALATE")
            for cid, action in sorted(canonical_actions.items())]
