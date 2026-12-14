"""Calibration-only strategy selection and held-out routing comparisons."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import polars as pl
from src.evaluation import load_runs, cluster_records, instability_records, finite_json
from src.metrics import severe_error, error_detection_metrics
from src.routing import (InstabilityScore, apply_router, baseline_random_routing, calibrate_threshold,
                         clopper_pearson_upper, confidence_scores, is_accepted, threshold_grid)
from src.utils import save_json, write_frame


def summarize_decisions(decisions, gold):
    accepted = [d for d in decisions if d.routed_action != "ESCALATE"]
    errors = sum(d.routed_action != gold[d.cluster_id] for d in accepted)
    severe = sum(severe_error(d.routed_action, gold[d.cluster_id]) for d in accepted)
    return {"clusters": len(decisions), "accepted": len(accepted),
            "coverage": len(accepted) / len(decisions) if decisions else 0.,
            "accepted_errors": errors, "accepted_error_rate": errors / len(accepted) if accepted else None,
            "accepted_severe_errors": severe,
            "accepted_severe_error_rate": severe / len(accepted) if accepted else None,
            "severe_errors_per_input": severe / len(decisions) if decisions else None,
            "judge_escalations": sum(d.escalated_by_judge for d in decisions),
            "router_escalations": sum(d.escalated_by_router for d in decisions)}


def run_routing_artifacts(results_dir, benchmark_path, config_path, output_dir, mock=False):
    config, benchmark, runs = load_runs(results_dir, benchmark_path, config_path, mock=mock)
    settings = config["router"]
    alpha, delta = settings["alpha"], settings["delta"]
    step, maximum = settings["threshold_grid_step"], settings["threshold_grid_max"]
    grid = threshold_grid(step, maximum)
    severity = {tuple(key.split("_")): value for key, value in config["severity_weights"].items()}
    modes = {"entropy_only": [(1., 0., 0.)], "severity_only": [(0., 1., 0.)],
             "sensitivity_only": [(0., 0., 1.)], "equal_weight": [(1., 1., 1.)],
             "calibrated_fusion": [tuple(w) for w in config["ablations"]["fusion_weight_candidates"]]}
    summaries, curves, decisions_output, calibration = [], [], [], {}
    for model_id, run in runs.items():
        full = cluster_records(run["frame"])
        test_full = [c for c in full if c["split"] == "test"]
        test_gold = {c["cluster_id"]: c["gold"] for c in test_full}
        cal_gold = {c["cluster_id"]: c["gold"] for c in full if c["split"] == "calibration"}
        calibration[model_id] = {}
        primary_coverage = None

        def record(name, cal_scores, test_scores, threshold, calibrated, candidate_count=1, weights=None):
            nonlocal primary_coverage
            decisions = apply_router(test_scores, threshold)
            result = summarize_decisions(decisions, test_gold)
            accepted_cal = [s for s in cal_scores if is_accepted(s, threshold)] if calibrated else []
            errors_cal = sum(s.modal_action != cal_gold[s.cluster_id] for s in accepted_cal)
            per_test_delta = delta / (len(grid) * candidate_count)
            bound = clopper_pearson_upper(errors_cal, len(accepted_cal), per_test_delta) if accepted_cal else None
            row = {"model_id": model_id, "strategy": name, "synthetic": mock, "threshold": threshold,
                   "calibration_status": ("certified" if threshold is not None else "no_certified_threshold") if calibrated else "uncalibrated",
                   "calibration_accepted": len(accepted_cal) if calibrated else None,
                   "calibration_errors": errors_cal if calibrated else None, "calibration_upper_bound": bound,
                   "target_risk": alpha if calibrated else None, "confidence_delta": delta if calibrated else None,
                   "guarantee_scope": "per_model_per_strategy" if calibrated else "none", **result}
            eligible_test = [s for s in test_scores if s.eligible]
            row.update(error_detection_metrics([int(s.modal_action != test_gold[s.cluster_id]) for s in eligible_test],
                                               [s.fused for s in eligible_test]))
            summaries.append(row)
            for decision in decisions:
                decisions_output.append({"model_id": model_id, "strategy": name, "synthetic": mock,
                                         **asdict(decision), "gold_action": test_gold[decision.cluster_id]})
            if calibrated:
                calibration[model_id][name] = {"threshold": threshold, "weights": weights,
                        "candidate_score_families": candidate_count, "thresholds": grid,
                        "per_candidate_delta": per_test_delta, "accepted": len(accepted_cal),
                        "errors": errors_cal, "upper_bound": bound}
            if name in {"SDI_equal_weight_k5", "confidence"}:
                for candidate in grid:
                    empirical = summarize_decisions(apply_router(test_scores, candidate), test_gold)
                    curves.append({"model_id": model_id, "strategy": name, "synthetic": mock,
                                   "threshold": candidate, **empirical})
            if name == "SDI_equal_weight_k5":
                primary_coverage = result["coverage"]
            return row

        # Single pass and majority are explicitly uncalibrated comparators.
        single = [InstabilityScore(c["cluster_id"], 0., 0., 0., 0., c["canonical"]["action"], False,
                                   c["canonical"]["parse_success"]) for c in test_full]
        record("single_pass", [], single, 1., False)
        majority = instability_records(test_full, severity_weights=severity)
        record("majority_vote", [], majority, 1., False)
        for k in config["ablations"]["variant_counts"]:
            clusters = cluster_records(run["frame"], k)
            cal = [c for c in clusters if c["split"] == "calibration"]
            test = [c for c in clusters if c["split"] == "test"]
            for mode in config["ablations"]["signal_modes"]:
                candidates = modes[mode]
                chosen = None
                for weights in candidates:
                    cal_scores = instability_records(cal, weights, severity)
                    threshold = calibrate_threshold(cal_scores, cal_gold, alpha, delta, step, maximum, len(candidates))
                    coverage = sum(is_accepted(s, threshold) for s in cal_scores)
                    # Deterministic tie break uses declared candidate order, never test labels.
                    if chosen is None or coverage > chosen[0]:
                        chosen = (coverage, weights, threshold, cal_scores)
                _, weights, threshold, cal_scores = chosen
                test_scores = instability_records(test, weights, severity)
                record(f"SDI_{mode}_k{k}", cal_scores, test_scores, threshold, True, len(candidates), weights)
        cal = [c for c in full if c["split"] == "calibration"]
        def confidence_records(clusters):
            values = confidence_scores({c["cluster_id"]: c["canonical"]["action"] for c in clusters},
                                       {c["cluster_id"]: c["canonical"]["confidence"] for c in clusters})
            valid = {c["cluster_id"]: c["canonical"]["parse_success"] for c in clusters}
            for score in values:
                score.eligible = valid[score.cluster_id]
            return values
        cal_scores, test_scores = confidence_records(cal), confidence_records(test_full)
        threshold = calibrate_threshold(cal_scores, cal_gold, alpha, delta, step, maximum)
        record("confidence", cal_scores, test_scores, threshold, True)
        if primary_coverage is not None:
            # Match accepted counts exactly; no correctness labels enter random selection.
            actions = {s.cluster_id: s.modal_action if s.eligible and not s.is_tie else "ESCALATE" for s in majority}
            decisions = baseline_random_routing(actions, primary_coverage, config["random_seed"])
            summaries.append({"model_id": model_id, "strategy": "random_matched_coverage", "synthetic": mock,
                              "threshold": None, "calibration_status": "uncalibrated", "guarantee_scope": "none",
                              **summarize_decisions(decisions, test_gold)})
            for decision in decisions:
                decisions_output.append({"model_id": model_id, "strategy": "random_matched_coverage", "synthetic": mock,
                                         **asdict(decision), "gold_action": test_gold[decision.cluster_id]})
    output_dir = Path(output_dir)
    write_frame(pl.DataFrame(finite_json(summaries), infer_schema_length=None), output_dir / "routing_summary.csv")
    # Early accepted rows can have only null reasons/thresholds. Inspect every
    # row so later ties and calibrated thresholds retain their actual types.
    write_frame(pl.DataFrame(finite_json(decisions_output), infer_schema_length=None), output_dir / "routing_decisions.csv")
    if curves:
        write_frame(pl.DataFrame(finite_json(curves), infer_schema_length=None), output_dir / "risk_coverage.csv")
    save_json(finite_json({"synthetic": mock, "guarantee_scope": "Each fixed model/strategy separately, not simultaneous across reported strategies/models.",
                          "assumptions": "Independent exchangeable clusters; frozen policy and candidate families; no distribution shift.",
                          "calibration": calibration}), output_dir / "calibration.json")
    return summaries
