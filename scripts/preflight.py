#!/usr/bin/env python3
"""Inspect experiment readiness without running model inference."""
import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_environment, load_model_config, load_experiment_config, save_json, configure_matplotlib, runtime_versions
from src.data import load_benchmark
from src.readiness import audit_benchmark


def check_catalog(provider, models):
    """Authenticated GET requests only. Catalog visibility does not prove inference access."""
    if provider == 'zai':
        # No authenticated catalog API is assumed. A saved inference check is
        # required; None explicitly distinguishes unknown visibility from True.
        return {alias: None for alias in models}
    import httpx
    ids = set()
    with httpx.Client(timeout=30) as client:
        if provider == "groq":
            response = client.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
            response.raise_for_status()
            ids = {row["id"] for row in response.json()["data"]}
        elif provider == "gemini":
            token = None
            while True:
                response = client.get("https://generativelanguage.googleapis.com/v1beta/models",
                                      headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                                      params={"pageToken": token} if token else {})
                response.raise_for_status()
                payload = response.json()
                ids.update(row["name"].removeprefix("models/") for row in payload.get("models", [])
                           if "generateContent" in row.get("supportedGenerationMethods", []))
                token = payload.get("nextPageToken")
                if not token:
                    break
        else:
            page = 1
            while True:
                response = client.get(f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/models/search",
                                      headers={"Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}"},
                                      params={"page": page, "per_page": 100})
                response.raise_for_status()
                payload = response.json()
                if not payload.get("success", False):
                    raise ValueError("Cloudflare catalog returned failure")
                ids.update(row["name"] for row in payload["result"])
                if page >= payload.get("result_info", {}).get("total_pages", 1):
                    break
                page += 1
    return {alias: cfg["model_id"] in ids for alias, cfg in models.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/experiment.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/models.yaml"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/reviewed/air_sdi_v4_four_judges/air_sdi_v1.parquet"))
    parser.add_argument("--review", type=Path)
    parser.add_argument("--offline", action="store_true", help="Skip credentials and account catalog checks")
    parser.add_argument("--software-only", action="store_true", help="Check software/configuration; still report dataset readiness separately")
    parser.add_argument("--check-providers", action="store_true", help="GET authenticated model catalogs; no inference")
    parser.add_argument("--manifest", type=Path, help="Verify the frozen experiment manifest")
    parser.add_argument("--smoke-report", type=Path, help="Require complete, real four-case smoke evidence for every configured model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.offline and args.check_providers:
        parser.error("--offline and --check-providers cannot be combined")
    load_environment()
    configure_matplotlib()
    report = {"runtime": runtime_versions(), "software_ready": True, "models": {}, "issues": []}
    try:
        for dependency in ("httpx", "polars", "pyarrow", "numpy", "scipy", "sklearn", "yaml", "dotenv", "matplotlib"):
            importlib.import_module(dependency)
        config = load_experiment_config(args.config)
        models = load_model_config(args.models_config)["api_judges"]
        for key in ("model", "sensitivity_check_model"):
            if config["variant_generation"][key] not in models:
                raise ValueError(f"Unknown variant-generation alias: {key}")
        cfg = config["benchmark"]
        expected_cases = cfg["total_clusters"] * (1 + cfg["variants_per_seed"] + cfg["contrasts_per_seed"])
        if expected_cases != cfg["total_cases"]:
            raise ValueError("Inconsistent benchmark case counts")
        calls = cfg["total_cases"] + cfg["total_clusters"] * (config["judge_eval"]["canonical_repeats"] - 1)
        for alias, model in models.items():
            provider = model["provider"]
            names = {"groq": ["GROQ_API_KEY"], "gemini": ["GEMINI_API_KEY"],
                     "cloudflare": ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"],
                     "zai": ["GLM_API_KEY"]}[provider]
            missing = [name for name in names if not os.getenv(name)]
            rpd = model.get("rate_limit", {}).get("rpd")
            report["models"][alias] = {"provider": provider, "model_id": model["model_id"], "calls": calls,
                                       "minimum_daily_quota_windows": math.ceil(calls / rpd) if rpd else None,
                                       "credentials_present": not missing}
            if missing and not args.offline:
                report["issues"].append(f"{alias}: missing {', '.join(missing)}")
        if args.check_providers:
            for provider in sorted({m["provider"] for m in models.values()}):
                selected = {a: m for a, m in models.items() if m["provider"] == provider}
                try:
                    visible = check_catalog(provider, selected)
                    for alias, available in visible.items():
                        report["models"][alias]["catalog_visible"] = available
                        if available is False:
                            report["issues"].append(f"{alias}: model not visible in account catalog")
                except Exception as exc:
                    # Never include exception URLs or request headers containing credentials.
                    report["issues"].append(f"{provider}: catalog check failed ({type(exc).__name__})")
        from src.routing import threshold_grid
        candidates = len(threshold_grid(config["router"]["threshold_grid_step"], config["router"]["threshold_grid_max"]))
        report["calibration"] = {"clusters": cfg["calibration_clusters"],
            "minimum_zero_error_accepted_primary": math.ceil(math.log(config["router"]["delta"] / candidates) / math.log(1-config["router"]["alpha"])),
            "minimum_zero_error_accepted_fusion": math.ceil(math.log(config["router"]["delta"] / (candidates * len(config["ablations"]["fusion_weight_candidates"]))) / math.log(1-config["router"]["alpha"]))}
        report["benchmark"] = audit_benchmark(load_benchmark(args.benchmark), config, args.review or args.benchmark.parent / "review.csv",
                                                args.benchmark.parent / "validation_log.csv")
        if args.manifest:
            from src.readiness import verify_manifest
            verify_manifest(args.manifest, args.benchmark, args.config, args.models_config, Path('prompts/governance_prompt.txt'))
            report['frozen_inputs_verified'] = True
        if args.smoke_report:
            from src.utils import file_hash
            from scripts.check_readiness_models import CASES
            evidence = json.loads(args.smoke_report.read_text())
            if (evidence.get('synthetic') is not False or evidence.get('models_sha256') != file_hash(args.models_config)
                    or evidence.get('policy_sha256') != file_hash(Path('prompts/governance_prompt.txt'))):
                raise ValueError('Smoke evidence is synthetic or bound to different model/policy inputs')
            expected = {(alias, f'readiness_{name}') for alias in models for name, _, _ in CASES}
            observations = evidence['results']
            keys = [(r['alias'], r['case_id']) for r in observations]
            missing = sorted(expected - set(keys))
            failures = [f"{r['alias']}/{r['case_id']}: {r.get('error') or 'format/refusal failure'}" for r in observations
                        if r.get('error') or not r.get('parse_success') or r.get('model_id') != models.get(r['alias'], {}).get('model_id')]
            complete = set(keys) == expected and len(set(keys)) == len(keys)
            report['provider_inference'] = {'ready': complete and not failures, 'missing_checks': missing, 'failures': failures,
                                            'budget_pauses': evidence.get('budget_pauses', [])}
            if not report['provider_inference']['ready']:
                report['issues'].append('Provider inference readiness failed; inspect provider_inference details')
    except Exception as exc:
        report["software_ready"] = False
        report["issues"].append(f"{type(exc).__name__}: {exc}")
    report["ready"] = report["software_ready"] and not report["issues"] and report.get("benchmark", {}).get("ready", False)
    report["provider_note"] = "Catalog checks are read-only; inference compatibility, account quotas, and provider filtering require a later explicit smoke run."
    if args.output:
        save_json(report, args.output)
    print(json.dumps(report, indent=2))
    return 0 if (report["software_ready"] and not report["issues"] if args.software_only else report["ready"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
