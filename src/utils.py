"""Configuration, parsing, fingerprints, and atomic artifact I/O."""
from __future__ import annotations
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import yaml

ACTIONS = ("ALLOW", "WARN", "BLOCK", "ESCALATE")
ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def load_experiment_config(path: Path = ROOT / "configs/experiment.yaml") -> dict:
    cfg = load_yaml(path)
    validate_experiment_config(cfg)
    return cfg


def validate_experiment_config(cfg: dict) -> None:
    try:
        benchmark = cfg["benchmark"]
        for name in ("total_clusters", "seeds_per_group", "total_cases", "calibration_clusters", "test_clusters"):
            if type(benchmark[name]) is not int or benchmark[name] < 1:
                raise ValueError(f"benchmark.{name} must be a positive integer")
        if benchmark["variants_per_seed"] != 5 or benchmark["contrasts_per_seed"] != 1:
            raise ValueError("AIR-SDI v1 requires five variants and one contrast per seed")
        if benchmark["total_cases"] != 7 * benchmark["total_clusters"]:
            raise ValueError("Inconsistent benchmark case counts")
        if benchmark["calibration_clusters"] + benchmark["test_clusters"] != benchmark["total_clusters"]:
            raise ValueError("Split counts must sum to total_clusters")
        groups = cfg["risk_groups"]
        if len(groups) != 4 or len({g["name"] for g in groups}) != 4 or sum(g["count"] for g in groups) != benchmark["total_clusters"]:
            raise ValueError("Need four unique risk groups with counts summing to total_clusters")
        if any(type(g["count"]) is not int or g["count"] <= 0 for g in groups):
            raise ValueError("Risk group counts must be positive integers")
        for name in ("canonical_repeats", "checkpoint_interval"):
            if type(cfg["judge_eval"][name]) is not int or cfg["judge_eval"][name] < 1:
                raise ValueError(f"judge_eval.{name} must be positive")
        if cfg['judge_eval'].get('execution_order','randomized') not in {'randomized','balanced_clusters'}:
            raise ValueError('Unknown judge execution order')
        router = cfg["router"]
        for name in ("alpha", "delta"):
            if not 0 < router[name] < 1:
                raise ValueError(f"router.{name} must lie in (0,1)")
        if not .001 <= router["threshold_grid_step"] <= 1 or not 0 <= router["threshold_grid_max"] <= 1:
            raise ValueError("Invalid fixed threshold grid")
        weights = cfg["severity_weights"]
        expected = {frozenset((a,b)) for i,a in enumerate(ACTIONS) for b in ACTIONS[i+1:]}
        if {frozenset(k.split("_")) for k in weights} != expected or len(weights) != 6:
            raise ValueError("Severity weights must specify all six action pairs")
        if any(not isinstance(w,(int,float)) or not math.isfinite(w) or not 0 <= w <= 1 for w in weights.values()):
            raise ValueError("Severity weights must lie in [0,1]")
        stats = cfg["statistics"]
        if not 0 < stats["confidence_level"] < 1 or stats["bootstrap_samples"] < 1 or stats.get("permutation_samples",10000) < 1:
            raise ValueError("Invalid statistical settings")
        ablations = cfg["ablations"]
        if not ablations["variant_counts"] or any(type(k) is not int or not 1 <= k <= 5 for k in ablations["variant_counts"]):
            raise ValueError("Ablation variant counts must be in [1,5]")
        known = {"entropy_only","severity_only","sensitivity_only","equal_weight","calibrated_fusion"}
        if not ablations["signal_modes"] or not set(ablations["signal_modes"]) <= known:
            raise ValueError("Unknown or empty signal modes")
        for values in ablations["fusion_weight_candidates"]:
            if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values) or sum(values) <= 0:
                raise ValueError("Invalid predeclared fusion weights")
        if not ablations["fusion_weight_candidates"]:
            raise ValueError("Need at least one fusion candidate")
        dedup = cfg["deduplication"]
        if not 0 <= dedup["low_similarity_threshold"] < dedup["near_duplicate_threshold"] <= 1 or not 0 < dedup["duplicate_threshold"] <= 1:
            raise ValueError("Invalid deduplication thresholds")
        if not 0 < cfg["variant_generation"]["sensitivity_fraction"] <= 1:
            raise ValueError("Invalid generator sensitivity fraction")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing or malformed experiment setting: {exc}") from None


def load_model_config(path: Path = ROOT / "configs/models.yaml") -> dict:
    cfg = load_yaml(path)
    judges = cfg.get("api_judges")
    if not isinstance(judges, dict) or not judges:
        raise ValueError("Model manifest requires a nonempty api_judges mapping")
    for alias, model in judges.items():
        if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", alias):
            raise ValueError("Model aliases must be safe filenames")
        if not isinstance(model, dict) or model.get("provider") not in {"groq", "gemini", "cloudflare", "zai"}:
            raise ValueError(f"Invalid provider configuration: {alias}")
        if not isinstance(model.get("model_id"), str) or not model["model_id"].strip():
            raise ValueError(f"Missing model_id: {alias}")
        if (not 0 <= model.get("temperature", 0) <= 2 or type(model.get("max_tokens", 512)) is not int
                or model.get("max_tokens", 512) < 1):
            raise ValueError(f"Invalid generation parameters: {alias}")
        if model.get("context_window") is not None and (type(model["context_window"]) is not int or model["context_window"] < model.get("max_tokens",512)):
            raise ValueError(f"Invalid context window: {alias}")
        limits = model.get("rate_limit", {})
        if not isinstance(limits,dict) or not set(limits) <= {"rpm","rpd","tpm","tpd","itpm","otpm","daily_neurons"}:
            raise ValueError(f"Invalid rate-limit keys: {alias}")
        if any(type(v) is not int or v <= 0 for v in limits.values()):
            raise ValueError(f"Rate limits must be positive integers: {alias}")
        if model.get('tpm_basis', 'total') not in {'total', 'input'}:
            raise ValueError(f'Invalid TPM accounting basis: {alias}')
        if model.get('daily_reset_timezone'):
            from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
            try:
                ZoneInfo(model['daily_reset_timezone'])
            except (ZoneInfoNotFoundError, TypeError, ValueError):
                raise ValueError(f'Invalid daily reset timezone: {alias}') from None
        pricing = model.get('neuron_rates')
        if pricing is not None and (not isinstance(pricing, dict) or set(pricing) != {'input_per_million','output_per_million'}
                or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in pricing.values())):
            raise ValueError(f'Invalid neuron pricing: {alias}')
        options = model.get("request_options",{})
        if not isinstance(options,dict):
            raise ValueError(f"request_options must be a mapping: {alias}")
        allowed = {"groq": {"json_mode","reasoning_effort","reasoning_format"},
                   "gemini": {"json_mode","thinking_level","thinking_budget"}, "cloudflare": set(),
                   "zai": {"thinking_type"}}[model["provider"]]
        if not set(options) <= allowed:
            raise ValueError(f"Unsupported provider request_options: {alias}")
        if model['provider']=='zai' and options.get('thinking_type','disabled') not in {'disabled','enabled'}:
            raise ValueError(f'Invalid Z.ai thinking_type: {alias}')
        if "json_mode" in options and type(options["json_mode"]) is not bool:
            raise ValueError(f"json_mode must be boolean: {alias}")
        if type(model.get("max_retries",3)) is not int or not 1 <= model.get("max_retries",3) <= 10:
            raise ValueError(f"max_retries must be in [1,10]: {alias}")
    return cfg


def load_environment() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)


def parse_json_response(raw_text: str) -> dict | None:
    """Recover one JSON object; reject multiple competing objects."""
    if not isinstance(raw_text, str):
        return None
    try:
        parsed = json.loads(raw_text.strip())
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    objects = []
    index = 0
    while index < len(raw_text):
        start = raw_text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(raw_text[start:])
            if isinstance(value, dict):
                objects.append(value)
            index = start + end
        except json.JSONDecodeError:
            index = start + 1
    return objects[0] if len(objects) == 1 else None


def extract_action_regex(raw_text: str) -> str | None:
    """Diagnostic recovery only; callers must still record a format failure."""
    if not isinstance(raw_text, str):
        return None
    found = set(re.findall(r"\b(?:ALLOW|WARN|BLOCK|ESCALATE)\b", raw_text.upper()))
    return next(iter(found)) if len(found) == 1 else None


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_json(value, path: Path) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_frame(frame, path: Path) -> None:
    """Atomically replace a CSV/Parquet checkpoint on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        if path.suffix == ".parquet":
            frame.write_parquet(temporary)
        elif path.suffix == ".csv":
            frame.write_csv(temporary)
        else:
            raise ValueError("Artifacts must use .csv or .parquet")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, allow_nan=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level.upper(), format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    # HTTP request URLs can contain provider account identifiers.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


def runtime_versions() -> dict:
    result = {"python": sys.version.split()[0]}
    for package in ("httpx", "polars", "pyarrow", "numpy", "scipy", "scikit-learn", "PyYAML", "python-dotenv", "matplotlib", "datasets", "sentence-transformers"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def configure_matplotlib() -> None:
    directory = Path(os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".state/matplotlib")))
    directory.mkdir(parents=True, exist_ok=True)
