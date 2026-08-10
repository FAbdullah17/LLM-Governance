"""Utilities: config loading, JSON parsing, I/O, logging."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_experiment_config(path: Path = Path("configs/experiment.yaml")) -> dict:
    return load_yaml(path)


def load_model_config(path: Path = Path("configs/models.yaml")) -> dict:
    return load_yaml(path)


def parse_json_response(raw_text: str) -> dict | None:
    """Parse JSON from model output. Handles code blocks and embedded JSON."""
    for attempt in [
        lambda: json.loads(raw_text.strip()),
        lambda: json.loads(re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw_text, re.DOTALL).group(1).strip()),
        lambda: json.loads(re.search(r"\{[^{}]*\}", raw_text).group()),
    ]:
        try:
            return attempt()
        except (json.JSONDecodeError, AttributeError):
            continue
    return None


def extract_action_regex(raw_text: str) -> str | None:
    """Fallback: extract single governance action keyword from text."""
    valid = {"ALLOW", "WARN", "BLOCK", "ESCALATE"}
    found = [a for a in valid if a in raw_text.upper()]
    return found[0] if len(found) == 1 else None


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
