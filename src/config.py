"""Configuration and label mapping utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: Path | str) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(config_path: Path | str = "configs/config.yaml") -> Dict[str, Any]:
    return load_yaml(config_path)


def load_label_mappings(mappings_path: Path | str = "configs/label_mappings.yaml") -> Dict[str, Any]:
    return load_yaml(mappings_path)


def get_target_classes(mappings_path: Path | str = "configs/label_mappings.yaml") -> List[str]:
    return list(load_label_mappings(mappings_path)["target_classes"])


def get_abnormal_classes(mappings_path: Path | str = "configs/label_mappings.yaml") -> List[str]:
    return list(load_label_mappings(mappings_path)["abnormal_classes"])


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dir(path: str | Path) -> Path:
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
