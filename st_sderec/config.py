"""Configuration utilities: YAML loading, deep merge and CLI dot-overrides."""

from __future__ import annotations

import copy
import os
from typing import Any, Dict, Iterable, Optional

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "default.yaml")


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _set_by_dotted_key(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]
    node[keys[-1]] = value


def parse_override(item: str) -> tuple:
    """Parse ``key.subkey=value`` into ``("key.subkey", value)``."""
    if "=" not in item:
        raise ValueError(f"Override must have the form key=value, got: {item!r}")
    key, raw_value = item.split("=", 1)
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError:
        value = raw_value
    return key.strip(), value


def load_config(
    path: Optional[str] = None,
    overrides: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Load ``configs/default.yaml``, merge ``path`` on top, then apply overrides."""
    with open(DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if path is not None:
        if not os.path.isabs(path) and not os.path.exists(path):
            candidate = os.path.join(REPO_ROOT, path)
            if os.path.exists(candidate):
                path = candidate
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        _deep_update(cfg, user_cfg)

    if overrides:
        for item in overrides:
            key, value = parse_override(item)
            _set_by_dotted_key(cfg, key, value)

    return copy.deepcopy(cfg)
