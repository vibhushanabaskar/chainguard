"""Config loading. Configs are YAML; a config may `inherit:` another file and override keys.

Paths are never hard-coded: `${CHAINGUARD_DATA}` / `${CHAINGUARD_OUT}` (or any env var) inside
string values are expanded at load time, so the same config runs on the laptop and on Colab.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand(obj: Any) -> Any:
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _deep_merge(load_config(path.parent / parent), cfg)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return _expand(cfg)
