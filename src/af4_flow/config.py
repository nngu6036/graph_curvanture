"""Explicit YAML inheritance and reproducibility helpers."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json

import yaml


def merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path, _stack: tuple[Path, ...] = ()) -> dict:
    path = Path(path).resolve()
    if path in _stack:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    parents = raw.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    result: dict = {}
    for parent in parents:
        result = merge(result, load_config(path.parent / parent, (*_stack, path)))
    return merge(result, raw)


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

