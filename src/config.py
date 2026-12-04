"""Config yükleme: config.yaml + çalışma anı değişiklikleri (overrides)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return deep_merge(cfg, overrides or {})


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    """'algorithms.knn.grid.n_neighbors' gibi bir yolu günceller."""
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"config yolu bulunamadı: {dotted}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"config anahtarı bulunamadı: {dotted}")
    node[keys[-1]] = value


def get_by_path(cfg: dict, dotted: str) -> Any:
    node = cfg
    for k in dotted.split("."):
        node = node[k]
    return node


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
