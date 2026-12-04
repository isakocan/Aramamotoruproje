"""Ortak çalışma alanı (shared workspace): her çalıştırma runs/<id>/ altında dosyalarla ilerler.

Veri hiçbir zaman ajan mesajlarında taşınmaz; adımlar birbirine sadece dosya yolu ile bağlanır.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .config import resolve

# Her adımın ürettiği dosyalar (sıralı akış)
FILES = {
    "transformed": "01_transformed.parquet",
    "train": "02_train.parquet",
    "test": "02_test.parquet",
    "X_train": "03_X_train.npz",
    "X_test": "03_X_test.npz",
    "y_train": "03_y_train.npy",
    "y_test": "03_y_test.npy",
    "train_meta": "03_train_meta.parquet",
    "vectorizer": "03_vectorizer.joblib",
    "outliers": "04_outliers.parquet",
    "X_train_final": "04_X_train_final.npz",
    "y_train_final": "04_y_train_final.npy",
    "train_meta_final": "04_train_meta_final.parquet",
    "models_dir": "05_models",
    "training": "05_training.json",
    "results": "06_results.json",
    "predictions": "06_predictions.parquet",
}

REPORT_NAMES = {
    1: "01_transformation",
    2: "02_filtering",
    3: "03_feature_extraction",
    4: "04_outlier_detection",
    5: "05_algorithm_execution",
    6: "06_evaluation",
}


def new_run_dir(cfg: dict, tag: str = "") -> Path:
    base = resolve(cfg["run"]["runs_dir"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}{'-' + tag if tag else ''}"
    d = base / name
    i = 1
    while d.exists():
        d = base / f"{name}-{i}"
        i += 1
    (d / "reports").mkdir(parents=True)
    save_config(d, cfg)
    return d


def path(run_dir: str | Path, key: str) -> Path:
    return Path(run_dir) / FILES[key]


def save_config(run_dir: str | Path, cfg: dict) -> None:
    with open(Path(run_dir) / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def load_run_config(run_dir: str | Path) -> dict:
    with open(Path(run_dir) / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"{type(o)} JSON'a çevrilemiyor")


def write_json(p: str | Path, obj) -> None:
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_jsonable)


def read_json(p: str | Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_report(run_dir: str | Path, step: int, summary: dict) -> dict:
    """Adım raporunu kaydeder. Bu özet (sayılar) ajanın LLM'e gösterdiği tek şeydir."""
    summary = {"step": step, "task": REPORT_NAMES[step], "finished_at": datetime.now().isoformat(timespec="seconds"), **summary}
    write_json(Path(run_dir) / "reports" / f"{REPORT_NAMES[step]}.json", summary)
    return json.loads(json.dumps(summary, default=_jsonable))


def load_report(run_dir: str | Path, step: int) -> dict | None:
    p = Path(run_dir) / "reports" / f"{REPORT_NAMES[step]}.json"
    return read_json(p) if p.exists() else None


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.perf_counter() - self.t0, 3)
        return False
