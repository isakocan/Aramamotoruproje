"""Uçtan uca pipeline testi: küçük sentetik veriyle tüm adımlar çalışmalı."""
import json
import random

import pytest

from src.config import load_config
from src.pipeline import run_pipeline
from src.workspace import load_report

WORDS = {
    1: ["berbat", "iade", "kötü", "rezalet", "almayın"],
    2: ["beğenmedim", "ince", "kalitesiz", "geç", "yırtık"],
    3: ["idare", "eder", "fena", "değil", "orta"],
    4: ["güzel", "iyi", "kaliteli", "hızlı", "beğendim"],
    5: ["mükemmel", "harika", "bayıldım", "süper", "tavsiye"],
}


@pytest.fixture
def cfg(tmp_path):
    rng = random.Random(0)
    raw = tmp_path / "raw"
    raw.mkdir()
    for split, n in [("train", 300), ("valid", 60), ("test", 60)]:
        with open(raw / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for _ in range(n):
                star = rng.randint(1, 5)
                text = " ".join(rng.choices(WORDS[star], k=rng.randint(3, 8)) + ["ürün"])
                f.write(json.dumps({"text": text, "label": star - 1}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"text": "kısa", "label": 0}, ensure_ascii=False) + "\n")
    return load_config(overrides={
        "data": {"raw_dir": str(raw)},
        "run": {"runs_dir": str(tmp_path / "runs")},
        "filtering": {"per_class": 40},
        "features": {"min_df": 1, "select_k": 200, "word_max_features": 500, "char_max_features": 500},
        "algorithms": {
            "decision_tree": {"grid": {"max_depth": [5]}},
            "knn": {"grid": {"n_neighbors": [3]}},
            "random_forest": {"grid": {"n_estimators": [10]}, "fixed": {"n_jobs": 1}},
        },
        "evaluation": {"cv_folds": 3},
    })


def test_full_pipeline(cfg):
    run_dir, res = run_pipeline(cfg, "test", verbose=False)
    r1, r2, r3, r4, r5 = (load_report(run_dir, i) for i in range(1, 6))
    assert r1["before"]["records"] == 423 and r1["after"]["records"] == 423
    assert r2["exact_duplicates_removed"] >= 2              # 3 kez geçen "kısa"
    assert r2["too_short_removed"] >= 1                     # kalan tek "kısa"
    assert r2["train_size"] + r2["test_size"] == 5 * r2["per_class_sample"]
    assert set(r2["test_star_counts"].values()) == {r2["test_size"] // 5}   # dengeli test seti
    assert r3["total_features"] == r3["X_train_shape"][1]
    assert r4["decision"] in ("removed", "kept")
    assert set(r5["algorithms"]) == {"decision_tree", "knn", "random_forest"}
    assert res["status"] == "ok" and len(res["significance"]) == 3
    for m in res["summary"].values():
        assert 0 <= m["macro_f1"] <= 1


def test_outliers_disabled_keeps_all(cfg):
    cfg["outliers"]["enabled"] = False
    run_dir, _ = run_pipeline(cfg, "noout", verbose=False)
    r4 = load_report(run_dir, 4)
    assert r4["decision"] == "kept" and r4["removed"] == 0
