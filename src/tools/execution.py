"""Görev 5 – Algorithm Execution: DT / k-NN / RF, 5-fold CV ile parametre seçimi, süre ve bellek ölçümü."""
from __future__ import annotations

import time
import tracemalloc

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from ..workspace import path, save_report, write_json

ESTIMATORS = {
    "decision_tree": lambda seed, **p: DecisionTreeClassifier(random_state=seed, **p),
    "knn": lambda seed, **p: KNeighborsClassifier(**p),
    "random_forest": lambda seed, **p: RandomForestClassifier(random_state=seed, **p),
    "naive_bayes": lambda seed, **p: ComplementNB(**p),
}
DISPLAY = {"decision_tree": "Decision Tree", "knn": "k-NN", "random_forest": "Random Forest", "naive_bayes": "Naive Bayes"}


def training_data(run_dir: str):
    """Outlier kararı uygulandıysa temizlenmiş eğitim verisini, yoksa tam eğitim verisini kullan."""
    if path(run_dir, "X_train_final").exists():
        return sp.load_npz(path(run_dir, "X_train_final")), np.load(path(run_dir, "y_train_final")), "after_outlier_step"
    return sp.load_npz(path(run_dir, "X_train")), np.load(path(run_dir, "y_train")), "without_outlier_step"


def run_algorithms(run_dir: str, cfg: dict, only: list[str] | None = None) -> dict:
    X, y, source = training_data(run_dir)
    X_test = sp.load_npz(path(run_dir, "X_test"))
    seed = cfg["run"]["seed"]
    ec = cfg["evaluation"]
    cv = StratifiedKFold(ec["cv_folds"], shuffle=True, random_state=seed)
    models_dir = path(run_dir, "models_dir")
    models_dir.mkdir(exist_ok=True)

    prev_path = path(run_dir, "training")
    from ..workspace import read_json
    results = read_json(prev_path)["algorithms"] if (only and prev_path.exists()) else {}

    for name, ac in cfg["algorithms"].items():
        if not ac.get("enabled") or (only and name not in only):
            continue
        grid = {k: v for k, v in ac["grid"].items()}
        est = ESTIMATORS[name](seed, **ac.get("fixed", {}))
        search = GridSearchCV(est, grid, scoring=ec["scoring"], cv=cv, refit=True, n_jobs=1, return_train_score=False)

        tracemalloc.start()
        t0 = time.perf_counter()
        search.fit(X, y)
        total_fit = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        t0 = time.perf_counter()
        search.best_estimator_.predict(X_test)
        predict_s = time.perf_counter() - t0

        cvr = search.cv_results_
        bi = search.best_index_
        fold_scores = [float(cvr[f"split{i}_test_score"][bi]) for i in range(ec["cv_folds"])]
        joblib.dump(search.best_estimator_, models_dir / f"{name}.joblib")
        results[name] = {
            "display_name": DISPLAY[name],
            "role": ac.get("role"),
            "grid": grid,
            "fixed_params": ac.get("fixed", {}),
            "best_params": search.best_params_,
            "cv_metric": ec["scoring"],
            "cv_mean": round(float(search.best_score_), 4),
            "cv_std": round(float(np.std(fold_scores)), 4),
            "cv_fold_scores": [round(s, 4) for s in fold_scores],
            "grid_scores": [{"params": p, "mean": round(float(m), 4)} for p, m in zip(cvr["params"], cvr["mean_test_score"])],
            "mean_fit_seconds_per_fold": round(float(cvr["mean_fit_time"][bi]), 3),
            "mean_score_seconds_per_fold": round(float(cvr["mean_score_time"][bi]), 3),
            "total_search_seconds": round(total_fit, 2),
            "test_predict_seconds": round(predict_s, 3),
            "peak_memory_mb": round(peak / 2**20, 1),
            "model_file": str(models_dir / f"{name}.joblib"),
        }

    write_json(prev_path, {"training_data": source, "train_records": int(X.shape[0]), "features": int(X.shape[1]),
                           "cv_folds": ec["cv_folds"], "algorithms": results})
    return save_report(run_dir, 5, {
        "status": "ok",
        "training_data": source,
        "train_records": int(X.shape[0]),
        "algorithms": {k: {f: v[f] for f in ("display_name", "role", "best_params", "cv_mean", "cv_std",
                                             "total_search_seconds", "mean_fit_seconds_per_fold",
                                             "test_predict_seconds", "peak_memory_mb")}
                       for k, v in results.items()},
    })
