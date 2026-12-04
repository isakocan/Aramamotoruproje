"""Görev 6 – Evaluation: hold-out test setinde ölçütler + CV skorlarıyla düzeltilmiş t-testi."""
from __future__ import annotations

import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from ..workspace import path, read_json, save_report, write_json


def corrected_ttest(a: list[float], b: list[float], n_train: int, n_val: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) düzeltilmiş resampled t-testi: CV fold'ları örtüştüğü için varyans düzeltilir."""
    d = np.array(a) - np.array(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float("inf") * np.sign(d.mean()), 0.0)
    t = d.mean() / np.sqrt((1 / k + n_val / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def evaluate_models(run_dir: str, cfg: dict) -> dict:
    training = read_json(path(run_dir, "training"))
    X_test = sp.load_npz(path(run_dir, "X_test"))
    y_test = np.load(path(run_dir, "y_test"))
    test = pd.read_parquet(path(run_dir, "test"))
    labels = [1, 2, 3, 4, 5]
    algos = training["algorithms"]
    metrics, preds = {}, {"id": test["id"], "text": test["text"], "star": y_test}

    for name, info in algos.items():
        model = joblib.load(info["model_file"])
        p = model.predict(X_test)
        preds[name] = p
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, p, labels=labels, zero_division=0)
        metrics[name] = {
            "display_name": info["display_name"],
            "role": info["role"],
            "accuracy": round(accuracy_score(y_test, p), 4),
            "macro_precision": round(float(prec.mean()), 4),
            "macro_recall": round(float(rec.mean()), 4),
            "macro_f1": round(f1_score(y_test, p, average="macro"), 4),
            "within_one_star": round(float(np.mean(np.abs(p - y_test) <= 1)), 4),
            "mean_abs_error_stars": round(float(np.mean(np.abs(p - y_test))), 3),
            "per_class_f1": {str(l): round(float(v), 4) for l, v in zip(labels, f1)},
            "confusion_matrix": confusion_matrix(y_test, p, labels=labels).tolist(),
            "cv_mean": info["cv_mean"], "cv_std": info["cv_std"],
            "train_seconds": info["total_search_seconds"], "predict_seconds": info["test_predict_seconds"],
            "peak_memory_mb": info["peak_memory_mb"], "best_params": info["best_params"],
        }

    # anlamlılık: CV fold skorları üzerinde eşleştirilmiş, düzeltilmiş t-testi
    k = training["cv_folds"]
    n = training["train_records"]
    n_val, n_tr = n // k, n - n // k
    alpha = cfg["evaluation"]["alpha"]
    tests = []
    for a, b in itertools.combinations(algos, 2):
        t, pval = corrected_ttest(algos[a]["cv_fold_scores"], algos[b]["cv_fold_scores"], n_tr, n_val)
        tests.append({"a": algos[a]["display_name"], "b": algos[b]["display_name"], "t": round(t, 3),
                      "p_value": round(pval, 5), "significant": bool(pval < alpha),
                      "better": algos[a]["display_name"] if np.mean(algos[a]["cv_fold_scores"]) > np.mean(algos[b]["cv_fold_scores"]) else algos[b]["display_name"]})

    pred_df = pd.DataFrame(preds)
    pred_df.to_parquet(path(run_dir, "predictions"), index=False)
    best = max(metrics, key=lambda m: metrics[m]["macro_f1"])
    # örnek tahminler: en iyi modelin doğru ve yanlış bildikleri
    rng = np.random.default_rng(cfg["run"]["seed"])
    ne = cfg["evaluation"]["n_examples"]
    right = pred_df[pred_df[best] == pred_df["star"]]
    wrong = pred_df[pred_df[best] != pred_df["star"]]
    pick = lambda d: d.iloc[rng.choice(len(d), size=min(ne // 2, len(d)), replace=False)] if len(d) else d
    ex = pd.concat([pick(right), pick(wrong)])
    examples = [{"text": str(r.text)[:160], "true": int(r.star), **{m: int(getattr(r, m)) for m in algos}} for r in ex.itertuples()]

    results = {"metrics": metrics, "significance": tests, "best_by_macro_f1": best, "test_records": int(len(y_test)),
               "labels": labels, "examples": examples, "training_data": training["training_data"]}
    write_json(path(run_dir, "results"), results)
    return save_report(run_dir, 6, {
        "status": "ok",
        "test_records": int(len(y_test)),
        "summary": {m: {f: v[f] for f in ("display_name", "accuracy", "macro_f1", "macro_precision", "macro_recall", "within_one_star")}
                    for m, v in metrics.items()},
        "best_by_macro_f1": metrics[best]["display_name"],
        "significance": tests,
        "results_file": str(path(run_dir, "results")),
    })


def tree_rules(run_dir: str, max_depth: int = 3) -> dict:
    """Eğitilmiş Decision Tree'nin ilk `max_depth` seviyesini okunur kurallar olarak döndürür.
    w:… = kelime n-gram TF-IDF ağırlığı, c:… = karakter n-gram, hc_… = el yapımı öznitelik (0–1 ölçekli).
    "w:iade <= 0.02" pratikte "yorumda 'iade' kelimesi (neredeyse) yok" demektir."""
    from sklearn.tree import export_text

    model_file = path(run_dir, "models_dir") / "decision_tree.joblib"
    if not model_file.exists():
        return {"status": "failed", "error": "Decision Tree model not found in this run (run algorithm execution first)."}
    tree = joblib.load(model_file)
    names = list(joblib.load(path(run_dir, "vectorizer"))["names"])
    text = export_text(tree, feature_names=names, class_names=[f"{c}★" for c in tree.classes_],
                       max_depth=int(max_depth), decimals=3, show_weights=False)
    imp = sorted(zip(names, tree.feature_importances_), key=lambda t: -t[1])[:10]
    return {"status": "ok", "run": Path(run_dir).name, "tree_depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves()),
            "shown_depth": int(max_depth), "rules": text,
            "top_features": [{"feature": n, "importance": round(float(v), 4)} for n, v in imp]}
