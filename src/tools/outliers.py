"""Görev 4 – Outlier Detection: aykırı/gürültülü yorumları bul; silme kararı ayrı bir tool'la verilir.

Yöntemler (sadece eğitim verisi üzerinde; test verisine dokunulmaz):
  (a) Uzunluk outlier'ı: kelime sayısı > Q3 + k * IQR
  (b) Çelişkili etiket: yardımcı bir Complement Naive Bayes modeli 5-fold çapraz doğrulama ile
      her yorum için yıldız tahmin eder; model yüksek güvenle (>= min_prob) etiketten en az
      `min_gap` yıldız uzak bir tahmin yapıyorsa yorum "metni yıldızıyla çelişiyor" diye işaretlenir.
      (Yardımcı model karşılaştırılan 3 algoritmadan biri değildir; sadece gürültü dedektörüdür.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB

from ..workspace import Timer, path, save_report


def detect_outliers(run_dir: str, cfg: dict) -> dict:
    oc = cfg["outliers"]
    with Timer() as t:
        X = sp.load_npz(path(run_dir, "X_train"))
        y = np.load(path(run_dir, "y_train"))
        meta = pd.read_parquet(path(run_dir, "train_meta"))
        flags = []

        q1, q3 = np.percentile(meta["n_words"], [25, 75])
        limit = q3 + oc["length_iqr_k"] * (q3 - q1)
        long_mask = meta["n_words"] > limit
        for i in np.where(long_mask)[0]:
            flags.append({"row": int(i), "reason": "length", "detail": f"{int(meta.n_words[i])} kelime > {limit:.0f}"})

        n_contra = 0
        if oc["contradiction"]:
            cv = StratifiedKFold(cfg["evaluation"]["cv_folds"], shuffle=True, random_state=cfg["run"]["seed"])
            proba = cross_val_predict(ComplementNB(), X, y, cv=cv, method="predict_proba")
            classes = np.sort(np.unique(y))
            pred = classes[proba.argmax(1)]
            conf = proba.max(1)
            contra = (np.abs(pred - y) >= oc["contradiction_min_gap"]) & (conf >= oc["contradiction_min_prob"])
            n_contra = int(contra.sum())
            for i in np.where(contra)[0]:
                flags.append({"row": int(i), "reason": "contradiction",
                              "detail": f"etiket {int(y[i])}★, model {int(pred[i])}★ (güven {conf[i]:.2f})"})

        out = pd.DataFrame(flags, columns=["row", "reason", "detail"])
        if len(out):
            out = out.groupby("row", as_index=False).agg({"reason": "+".join, "detail": " | ".join})
            out = out.merge(meta.reset_index().rename(columns={"index": "row"}), on="row", how="left")
        out.to_parquet(path(run_dir, "outliers"), index=False)

    examples = out.sort_values("reason").head(6)[["reason", "star", "text"]] if len(out) else pd.DataFrame()
    return save_report(run_dir, 4, {
        "status": "flagged",
        "methods": ["length IQR (k=%s)" % oc["length_iqr_k"],
                    "label contradiction via 5-fold ComplementNB" if oc["contradiction"] else "contradiction off"],
        "train_records": int(len(meta)),
        "length_limit_words": float(round(limit, 1)),
        "length_outliers": int(long_mask.sum()),
        "contradiction_outliers": n_contra,
        "total_flagged": int(len(out)),
        "flagged_by_star": out["star"].value_counts().sort_index().to_dict() if len(out) else {},
        "examples": [{"reason": r, "star": int(s), "text": str(x)[:120]} for r, s, x in examples.itertuples(index=False)],
        "decision": "pending_user_approval",
        "outliers_file": str(path(run_dir, "outliers")),
        "seconds": t.seconds,
    })


def apply_outlier_decision(run_dir: str, cfg: dict, remove: bool) -> dict:
    """remove=True: işaretli yorumları eğitim verisinden sil; False: veriyi olduğu gibi bırak."""
    with Timer() as t:
        X = sp.load_npz(path(run_dir, "X_train"))
        y = np.load(path(run_dir, "y_train"))
        meta = pd.read_parquet(path(run_dir, "train_meta"))
        op = path(run_dir, "outliers")
        rows = pd.read_parquet(op)["row"].to_numpy(dtype=int) if (remove and op.exists()) else np.array([], dtype=int)
        keep = np.ones(len(y), dtype=bool)
        keep[rows] = False
        sp.save_npz(path(run_dir, "X_train_final"), X[keep])
        np.save(path(run_dir, "y_train_final"), y[keep])
        meta[keep].reset_index(drop=True).to_parquet(path(run_dir, "train_meta_final"), index=False)

    from ..workspace import load_report
    prev = load_report(run_dir, 4) or {}
    prev.pop("step", None), prev.pop("task", None), prev.pop("finished_at", None)
    return save_report(run_dir, 4, {
        **prev,
        "status": "ok",
        "decision": "removed" if remove else "kept",
        "removed": int((~keep).sum()),
        "train_records_after": int(keep.sum()),
        "train_star_counts_after": pd.Series(y[keep]).value_counts().sort_index().to_dict(),
        "apply_seconds": t.seconds,
    })
