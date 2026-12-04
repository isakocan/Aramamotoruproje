"""Görev 2 – Data Filtering: geçersiz/tekrar/kısa kayıtları at, dengeli örnekle, train/test ayır."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ..workspace import Timer, path, save_report


def filter_data(run_dir: str, cfg: dict) -> dict:
    fc = cfg["filtering"]
    seed = cfg["run"]["seed"]
    with Timer() as t:
        df = pd.read_parquet(path(run_dir, "transformed"))
        n0 = len(df)
        steps = {}

        # 1) geçersiz: boş metin ya da 1-5 dışı yıldız
        valid = (df["clean_text"].str.len() > 0) & df["star"].between(1, 5)
        steps["invalid_removed"] = int((~valid).sum())
        df = df[valid]

        # 2) tekrarlar: aynı temiz metin
        stars_per_text = df.groupby("clean_text")["star"].nunique()
        conflicting = stars_per_text[stars_per_text > 1].index
        if fc["drop_conflicting_duplicates"]:
            mask = df["clean_text"].isin(conflicting)
            steps["conflicting_duplicates_removed"] = int(mask.sum())
            steps["conflicting_texts"] = int(len(conflicting))
            df = df[~mask]
        before = len(df)
        df = df.drop_duplicates("clean_text", keep="first")
        steps["exact_duplicates_removed"] = before - len(df)

        # 3) alakasız/çok kısa yorumlar
        short = df["n_words"] < fc["min_words"]
        steps["too_short_removed"] = int(short.sum())
        df = df[~short]
        clean_counts = df["star"].value_counts().sort_index().to_dict()

        # 4) dengeli örnekleme: her yıldızdan aynı sayıda
        per_class = int(round(fc["per_class"] * cfg["run"]["data_fraction"]))
        smallest = min(clean_counts.values())
        if per_class > smallest:
            per_class = smallest
            steps["note"] = f"per_class en küçük sınıfa ({smallest}) düşürüldü"
        sample = (
            df.groupby("star", group_keys=False)
            .sample(n=per_class, random_state=seed)
            .reset_index(drop=True)
        )

        # 5) stratified hold-out ayırma
        train, test = train_test_split(sample, test_size=fc["test_size"], stratify=sample["star"], random_state=seed)
        train.reset_index(drop=True).to_parquet(path(run_dir, "train"), index=False)
        test.reset_index(drop=True).to_parquet(path(run_dir, "test"), index=False)

    return save_report(run_dir, 2, {
        "status": "ok",
        "input_records": n0,
        "after_cleaning": int(len(df)),
        **steps,
        "clean_star_counts": clean_counts,
        "per_class_sample": per_class,
        "sampled_records": int(len(sample)),
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "train_star_counts": train["star"].value_counts().sort_index().to_dict(),
        "test_star_counts": test["star"].value_counts().sort_index().to_dict(),
        "output_files": [str(path(run_dir, "train")), str(path(run_dir, "test"))],
        "seconds": t.seconds,
    })
