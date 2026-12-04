"""Görev 1 – Data Transformation: ham veriyi yükle, tek tip temiz bir tabloya çevir."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from ..config import resolve
from ..text_utils import TR_CHARS_RE, normalize_text
from ..workspace import Timer, path, save_report


def download_raw(cfg: dict) -> dict:
    """Ham JSONL dosyaları yoksa Hugging Face'ten indirir."""
    raw_dir = resolve(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    got = []
    for s in cfg["data"]["splits"]:
        f = raw_dir / f"{s}.jsonl"
        if not f.exists():
            urllib.request.urlretrieve(f"{cfg['data']['download_base']}/{s}.jsonl", f)
            got.append(s)
    return {"raw_dir": str(raw_dir), "downloaded": got}


def load_raw(cfg: dict) -> pd.DataFrame:
    raw_dir = resolve(cfg["data"]["raw_dir"])
    parts = []
    for s in cfg["data"]["splits"]:
        d = pd.read_json(Path(raw_dir) / f"{s}.jsonl", lines=True)
        d["source_split"] = s
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def inspect_raw(cfg: dict) -> dict:
    """Ham veriye dokunmadan özet istatistik verir (ajanın ilk bakışı)."""
    download_raw(cfg)
    df = load_raw(cfg)
    return {
        "records": len(df),
        "columns": list(df.columns),
        "label_counts": df["label"].value_counts().sort_index().to_dict(),
        "missing_text": int(df["text"].isna().sum()),
        "empty_text": int((df["text"].astype(str).str.strip() == "").sum()),
        "sample": df["text"].head(3).tolist(),
    }


def transform_data(run_dir: str, cfg: dict) -> dict:
    """Ham 3 parçayı birleştirir, metni normalize eder, uzunluk sütunlarını ekler."""
    tc = cfg["transformation"]
    with Timer() as t:
        download_raw(cfg)
        raw = load_raw(cfg)
        before = {"records": len(raw), "features": raw.shape[1], "columns": list(raw.columns)}

        df = pd.DataFrame({
            "id": range(len(raw)),
            "text": raw["text"].astype("string").fillna(""),
            "star": raw["label"].astype(int) + 1,       # 0-4 -> 1-5 yıldız
            "source_split": raw["source_split"].astype("category"),
        })
        missing = int(raw["text"].isna().sum())
        df["clean_text"] = [normalize_text(x, tc["turkish_lowercase"], tc["collapse_repeats"]) for x in df["text"]]
        df["n_chars"] = df["clean_text"].str.len().astype(int)
        df["n_words"] = df["clean_text"].str.split().str.len().fillna(0).astype(int)
        df["has_tr_chars"] = df["text"].str.contains(TR_CHARS_RE)

        changed = int((df["clean_text"] != df["text"].str.strip()).sum())
        dotted_i_fixed = int(raw["text"].astype(str).str.contains("İ").sum())
        # Kaynaktaki hata: baştaki/sondaki küçük 'n' harfleri silinmiş (bkz. docs/veri_kesfi.md)
        ends_with_n = int(raw["text"].astype(str).str.endswith("n").sum())
        starts_with_n = int(raw["text"].astype(str).str.startswith("n").sum())
        df.to_parquet(path(run_dir, "transformed"), index=False)

    after = {"records": len(df), "features": df.shape[1], "columns": list(df.columns)}
    return save_report(run_dir, 1, {
        "status": "ok",
        "output_file": str(path(run_dir, "transformed")),
        "before": before,
        "after": after,
        "missing_values_filled": missing,
        "texts_changed_by_normalization": changed,
        "texts_with_dotted_capital_I_fixed": dotted_i_fixed,
        "texts_without_turkish_chars": int((~df["has_tr_chars"]).sum()),
        "source_artifact_texts_ending_with_n": ends_with_n,
        "source_artifact_texts_starting_with_n": starts_with_n,
        "star_counts": df["star"].value_counts().sort_index().to_dict(),
        "seconds": t.seconds,
    })
