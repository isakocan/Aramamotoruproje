"""Görev 3 – Feature Extraction: kelime + karakter TF-IDF (chi2 seçimi) + elle tasarlanmış özellikler."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import MinMaxScaler

from ..text_utils import HANDCRAFTED_NAMES, STOPWORDS, handcrafted
from ..workspace import Timer, path, save_report


class FeatureBuilder:
    """Sadece train verisiyle öğrenilir (fit), test verisine sadece uygulanır (transform)."""

    def __init__(self, fc: dict):
        self.fc = fc
        self.word = TfidfVectorizer(
            analyzer="word", ngram_range=tuple(fc["word_ngram"]), max_features=fc["word_max_features"],
            min_df=fc["min_df"], sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", stop_words=sorted(STOPWORDS),
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=tuple(fc["char_ngram"]), max_features=fc["char_max_features"],
            min_df=fc["min_df"], sublinear_tf=True,
        )
        self.selector = SelectKBest(chi2, k=fc["select_k"])
        self.scaler = MinMaxScaler(clip=True)

    def _tfidf(self, texts, fit: bool):
        if fit:
            return sp.hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return sp.hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit_transform(self, clean: pd.Series, raw: pd.Series, y: np.ndarray):
        X = self._tfidf(clean, fit=True)
        self.n_tfidf = X.shape[1]
        self.selector.set_params(k=min(self.fc["select_k"], X.shape[1]))
        X = self.selector.fit_transform(X, y)
        if self.fc["handcrafted"]:
            H = self.scaler.fit_transform(np.array([handcrafted(r) for r in raw]))
            X = sp.hstack([X, sp.csr_matrix(H)]).tocsr()
        return X

    def transform(self, clean: pd.Series, raw: pd.Series):
        X = self.selector.transform(self._tfidf(clean, fit=False))
        if self.fc["handcrafted"]:
            H = self.scaler.transform(np.array([handcrafted(r) for r in raw]))
            X = sp.hstack([X, sp.csr_matrix(H)]).tocsr()
        return X

    def feature_names(self) -> list[str]:
        names = np.concatenate([
            ["w:" + n for n in self.word.get_feature_names_out()],
            ["c:" + n for n in self.char.get_feature_names_out()],
        ])[self.selector.get_support()].tolist()
        return names + (HANDCRAFTED_NAMES if self.fc["handcrafted"] else [])


def extract_features(run_dir: str, cfg: dict) -> dict:
    fc = cfg["features"]
    with Timer() as t:
        train = pd.read_parquet(path(run_dir, "train"))
        test = pd.read_parquet(path(run_dir, "test"))
        y_train = train["star"].to_numpy()
        y_test = test["star"].to_numpy()

        fb = FeatureBuilder(fc)
        X_train = fb.fit_transform(train["clean_text"], train["text"], y_train)
        X_test = fb.transform(test["clean_text"], test["text"])
        names = fb.feature_names()

        sp.save_npz(path(run_dir, "X_train"), X_train)
        sp.save_npz(path(run_dir, "X_test"), X_test)
        np.save(path(run_dir, "y_train"), y_train)
        np.save(path(run_dir, "y_test"), y_test)
        train[["id", "text", "clean_text", "star", "n_words"]].to_parquet(path(run_dir, "train_meta"), index=False)
        joblib.dump({"builder": fb, "names": names}, path(run_dir, "vectorizer"))

    n_word = sum(n.startswith("w:") for n in names)
    n_char = sum(n.startswith("c:") for n in names)
    # chi2 skoruna göre en ayırt edici kelimeler (rapor için)
    scores = fb.selector.scores_[fb.selector.get_support()]
    order = np.argsort(scores)[::-1]
    top_words = [names[i][2:] for i in order if names[i].startswith("w:")][:15]
    return save_report(run_dir, 3, {
        "status": "ok",
        "representation": "sparse feature vectors (TF-IDF + handcrafted)",
        "tfidf_vocabulary_before_selection": int(fb.n_tfidf),
        "word_vocabulary": int(len(fb.word.vocabulary_)),
        "char_ngram_vocabulary": int(len(fb.char.vocabulary_)),
        "selected_by_chi2": int(n_word + n_char),
        "selected_word_ngrams": int(n_word),
        "selected_char_ngrams": int(n_char),
        "handcrafted_features": HANDCRAFTED_NAMES if fc["handcrafted"] else [],
        "total_features": int(X_train.shape[1]),
        "X_train_shape": list(X_train.shape),
        "X_test_shape": list(X_test.shape),
        "density": round(X_train.nnz / (X_train.shape[0] * X_train.shape[1]), 5),
        "top_discriminative_words": top_words,
        "seconds": t.seconds,
    })
