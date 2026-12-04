"""Performans deneyleri (rapor bölüm 5). Sonuçlar experiments/ klasörüne: summary.json + PNG grafikler.

    python -m src.experiments                          # %10, %50, %100 + parametre/outlier/LLM deneyleri
    python -m src.experiments --fractions 0.1 0.5      # daha hızlı
    python -m src.experiments --agents-run runs/<...>  # LLM istatistikleri için belirli ajan çalıştırması

Deneyler:
  A. Ölçeklenme: veri oranı ↔ adım süreleri, algoritma eğitim/tahmin süresi, bellek, macro-F1
  B. Ana parametrenin etkisi: DT max_depth, k-NN k, RF n_estimators (100% veride, test macro-F1 ve süre)
  C. Outlier adımı açık/kapalı (aynı öznitelikler, en iyi parametreler)
  D. LLM çağrıları: ajan başına çağrı sayısı, süre, token (gerçek ajan çalıştırmasının günlüğünden)
  E. Anlamlılık testleri (100% çalıştırma)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, f1_score

from . import figures
from .config import ROOT, load_config, resolve
from .pipeline import run_pipeline
from .tools.execution import DISPLAY, ESTIMATORS
from .workspace import load_run_config, path, read_json, write_json

plt = figures.plt
C = figures.ALGO_COLORS
OUT = ROOT / "experiments"
ALGOS = ["decision_tree", "knn", "random_forest"]


def _save(fig, name: str, title: str, figs: dict):
    fig.savefig(OUT / name)
    plt.close(fig)
    figs[name] = title


# ---------------- A. ölçeklenme ----------------
def scaling(fractions, cfg0) -> tuple[list[dict], list[dict], str]:
    rows, steps, full_dir = [], [], None
    for f in fractions:
        cfg = load_config(overrides={"run": {"data_fraction": f}})
        print(f"\n=== ölçeklenme: veri oranı {f} ===")
        run_dir, _ = run_pipeline(cfg, tag=f"exp-{int(f * 100)}", verbose=False)
        T = read_json(path(run_dir, "training"))
        R = read_json(path(run_dir, "results"))
        tm = read_json(Path(run_dir) / "pipeline_timings.json")
        steps.append({"data_fraction": f, "train_records": T["train_records"], **tm, "total": round(sum(tm.values()), 2)})
        for k, a in T["algorithms"].items():
            m = R["metrics"][k]
            rows.append({"data_fraction": f, "train_records": T["train_records"], "algorithm": DISPLAY[k],
                         "key": k, "search_seconds": a["total_search_seconds"],
                         "fit_seconds_per_fold": a["mean_fit_seconds_per_fold"],
                         "predict_seconds": a["test_predict_seconds"], "peak_memory_mb": a["peak_memory_mb"],
                         "best_params": json.dumps(a["best_params"]), "cv_macro_f1": a["cv_mean"],
                         "test_macro_f1": m["macro_f1"], "test_accuracy": m["accuracy"]})
        if f == max(fractions):
            full_dir = run_dir
        print(json.dumps(steps[-1]))
    return rows, steps, full_dir


def plot_scaling(rows, figs):
    panels = [("search_seconds", "Grid search + 5-fold CV (s)"), ("predict_seconds", "Prediction on test set (s)"),
              ("peak_memory_mb", "Peak memory during training (MB)"), ("test_macro_f1", "Test macro-F1")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    for ax, (f, t) in zip(axes, panels):
        for k in ALGOS:
            r = [x for x in rows if x["key"] == k]
            if not r:
                continue
            ax.plot([x["train_records"] for x in r], [x[f] for x in r], marker="o", lw=2, ms=6, color=C[k],
                    label=DISPLAY[k])
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_xlabel("training records")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    _save(fig, "fig_scaling.png", "Scaling with training-set size (10%, 50%, 100% of the 50k balanced sample)", figs)


# ---------------- B. parametre etkisi ----------------
def param_effect(run_dir, seed) -> list[dict]:
    X = sp.load_npz(path(run_dir, "X_train_final"))
    y = np.load(path(run_dir, "y_train_final"))
    Xt = sp.load_npz(path(run_dir, "X_test"))
    yt = np.load(path(run_dir, "y_test"))
    sweeps = {
        "decision_tree": ("max_depth", [5, 10, 20, 40, 80, None], {"min_samples_leaf": 2}),
        "knn": ("n_neighbors", [1, 5, 11, 21, 31, 51, 101], {"metric": "cosine", "weights": "distance", "algorithm": "brute"}),
        "random_forest": ("n_estimators", [10, 50, 100, 200, 300, 500], {"max_features": "sqrt", "n_jobs": -1}),
    }
    rows = []
    for k, (p, values, fixed) in sweeps.items():
        for v in values:
            est = ESTIMATORS[k](seed, **fixed, **{p: v})
            t0 = time.perf_counter()
            est.fit(X, y)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = est.predict(Xt)
            pred_s = time.perf_counter() - t0
            rows.append({"algorithm": DISPLAY[k], "key": k, "parameter": p, "value": "None" if v is None else v,
                         "test_macro_f1": round(f1_score(yt, pred, average="macro"), 4),
                         "fit_seconds": round(fit_s, 2), "predict_seconds": round(pred_s, 2)})
            print(rows[-1])
    return rows


def plot_params(rows, figs):
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), sharex="col")
    for j, k in enumerate(ALGOS):
        r = [x for x in rows if x["key"] == k]
        labels = [str(x["value"]) for x in r]
        xs = np.arange(len(r))
        timing = ("predict_seconds", "predict time (s)") if k == "knn" else ("fit_seconds", "fit time (s)")
        for i, (f, t) in enumerate([("test_macro_f1", "test macro-F1"), timing]):
            ax = axes[i, j]
            ax.plot(xs, [x[f] for x in r], marker="o", lw=2, ms=6, color=C[k])
            best = int(np.argmax([x["test_macro_f1"] for x in r]))
            if f == "test_macro_f1":
                ax.annotate(f'{r[best][f]:.3f}', (best, r[best][f]), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8)
                ax.set_title(f'{DISPLAY[k]} – {r[0]["parameter"]}', loc="left", fontsize=10)
            ax.set_ylabel(t)
            ax.set_xticks(xs, labels)
        axes[1, j].set_xlabel(r[0]["parameter"])
    fig.tight_layout()
    _save(fig, "fig_param_effect.png", "Effect of the main parameter (trained on the full cleaned training set, "
                                       "scored on the test set; k-NN: prediction time, its fit is only storing)", figs)


# ---------------- C. outlier açık/kapalı ----------------
def outlier_effect(run_dir, seed) -> list[dict]:
    T = read_json(path(run_dir, "training"))
    Xt = sp.load_npz(path(run_dir, "X_test"))
    yt = np.load(path(run_dir, "y_test"))
    data = {"with outlier removal": (sp.load_npz(path(run_dir, "X_train_final")), np.load(path(run_dir, "y_train_final"))),
            "without outlier removal": (sp.load_npz(path(run_dir, "X_train")), np.load(path(run_dir, "y_train")))}
    cfg = load_config()
    rows = []
    for k in ALGOS:
        params = {**cfg["algorithms"][k].get("fixed", {}), **T["algorithms"][k]["best_params"]}
        for label, (X, y) in data.items():
            est = ESTIMATORS[k](seed, **params)
            t0 = time.perf_counter()
            est.fit(X, y)
            fit_s = time.perf_counter() - t0
            pred = est.predict(Xt)
            rows.append({"algorithm": DISPLAY[k], "key": k, "setting": label, "train_records": int(X.shape[0]),
                         "test_macro_f1": round(f1_score(yt, pred, average="macro"), 4),
                         "test_accuracy": round(accuracy_score(yt, pred), 4), "fit_seconds": round(fit_s, 2)})
            print(rows[-1])
    return rows


def plot_outlier(rows, figs):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    settings = ["without outlier removal", "with outlier removal"]
    vals = [[next(x["test_macro_f1"] for x in rows if x["key"] == k and x["setting"] == s) for s in settings]
            for k in ALGOS]
    figures._bars(ax, settings, [DISPLAY[k] for k in ALGOS], vals, [C[k] for k in ALGOS])
    ax.set_ylim(0, max(max(v) for v in vals) * 1.25)
    ax.set_ylabel("test macro-F1")
    ax.legend(ncol=3, loc="upper left")
    ax.set_title("Outlier step off vs on (same features, best parameters)", loc="left", fontsize=10)
    _save(fig, "fig_outlier_effect.png", "Effect of removing the outliers found by the Outlier Detection agent", figs)


# ---------------- D. LLM çağrıları ----------------
def llm_stats(agents_run: Path) -> tuple[list[dict], list[dict]]:
    calls = [json.loads(l) for l in (agents_run / "llm_calls.jsonl").read_text().splitlines() if l.strip()]
    events = [json.loads(l) for l in (agents_run / "workflow_log.jsonl").read_text().splitlines() if l.strip()]
    agg = defaultdict(lambda: {"calls": 0, "llm_seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "argument_fixes": 0})
    for c in calls:
        a = agg[c["agent"]]
        a["calls"] += 1
        a["llm_seconds"] += c["duration_s"]
        a["input_tokens"] += c.get("input_tokens") or 0
        a["output_tokens"] += c.get("output_tokens") or 0
        a["argument_fixes"] += len(c.get("argument_fixes") or [])
    wall = defaultdict(float)
    runs = defaultdict(int)
    for e in events:
        if e["kind"] == "report":
            wall[e["agent"]] += e.get("seconds", 0)
            runs[e["agent"]] += 1
    order = ["main_agent", "transformation", "filtering", "feature_extraction", "outlier_detection",
             "algorithm_execution", "evaluation"]
    rows = []
    for k in order:
        if k in agg:
            a = agg[k]
            rows.append({"agent": k, "calls": a["calls"], "llm_seconds": round(a["llm_seconds"], 1),
                         "agent_wall_seconds": round(wall.get(k, 0), 1) if k != "main_agent" else None,
                         "times_started": runs.get(k) if k != "main_agent" else None,
                         "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"],
                         "argument_fixes": a["argument_fixes"]})
    finals = [e for e in events if e["kind"] == "final"]
    meta = [{"run": agents_run.name, "llm_calls": len(calls), "llm_seconds": round(sum(c["duration_s"] for c in calls), 1),
             "user_turns": sum(e["kind"] == "user" for e in events), "questions": sum(e["kind"] == "question" for e in events),
             "refusals": sum(e["kind"] == "refused" for e in events),
             "total_seconds": round(sum(f.get("seconds", 0) for f in finals), 1)}]
    return rows, meta


def plot_llm(rows, figs):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    names = [r["agent"].replace("_", "\n") for r in rows]
    for ax, (f, t) in zip(axes, [("calls", "LLM calls"), ("llm_seconds", "time waiting for the LLM (s)"),
                                 ("output_tokens", "output tokens")]):
        vals = [r[f] for r in rows]
        b = ax.bar(names, vals, color="#257de0", width=.6, zorder=3)
        ax.bar_label(b, [f"{v:g}" for v in vals], fontsize=8, padding=2)
        ax.set_title(t, loc="left", fontsize=10)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) else 1)
    fig.tight_layout()
    _save(fig, "fig_llm_calls.png", "LLM usage per agent in one full agent run", figs)


def agent_times_by_size(runs_dir: Path) -> list[dict]:
    """Her veri oranı için en son tamamlanmış ajan çalıştırmasında görev ajanlarının duvar-saati süreleri
    (LLM çağrıları + tool), ilk tur (takip mesajları hariç)."""
    latest = {}
    for p in runs_dir.iterdir():
        if not ((p / "llm_calls.jsonl").exists() and (p / "06_results.json").exists()):
            continue
        f = load_run_config(p)["run"]["data_fraction"]
        if f not in latest or p.stat().st_mtime > latest[f].stat().st_mtime:
            latest[f] = p
    rows = []
    for f, p in sorted(latest.items()):
        events = [json.loads(l) for l in (p / "workflow_log.jsonl").read_text().splitlines() if l.strip()]
        first_final = next((i for i, e in enumerate(events) if e["kind"] == "final"), len(events))
        ev = events[:first_final + 1]
        wall = defaultdict(float)
        for e in ev:
            if e["kind"] == "report":
                wall[e["agent"]] += e.get("seconds", 0)
        row = {"data_fraction": f, "run": p.name}
        row.update({k: round(v, 1) for k, v in wall.items()})
        waits = [e for e in ev if e["kind"] in ("question", "answer")]
        row["main_agent_total_s"] = round(ev[first_final].get("seconds", 0), 1) if first_final < len(events) else None
        row["user_wait_s"] = round(sum(b["ts"] - a["ts"] for a, b in zip(waits[::2], waits[1::2])), 1)
        rows.append(row)
    return rows


def plot_agent_times(rows, figs):
    agents = ["transformation", "filtering", "feature_extraction", "outlier_detection", "algorithm_execution", "evaluation"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    seq = ["#a9c9ee", "#5b9be0", "#1d5aa6"]  # tek renk tonu, açık→koyu = küçük→büyük veri
    vals = [[r.get(a, 0) for a in agents] for r in rows]
    figures._bars(ax, [a.replace("_", "\n") for a in agents], [f'{int(r["data_fraction"] * 100)}%' for r in rows], vals,
                  seq[:len(rows)], fmt="{:g}")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("seconds (symlog)")
    ax.legend(title="data", ncol=len(rows), loc="upper left")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title("Task agent execution time (LLM reasoning + tool) by data size", loc="left", fontsize=10)
    _save(fig, "fig_agent_times.png", "Execution time of each task agent for 10%, 50% and 100% of the data", figs)


def latest_agents_run(runs_dir: Path) -> Path | None:
    c = [p for p in runs_dir.iterdir() if (p / "llm_calls.jsonl").exists() and (p / "06_results.json").exists()]
    if not c:
        return None
    full = [p for p in c if load_run_config(p)["run"]["data_fraction"] == 1.0]
    return max(full or c, key=lambda p: p.stat().st_mtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fractions", nargs="*", type=float, default=[0.1, 0.5, 1.0])
    ap.add_argument("--agents-run", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="scaling params outlier llm")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cfg = load_config()
    seed = cfg["run"]["seed"]
    old = read_json(OUT / "summary.json") if (OUT / "summary.json").exists() else {"figures": {}, "tables": {}}
    figs, tables = old.get("figures", {}), old.get("tables", {})
    todo = set(a.only or ["scaling", "params", "outlier", "llm"])
    full_dir = old.get("full_run")

    if "scaling" in todo:
        rows, steps, full_dir = scaling(sorted(a.fractions), cfg)
        tables["A. Scaling: per algorithm"] = rows
        tables["A. Scaling: pipeline step times (s)"] = steps
        plot_scaling(rows, figs)
        R = read_json(path(full_dir, "results"))
        tables["E. Significance (corrected resampled t-test, 5-fold CV macro-F1)"] = R["significance"]
        figs_full = {"fig_metrics.png": ("metrics", "Test-set quality, 100% run"),
                     "fig_confusion.png": ("confusion_matrices", "Confusion matrices, 100% run (row-normalised)"),
                     "fig_per_class_f1.png": ("per_class_f1", "Per-star F1, 100% run"),
                     "fig_time_memory.png": ("time_memory", "Time and memory, 100% run")}
        for fn, (f, t) in figs_full.items():
            _save(figures.ALL[f](R), fn, t, figs)
    if full_dir is None and todo & {"params", "outlier"}:
        raise SystemExit("Önce ölçeklenme deneyini çalıştır (100% çalıştırma gerekiyor).")
    if "params" in todo:
        rows = param_effect(full_dir, seed)
        tables["B. Main-parameter effect"] = rows
        plot_params(rows, figs)
    if "outlier" in todo:
        rows = outlier_effect(full_dir, seed)
        tables["C. Outlier step on/off"] = rows
        plot_outlier(rows, figs)
    if "llm" in todo:
        ar = Path(a.agents_run) if a.agents_run else latest_agents_run(resolve(cfg["run"]["runs_dir"]))
        if ar:
            rows, meta = llm_stats(ar)
            tables["D. LLM calls per agent"] = rows
            tables["D. Agent run overview"] = meta
            plot_llm(rows, figs)
        rows = agent_times_by_size(resolve(cfg["run"]["runs_dir"]))
        if rows:
            tables["A. Task agent time by data size (s)"] = rows
            plot_agent_times(rows, figs)

    write_json(OUT / "summary.json", {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "full_run": str(full_dir),
                                      "figures": figs, "tables": tables})
    print("\nexperiments/summary.json yazıldı:", list(figs))


if __name__ == "__main__":
    main()
