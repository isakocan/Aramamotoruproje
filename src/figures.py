"""Rapora ve dışa aktarmaya uygun statik (matplotlib) grafikler. GUI ve deney betiği ortak kullanır."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ALGO_COLORS = {"decision_tree": "#257de0", "knn": "#f47230", "random_forest": "#00b894", "naive_bayes": "#6a4ce2"}
TEXT, GRID = "#1d1d1f", "#e6e4de"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": "#555", "ytick.color": "#555",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def _bars(ax, groups, series, values, colors, fmt="{:.3f}", label_last_only=False):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, (s, c) in enumerate(zip(series, colors)):
        vals = values[i]
        b = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=c, label=s, zorder=3)
        ax.bar_label(b, [fmt.format(v) for v in vals], fontsize=7.5, padding=2, color=TEXT)
    ax.set_xticks(x, groups)


def metrics_bar(results: dict):
    m = results["metrics"]
    keys = list(m)
    metrics = [("accuracy", "Accuracy"), ("macro_precision", "Macro P"), ("macro_recall", "Macro R"), ("macro_f1", "Macro F1")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    _bars(ax, [l for _, l in metrics], [m[k]["display_name"] for k in keys],
          [[m[k][f] for f, _ in metrics] for k in keys], [ALGO_COLORS[k] for k in keys])
    ax.set_ylim(0, max(m[k]["macro_f1"] for k in keys) * 1.25)
    ax.set_title("Test set quality (5 classes, balanced)", loc="left", fontsize=11)
    ax.legend(ncol=len(keys), loc="upper left")
    return fig


def time_bar(results: dict):
    m = results["metrics"]
    keys = list(m)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    for ax, (f, t) in zip(axes, [("train_seconds", "Grid search + CV (s)"), ("predict_seconds", "Predict 10k test (s)"),
                                 ("peak_memory_mb", "Peak memory (MB)")]):
        vals = [m[k][f] for k in keys]
        b = ax.barh([m[k]["display_name"] for k in keys], vals, color=[ALGO_COLORS[k] for k in keys], zorder=3, height=.6)
        ax.bar_label(b, [f"{v:g}" for v in vals], fontsize=8, padding=2)
        ax.set_title(t, loc="left", fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.3 if max(vals) > 0 else 1)
    fig.tight_layout()
    return fig


def confusion(results: dict):
    m = results["metrics"]
    keys = list(m)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.1))
    for ax, k in zip(np.atleast_1d(axes), keys):
        cm = np.array(m[k]["confusion_matrix"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if cmn[i, j] > .55 else TEXT)
        ax.set_xticks(range(5), [f"{i}★" for i in range(1, 6)])
        ax.set_yticks(range(5), [f"{i}★" for i in range(1, 6)])
        ax.grid(False)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(m[k]["display_name"], fontsize=10)
    fig.tight_layout()
    return fig


def per_class_f1(results: dict):
    m = results["metrics"]
    keys = list(m)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    _bars(ax, [f"{s}★" for s in range(1, 6)], [m[k]["display_name"] for k in keys],
          [[m[k]["per_class_f1"][str(s)] for s in range(1, 6)] for k in keys], [ALGO_COLORS[k] for k in keys], "{:.2f}")
    ax.set_title("F1 per star rating", loc="left", fontsize=11)
    ax.set_ylim(0, 1)
    ax.legend(ncol=len(keys), loc="upper center")
    return fig


def to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


ALL = {"metrics": metrics_bar, "time_memory": time_bar, "confusion_matrices": confusion, "per_class_f1": per_class_f1}
