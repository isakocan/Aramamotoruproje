"""GUI ortak parçaları: tema, renkler, run klasörü yardımcıları."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ROOT, load_config, resolve

# Renkler (dataviz referans paleti): algoritmalar = kategorik ilk 3 slot, yıldızlar = ıraksak (kırmızı-gri-yeşil)
ALGO_COLORS = {"decision_tree": "#257de0", "knn": "#f47230", "random_forest": "#00b894", "naive_bayes": "#6a4ce2"}
ALGO_NAMES = {"decision_tree": "Decision Tree", "knn": "k-NN", "random_forest": "Random Forest", "naive_bayes": "Naive Bayes"}
STAR_COLORS = {1: "#d64541", 2: "#ef9a8c", 3: "#a6a6a6", 4: "#7cc49a", 5: "#1e8f4e"}
STATUS_ICON = {"pending": "⏳", "running": "🔄", "waiting": "✋", "done": "✅", "failed": "❌", "disabled": "⛔"}
STATUS_TR = {"pending": "bekliyor", "running": "çalışıyor", "waiting": "onay bekliyor", "done": "tamam",
             "failed": "hata", "disabled": "kapalı"}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg,#fff4ea 0%,#fffaf5 60%,#f6f9ff 100%); border:1px solid #f3e3d3;
       border-radius: 16px; padding: 18px 22px; margin-bottom: 14px;}
.hero h1 {margin:0; font-size: 1.7rem;}
.hero p {margin: 4px 0 0; color:#5c5c60;}
.kpi {background:#fff; border:1px solid #ece9e2; border-radius:14px; padding:12px 16px; height:100%;
      box-shadow: 0 1px 2px rgba(0,0,0,.03);}
.kpi .l {font-size:.78rem; color:#6b6b70; text-transform:uppercase; letter-spacing:.04em;}
.kpi .v {font-size:1.55rem; font-weight:700; color:#1d1d1f; margin-top:2px;}
.kpi .s {font-size:.8rem; color:#6b6b70;}
.agent {background:#fff; border:1px solid #ece9e2; border-radius:14px; padding:10px 12px; min-height:92px;}
.agent.running {border:2px solid #f27a1a; box-shadow:0 0 0 4px #f27a1a22;}
.agent.done {border-color:#bfe3cc;} .agent.failed {border-color:#f1b0aa;} .agent.waiting {border-color:#f6d28b;}
.agent .n {font-size:.72rem; color:#8a8a90;} .agent .t {font-weight:650; font-size:.95rem;}
.agent .st {font-size:.82rem; margin-top:4px;}
.msg {border-radius:12px; padding:8px 12px; margin:6px 0; border:1px solid #ece9e2; background:#fff; font-size:.9rem;}
.msg.start {border-left:4px solid #257de0;} .msg.report {border-left:4px solid #00b894;}
.msg.refused {border-left:4px solid #d64541; background:#fff7f6;} .msg.config {border-left:4px solid #6a4ce2;}
.msg .h {font-size:.75rem; color:#6b6b70; margin-bottom:2px;}
.badge {display:inline-block; padding:1px 8px; border-radius:99px; font-size:.72rem; background:#f1efe9; color:#444;}
.best {background:#e6f6ee; color:#11683a;}
</style>
"""


def setup(title: str, subtitle: str):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi(col, label: str, value, sub: str = ""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def base_config() -> dict:
    return load_config()


def runs_dir() -> Path:
    return resolve(base_config()["run"]["runs_dir"])


def list_runs(require: str) -> list[Path]:
    d = runs_dir()
    if not d.exists():
        return []
    return sorted([p for p in d.iterdir() if (p / require).exists()], key=lambda p: p.stat().st_mtime, reverse=True)


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_label(p: Path) -> str:
    tag = p.name.split("-", 2)[-1] if p.name.count("-") >= 2 else ""
    stamp = p.name[:15]
    try:
        pretty = pd.to_datetime(stamp, format="%Y%m%d-%H%M%S").strftime("%d %b %H:%M:%S")
    except ValueError:
        pretty = stamp
    return f"{pretty} · {tag}" if tag else pretty


ROOT = ROOT
