"""Ekran 3 – Results & Analysis: algoritmaların yan yana karşılaştırması, grafikler, örnekler, dışa aktarma."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from gui.common import ALGO_COLORS, ROOT, kpi, list_runs, run_label, setup
from src import figures
from src.tools.evaluation import tree_rules
from src.workspace import read_json

setup("📈 Results & Analysis", "Decision Tree (baseline) · k-NN (alternatif) · Random Forest (gelişmiş) — aynı veri, aynı ölçütler")

runs = list_runs("06_results.json")
if not runs:
    st.info("Henüz sonuç yok. Workflow Runner ekranından bir iş akışı çalıştır.")
    st.stop()

run = st.selectbox("Sonuçları gösterilecek çalıştırma", runs, format_func=run_label)
R = read_json(run / "06_results.json")
T = read_json(run / "05_training.json")
reports = {p.stem: read_json(p) for p in (run / "reports").glob("*.json")}
M = R["metrics"]
keys = list(M)
best = R["best_by_macro_f1"]

# ---------------- özet kartları ----------------
cols = st.columns(len(keys) + 1)
for c, k in zip(cols, keys):
    m = M[k]
    tag = ' <span class="badge best">en iyi</span>' if k == best else ""
    c.markdown(f'<div class="kpi" style="border-top:4px solid {ALGO_COLORS[k]}"><div class="l">{m["role"]} · '
               f'{m["display_name"]}{tag}</div><div class="v">{m["macro_f1"]:.3f}</div>'
               f'<div class="s">macro-F1 · accuracy {m["accuracy"]:.3f} · ±1★ {m["within_one_star"]:.0%}</div></div>',
               unsafe_allow_html=True)
o = reports.get("04_outlier_detection", {})
kpi(cols[-1], "Test seti", f'{R["test_records"]:,}'.replace(",", "."),
    f'eğitim {T["train_records"]:,} · outlier: {o.get("decision", "—")} ({o.get("removed", 0)})'.replace(",", "."))
st.write("")

tabs = st.tabs(["Karşılaştırma", "Confusion matrix", "Süre & bellek", "Anlamlılık & CV", "Örnek tahminler",
                "Veri akışı", "Deneyler", "Dışa aktar", "Karar ağacı"])

with tabs[0]:
    rows = []
    for k in keys:
        m = M[k]
        rows.append({"Algoritma": m["display_name"], "Rol": m["role"], "Accuracy": m["accuracy"],
                     "Macro P": m["macro_precision"], "Macro R": m["macro_recall"], "Macro F1": m["macro_f1"],
                     "±1★ doğruluk": m["within_one_star"], "Ort. hata (★)": m["mean_abs_error_stars"],
                     "CV F1 (ort ± ss)": f'{m["cv_mean"]:.3f} ± {m["cv_std"]:.3f}',
                     "Eğitim (sn)": m["train_seconds"], "Tahmin (sn)": m["predict_seconds"],
                     "Bellek (MB)": m["peak_memory_mb"], "En iyi parametre": json.dumps(m["best_params"])})
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch")
    a, b = st.columns(2)
    long = table.melt(id_vars="Algoritma", value_vars=["Accuracy", "Macro P", "Macro R", "Macro F1"])
    fig = px.bar(long, x="variable", y="value", color="Algoritma", barmode="group", text_auto=".3f",
                 color_discrete_sequence=[ALGO_COLORS[k] for k in keys], title="Test seti kalite ölçütleri",
                 labels={"variable": "", "value": ""})
    fig.update_traces(textposition="outside", textangle=0, textfont_size=10)
    fig.update_layout(bargap=0.25, legend_title_text="", yaxis_range=[0, long["value"].max() * 1.2])
    a.plotly_chart(fig, width="stretch")
    pc = pd.DataFrame([{"Algoritma": M[k]["display_name"], "Yıldız": f"{s}★", "F1": M[k]["per_class_f1"][str(s)]}
                       for k in keys for s in range(1, 6)])
    fig = px.line(pc, x="Yıldız", y="F1", color="Algoritma", markers=True, title="Yıldız bazında F1",
                  color_discrete_sequence=[ALGO_COLORS[k] for k in keys])
    fig.update_traces(line_width=2, marker_size=9)
    fig.update_layout(yaxis_range=[0, 1], legend_title_text="")
    b.plotly_chart(fig, width="stretch")
    st.caption("Uç yıldızlar (1★, 5★) en kolay; 2★–4★ arası komşu sınıflar metinden ayırt edilmesi en zor olanlar.")

with tabs[1]:
    norm = st.toggle("Satır bazında normalize et", value=True)
    cols = st.columns(len(keys))
    for c, k in zip(cols, keys):
        cm = np.array(M[k]["confusion_matrix"], dtype=float)
        z = cm / cm.sum(1, keepdims=True) if norm else cm
        fig = go.Figure(go.Heatmap(z=z, x=[f"{i}★" for i in range(1, 6)], y=[f"{i}★" for i in range(1, 6)],
                                   colorscale="Blues", zmin=0, text=np.round(z, 2 if norm else 0),
                                   texttemplate="%{text}", showscale=False,
                                   hovertemplate="gerçek %{y} → tahmin %{x}: %{z:.2f}<extra></extra>"))
        fig.update_layout(title=M[k]["display_name"], height=360, yaxis_autorange="reversed",
                          xaxis_title="tahmin", yaxis_title="gerçek", margin=dict(t=40, b=10))
        c.plotly_chart(fig, width="stretch")

with tabs[2]:
    a, b, c = st.columns(3)
    for col, f, t in [(a, "train_seconds", "Grid search + CV süresi (sn)"), (b, "predict_seconds", "10k test tahmini (sn)"),
                      (c, "peak_memory_mb", "Tepe bellek (MB)")]:
        d = pd.DataFrame({"Algoritma": [M[k]["display_name"] for k in keys], "v": [M[k][f] for k in keys]})
        fig = px.bar(d, x="v", y="Algoritma", orientation="h", text="v", color="Algoritma",
                     color_discrete_sequence=[ALGO_COLORS[k] for k in keys], title=t, height=280)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="", bargap=0.4, margin=dict(t=40, b=10))
        col.plotly_chart(fig, width="stretch")
    st.markdown("**Neden farklı?** k-NN eğitimde hiçbir şey öğrenmez (anında biter) ama tahminde her test yorumunu "
                "tüm eğitim yorumlarıyla karşılaştırır → tahmin yavaş, bellek yüksek. Ağaçlar eğitimde yavaş, tahminde hızlı.")

with tabs[3]:
    sig = pd.DataFrame(R["significance"]).rename(columns={"a": "A", "b": "B", "t": "t", "p_value": "p",
                                                          "significant": "anlamlı (α=0.05)", "better": "daha iyi"})
    st.markdown("**Düzeltilmiş resampled t-testi** (Nadeau & Bengio) — 5-fold CV macro-F1 skorları üzerinde, eşleştirilmiş")
    st.dataframe(sig, hide_index=True, width="stretch")
    folds = pd.DataFrame([{"Algoritma": T["algorithms"][k]["display_name"], "Fold": i + 1, "F1": s}
                          for k in keys for i, s in enumerate(T["algorithms"][k]["cv_fold_scores"])])
    fig = px.line(folds, x="Fold", y="F1", color="Algoritma", markers=True, title="CV fold skorları (macro-F1)",
                  color_discrete_sequence=[ALGO_COLORS[k] for k in keys])
    fig.update_traces(line_width=2, marker_size=9)
    fig.update_layout(legend_title_text="", xaxis_dtick=1)
    st.plotly_chart(fig, width="stretch")
    gs = pd.DataFrame([{"Algoritma": T["algorithms"][k]["display_name"], "Parametre": json.dumps(g["params"]),
                        "CV F1": g["mean"]} for k in keys for g in T["algorithms"][k]["grid_scores"]])
    st.markdown("**Grid search sonuçları**")
    st.dataframe(gs, hide_index=True, width="stretch")

with tabs[4]:
    ex = pd.DataFrame(R["examples"])
    ex = ex.rename(columns={"text": "Yorum", "true": "Gerçek ★", **{k: M[k]["display_name"] for k in keys}})
    st.markdown(f"En iyi modelin ({M[best]['display_name']}) doğru ve yanlış bildiği örnekler")
    st.dataframe(ex, hide_index=True, width="stretch")
    pp = run / "06_predictions.parquet"
    if pp.exists():
        P = pd.read_parquet(pp)
        st.markdown("**Tüm test tahminlerinde ara**")
        f1, f2 = st.columns([1, 3])
        star = f1.selectbox("Gerçek yıldız", ["hepsi", 1, 2, 3, 4, 5])
        q = f2.text_input("Metin içinde", "")
        sub = P if star == "hepsi" else P[P.star == star]
        if q:
            sub = sub[sub.text.str.contains(q, case=False, regex=False)]
        st.dataframe(sub.head(300).rename(columns={k: M[k]["display_name"] for k in keys}), hide_index=True,
                     width="stretch", height=360)

with tabs[5]:
    st.markdown("Her görev ajanının ürettiği rapor (tool çıktıları)")
    for name, rep in sorted(reports.items()):
        with st.expander(name):
            st.json(rep, expanded=False)
    if "04_outlier_detection" in reports and reports["04_outlier_detection"].get("examples"):
        st.markdown("**Outlier örnekleri**")
        st.dataframe(pd.DataFrame(reports["04_outlier_detection"]["examples"]), hide_index=True, width="stretch")

with tabs[6]:
    exp = ROOT / "experiments"
    if not (exp / "summary.json").exists():
        st.info("Performans deneyleri henüz çalıştırılmadı:  `python -m src.experiments`")
    else:
        S = read_json(exp / "summary.json")
        st.caption(f"Deneyler: {S.get('created', '')}")
        for fig_name, title in S.get("figures", {}).items():
            p = exp / fig_name
            if p.exists():
                st.markdown(f"**{title}**")
                st.image(str(p))
        for name, rows in S.get("tables", {}).items():
            st.markdown(f"**{name}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with tabs[7]:
    st.markdown("Rapora koymak için tabloları, ham sonuçları ve grafikleri indir.")
    a, b, c = st.columns(3)
    a.download_button("📄 Sonuçlar (JSON)", json.dumps(R, ensure_ascii=False, indent=2), "results.json",
                      "application/json", width="stretch")
    b.download_button("📊 Karşılaştırma tablosu (CSV)", table.to_csv(index=False).encode("utf-8"), "comparison.csv",
                      "text/csv", width="stretch")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, fn in figures.ALL.items():
            z.writestr(f"{name}.png", figures.to_png(fn(R)))
        z.writestr("comparison.csv", table.to_csv(index=False))
        z.writestr("results.json", json.dumps(R, ensure_ascii=False, indent=2))
    c.download_button("🖼️ Tüm grafikler (PNG, zip)", buf.getvalue(), f"figures_{Path(run).name}.zip", "application/zip",
                      width="stretch")
    st.markdown("**Önizleme**")
    g = st.columns(2)
    for i, (name, fn) in enumerate(figures.ALL.items()):
        g[i % 2].image(figures.to_png(fn(R)), caption=name)

with tabs[8]:
    st.markdown("Eğitilmiş **Decision Tree**'nin ilk seviyeleri (öğrenilen kurallar). `w:` kelime n-gramı, `c:` karakter "
                "n-gramı (TF-IDF ağırlığı), `hc_` el yapımı öznitelik. `c:iad <= 0.012` → yorumda pratikte *iad(e)* geçmiyor.")
    depth = st.slider("Gösterilecek derinlik", 1, 5, 3)
    tr = tree_rules(str(run), depth)
    if tr["status"] != "ok":
        st.info(tr["error"])
    else:
        st.caption(f'Ağacın tamamı: derinlik {tr["tree_depth"]}, {tr["leaves"]:,} yaprak'.replace(",", "."))
        a, b = st.columns([3, 2])
        a.code(tr["rules"], language=None)
        imp = pd.DataFrame(tr["top_features"])
        fig = px.bar(imp[::-1], x="importance", y="feature", orientation="h", color_discrete_sequence=[ALGO_COLORS["decision_tree"]],
                     title="En önemli 10 öznitelik", height=420)
        fig.update_layout(xaxis_title="önem (Gini)", yaxis_title="", margin=dict(t=40, b=10))
        b.plotly_chart(fig, width="stretch")
