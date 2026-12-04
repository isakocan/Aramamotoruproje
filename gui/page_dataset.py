"""Ekran 1 – Dataset Manager: istatistikler, dağılımlar, filtreleme ve örnek kayıtlar."""
import collections
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from gui.common import STAR_COLORS, base_config, kpi, setup
from src.text_utils import EMOJI_RE, STOPWORDS, TR_CHARS_RE, normalize_text
from src.tools.transformation import download_raw, load_raw

setup("📊 Dataset Manager", "MüşteriYorumları · Hepsiburada + Trendyol Türkçe ürün yorumları · 1–5 yıldız")


@st.cache_data(show_spinner="Veri yükleniyor…")
def load() -> pd.DataFrame:
    cfg = base_config()
    download_raw(cfg)
    df = load_raw(cfg)
    df["star"] = df["label"] + 1
    df["text"] = df["text"].astype(str)
    df["clean"] = [normalize_text(t) for t in df["text"]]
    df["words"] = df["clean"].str.split().str.len()
    df["chars"] = df["text"].str.len()
    df["emoji"] = df["text"].str.count(EMOJI_RE.pattern)
    df["exclaim"] = df["text"].str.count("!")
    df["tr_chars"] = df["text"].str.contains(TR_CHARS_RE)
    return df


df = load()
dup_mask = df["clean"].duplicated(keep=False)
conflict = df[dup_mask].groupby("clean")["star"].nunique()

c = st.columns(5)
kpi(c[0], "Kayıt", f"{len(df):,}".replace(",", "."), "train + valid + test")
kpi(c[1], "Sınıf", "5", "1★ … 5★")
kpi(c[2], "Ortanca uzunluk", f"{int(df.words.median())} kelime", f"{int(df.chars.median())} karakter")
kpi(c[3], "Tekrarlı satır", f"{int(dup_mask.sum()):,}".replace(",", "."), f"{int((conflict > 1).sum())} metin farklı yıldızlı")
kpi(c[4], "Farklı kelime", f"{len(set(w for t in df.clean for w in t.split())):,}".replace(",", "."), "yazım hataları + ekler")

st.write("")
tab1, tab2, tab3, tab4 = st.tabs(["Dağılımlar", "Kelimeler", "Veri kalitesi", "Keşfet & filtrele"])

with tab1:
    a, b = st.columns(2)
    counts = df.groupby(["star", "source_split"]).size().reset_index(name="n")
    fig = px.bar(counts, x="star", y="n", color="source_split", barmode="stack",
                 color_discrete_sequence=["#257de0", "#f47230", "#00b894"],
                 labels={"star": "Yıldız", "n": "Yorum sayısı", "source_split": "Kaynak parça"},
                 title="Yıldız dağılımı (dengesiz: 4–5★ ağırlıklı)")
    fig.update_layout(bargap=0.35, legend_title_text="")
    a.plotly_chart(fig, width="stretch")
    fig = px.box(df[df.words <= 80], x="star", y="words", color="star", color_discrete_map=STAR_COLORS,
                 labels={"star": "Yıldız", "words": "Kelime sayısı"}, title="Yorum uzunluğu (≤ 80 kelime gösteriliyor)")
    fig.update_layout(showlegend=False)
    b.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    by = df.groupby("star").agg(emoji=("emoji", lambda s: (s > 0).mean() * 100),
                                exclaim=("exclaim", lambda s: (s > 0).mean() * 100)).reset_index()
    fig = px.bar(by.melt("star"), x="star", y="value", color="variable", barmode="group",
                 color_discrete_map={"emoji": "#6a4ce2", "exclaim": "#f2a600"},
                 labels={"star": "Yıldız", "value": "% yorum", "variable": ""},
                 title="Emoji ve ünlem içeren yorum oranı")
    a.plotly_chart(fig, width="stretch")
    fig = px.histogram(df[df.words <= 60], x="words", nbins=60, color_discrete_sequence=["#257de0"],
                       labels={"words": "Kelime sayısı"}, title="Uzunluk histogramı")
    fig.update_layout(yaxis_title="Yorum sayısı", bargap=0.08)
    b.plotly_chart(fig, width="stretch")

with tab2:
    st.caption("Her yıldızda en sık geçen kelimeler (stopword ve 3 harften kısa kelimeler hariç)")
    cols = st.columns(5)
    tok = re.compile(r"[a-zçğıöşü]+")
    for i, s in enumerate(range(1, 6)):
        cnt = collections.Counter(w for t in df.loc[df.star == s, "clean"] for w in tok.findall(t)
                                  if len(w) > 3 and w not in STOPWORDS)
        top = pd.DataFrame(cnt.most_common(12), columns=["kelime", "n"])
        fig = px.bar(top[::-1], x="n", y="kelime", orientation="h", color_discrete_sequence=[STAR_COLORS[s]],
                     title=f"{s}★")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="", yaxis_title="")
        cols[i].plotly_chart(fig, width="stretch")

with tab3:
    raw = df["text"]
    issues = pd.DataFrame([
        ("Aynı metin, farklı yıldız (çelişkili tekrar)", int((conflict > 1).sum()), "Filtering: hepsi atılır"),
        ("Tam tekrar eden satır", int(dup_mask.sum()), "Filtering: biri kalır"),
        ("2 kelimeden kısa yorum", int((df.words < 2).sum()), "Filtering: atılır (min_words)"),
        ("Türkçe karakter içermeyen (≥5 kelime)", int(((~df.tr_chars) & (df.words >= 5)).sum()), "Feature: karakter n-gram"),
        ("Python lower() hatası riski taşıyan 'İ'", int(raw.str.contains("İ").sum()), "Transformation: Türkçe küçük harf"),
        ("Küçük 'n' ile biten metin (kaynak hatası)", int(raw.str.endswith("n").sum()), "Kaynakta baş/son 'n' silinmiş"),
        ("Küçük 'n' ile başlayan metin", int(raw.str.startswith("n").sum()), "Kaynakta baş/son 'n' silinmiş"),
        ("Boş metin", int((raw.str.strip() == "").sum()), "—"),
    ], columns=["Bulgu", "Sayı", "Hangi ajan / nasıl ele alınıyor"])
    st.dataframe(issues, hide_index=True, width="stretch")
    st.info("Kaynak hatası: 103.920 yorumun yalnızca birkaçı küçük **n** ile bitiyor, hiçbiri **n** ile başlamıyor. "
            "Türkçede *ürün, için, alın* gibi kelimeler çok yaygın olduğundan bu, veri hazırlanırken baştaki/sondaki 'n' "
            "harflerinin silindiğini gösteriyor ('güzel ürü').")

with tab4:
    f1, f2, f3, f4 = st.columns([2, 2, 2, 3])
    stars = f1.multiselect("Yıldız", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    split = f2.multiselect("Kaynak parça", ["train", "valid", "test"], default=["train", "valid", "test"])
    lo, hi = f3.slider("Kelime sayısı", 1, int(df.words.max()), (1, 100))
    q = f4.text_input("Metinde ara", placeholder="ör. kargo, iade, tavsiye")
    m = df.star.isin(stars) & df.source_split.isin(split) & df.words.between(lo, hi)
    if q:
        m &= df.clean.str.contains(normalize_text(q), regex=False)
    sub = df[m]
    st.caption(f"{len(sub):,} yorum eşleşti".replace(",", "."))
    if len(sub):
        d = sub.star.value_counts().sort_index().reset_index()
        fig = px.bar(d, x="star", y="count", color="star", color_discrete_map=STAR_COLORS, height=220,
                     labels={"star": "Yıldız", "count": "Yorum"})
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10), bargap=0.4)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(sub.sample(min(200, len(sub)), random_state=0)[["star", "text", "words", "source_split"]]
                     .rename(columns={"star": "★", "text": "Yorum", "words": "Kelime", "source_split": "Parça"}),
                     hide_index=True, width="stretch", height=420)
