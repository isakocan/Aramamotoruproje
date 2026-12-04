"""Ekran 2 – Workflow Runner & Agent Monitor: doğal dille görev, ana ajanın soruları, canlı ajan izleme."""
import html
import json
import threading

import pandas as pd
import plotly.express as px
import streamlit as st

from gui.common import STATUS_ICON, STATUS_TR, base_config, list_runs, read_jsonl, run_label, setup
from src.agents.orchestrator import Session
from src.agents.state import TASKS, TASK_TITLES
from src.config import deep_merge

setup("🤖 Workflow Runner & Agent Monitor",
      "Görevi doğal dille yaz · ana ajan planı sunar, onayını ister, 6 görev ajanını tek tek çalıştırır")

ss = st.session_state
ss.setdefault("sess", None)
ss.setdefault("thread", None)

EXAMPLE = ("MüşteriYorumları veri setinde 1-5 yıldız tahmini yap. Decision Tree, k-NN ve Random Forest'ı karşılaştır, "
           "her yıldızdan 10.000 yorum kullan, outlier'ları tespit et ve sonuçları raporla.")

# ---------------- kenar çubuğu: çalıştırma ayarları ----------------
with st.sidebar:
    st.subheader("Çalıştırma ayarları")
    cfg0 = base_config()
    frac = st.select_slider("Veri oranı", options=[0.1, 0.5, 1.0], value=cfg0["run"]["data_fraction"],
                            format_func=lambda x: f"%{int(x * 100)}")
    models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "nvidia/nemotron-3-ultra-550b-a55b"]
    main_model = st.selectbox("Ana ajan modeli", models, index=0)
    st.caption("Görev ajanları: " + cfg0["llm"]["model"].split("/")[-1])
    st.markdown("**Görev ajanları**")
    enabled = {k: st.toggle(t, value=cfg0["agents"]["enabled"][k], key=f"en_{k}") for k, t in TASKS}
    off = [t for k, t in TASKS if not enabled[k]]
    if off:
        st.caption("Kapalı: " + ", ".join(off) + ". Outlier Detection kapalıysa eğitim temizlenmemiş veriyle yapılır; "
                   "1–3 veya 5 kapalıysa sonraki ajanlar onların çıktısı olmadan çalışamaz.")
    running = ss.thread is not None and ss.thread.is_alive()
    if st.button("🆕 Yeni iş akışı", width="stretch", help="Mevcut sohbeti bırakıp yenisini başlatır"):
        ss.sess, ss.thread = None, None
        st.rerun()
    if ss.sess and ss.sess.state.run_dir:
        st.caption(f"Run klasörü: `{ss.sess.state.run_dir.name}`")


def make_session() -> Session:
    cfg = deep_merge(base_config(), {"run": {"data_fraction": frac}, "llm": {"main_model": main_model},
                                     "agents": {"enabled": enabled}})
    return Session(cfg)


# ---------------- kullanıcı mesajı ----------------
msg = st.chat_input("Görevini ya da ana ajana cevabını yaz…")
if msg:
    s = ss.sess
    if s is not None and s.state.question is not None:
        s.state.answers.put(msg)                       # bekleyen soruya cevap
    elif ss.thread is not None and ss.thread.is_alive():
        st.toast("Ana ajan hâlâ çalışıyor, bitince yazabilirsin.")
    else:
        if s is None:
            ss.sess = s = make_session()
        ss.thread = threading.Thread(target=s.send, args=(msg,), daemon=True)
        ss.thread.start()


# ---------------- ortak çizim ----------------
def status_from_events(events):
    status = {k: "pending" for k, _ in TASKS}
    dur, current = {}, None
    for e in events:
        if e["kind"] == "start":
            status[e["to"]] = "running"
            current = e["to"]
        elif e["kind"] == "report":
            status[e["agent"]] = e.get("status", "done")
            dur[e["agent"]] = round(dur.get(e["agent"], 0) + e.get("seconds", 0), 1)
            current = None
    return status, dur, current


def render(events, llm_calls, status, durations, current, question, live):
    cols = st.columns(6)
    for i, (k, title) in enumerate(TASKS):
        stt = status.get(k, "pending")
        d = f" · {durations[k]} sn" if k in durations else ""
        cols[i].markdown(
            f'<div class="agent {stt}"><div class="n">AJAN {i + 1}</div><div class="t">{title}</div>'
            f'<div class="st">{STATUS_ICON.get(stt, "")} {STATUS_TR.get(stt, stt)}{d}</div></div>',
            unsafe_allow_html=True)
    done = sum(v == "done" for v in status.values())
    active = sum(v != "disabled" for v in status.values()) or 1
    label = f"Şu an çalışan: **{TASK_TITLES[current]}**" if current else (
        "✋ Ana ajan senin cevabını bekliyor" if question else ("Ana ajan düşünüyor…" if live else "Boşta"))
    st.progress(done / active, text=f"{done}/{active} görev tamamlandı · {label}")

    left, right = st.columns([5, 6])
    with left:
        st.markdown("##### 💬 Sen ↔ Ana ajan")
        box = st.container(height=560)
        for e in events:
            if e["kind"] == "user":
                box.chat_message("user").markdown(e["content"])
            elif e["kind"] == "question":
                box.chat_message("assistant", avatar="🤖").markdown(
                    '<div style="white-space:pre-wrap"><b>Soru:</b> ' + html.escape(e["content"]) + "</div>",
                    unsafe_allow_html=True)
            elif e["kind"] == "answer":
                box.chat_message("user").markdown(e["content"])
            elif e["kind"] == "final":
                box.chat_message("assistant", avatar="🤖").markdown(e["content"])
        if question:
            box.warning("Cevabını aşağıdaki kutuya yaz (ör. *evet*, *hayır*).")
    with right:
        st.markdown("##### 🔁 Ana ajan ↔ Görev ajanları")
        box = st.container(height=560)
        for e in events:
            k = e["kind"]
            if k == "start":
                box.markdown(f'<div class="msg start"><div class="h">{e["time"]} · ana ajan → '
                             f'<b>{TASK_TITLES.get(e["to"], e["to"])}</b> · deneme {e.get("attempt", 1)}</div>'
                             f'{e["content"]}</div>', unsafe_allow_html=True)
            elif k == "tool_call":
                box.caption(f'{e["time"]} · 🛠️ {TASK_TITLES.get(e["agent"], e["agent"])} → `{e["content"]}`')
            elif k == "report":
                icon = STATUS_ICON.get(e.get("status"), "")
                box.markdown(f'<div class="msg report"><div class="h">{e["time"]} · '
                             f'<b>{TASK_TITLES.get(e["agent"], e["agent"])}</b> → ana ajan · {icon} '
                             f'{STATUS_TR.get(e.get("status"), "")} · {e.get("seconds", "")} sn</div></div>',
                             unsafe_allow_html=True)
                with box.expander("Rapor ve tool sonucu", expanded=False):
                    st.markdown(e["content"])
                    try:
                        st.json(json.loads(e.get("tool_result") or "{}"), expanded=False)
                    except ValueError:
                        st.code(e.get("tool_result", ""))
            elif k == "refused":
                box.markdown(f'<div class="msg refused"><div class="h">{e["time"]} · kural engeli</div>'
                             f'{e["content"]}</div>', unsafe_allow_html=True)
            elif k == "config":
                box.markdown(f'<div class="msg config"><div class="h">{e["time"]} · parametre değişti</div>'
                             f'<code>{e["content"]}</code></div>', unsafe_allow_html=True)
            elif k == "error":
                with box.expander(f'⚠️ {e["time"]} hata ({e["agent"]})'):
                    st.code(e["content"])

    st.markdown("##### 🧠 LLM çağrıları")
    if not llm_calls:
        st.caption("Henüz LLM çağrısı yok.")
        return
    df = pd.DataFrame([{
        "#": i + 1, "saat": c["time"][11:], "ajan": c["agent"], "süre (sn)": c["duration_s"],
        "mesaj": c["n_messages"], "girdi token": c.get("input_tokens"), "çıktı token": c.get("output_tokens"),
        "cevap": ", ".join(t["name"] for t in (c.get("answer") or {}).get("tool_calls", [])) or
                 str((c.get("answer") or {}).get("content", ""))[:80],
    } for i, c in enumerate(llm_calls)])
    a, b = st.columns([3, 2])
    agg = df.groupby("ajan").agg(çağrı=("#", "count"), toplam_sn=("süre (sn)", "sum")).reset_index()
    order = ["main_agent"] + [k for k, _ in TASKS]
    agg["o"] = agg["ajan"].map({k: i for i, k in enumerate(order)})
    agg = agg.sort_values("o").drop(columns="o")
    fig = px.bar(agg, x="ajan", y="çağrı", text="çağrı", color_discrete_sequence=["#257de0"], height=260,
                 title=f"Toplam {len(df)} çağrı · {df['süre (sn)'].sum():.1f} sn")
    fig.update_layout(margin=dict(t=40, b=10), xaxis_title="", bargap=0.35)
    b.plotly_chart(fig, width="stretch")
    a.dataframe(df, hide_index=True, width="stretch", height=260)
    with st.expander("Bir LLM çağrısının içeriği (gönderilen mesajlar ve gelen cevap)"):
        i = st.number_input("Çağrı #", 1, len(llm_calls), len(llm_calls)) - 1
        c = llm_calls[i]
        st.caption(f'{c["agent"]} · {c["duration_s"]} sn · sunulan tool\'lar: {", ".join(c.get("tools_offered", []))}')
        st.json({"messages_sent": c["messages_sent"], "answer": c["answer"]}, expanded=1)


# ---------------- canlı izleme (saniyede bir yenilenir) ----------------
@st.fragment(run_every=1.0)
def live_monitor():
    s = ss.sess
    live = ss.thread is not None and ss.thread.is_alive()
    stt = s.state
    render(list(stt.events), list(stt.llm_calls), dict(stt.status), dict(stt.durations), stt.current,
           stt.question, live)


if ss.sess is not None:
    live_monitor()
else:
    st.info(f"**Başlamak için** aşağıya görevini yaz. Örnek:\n\n> {EXAMPLE}")
    runs = list_runs("workflow_log.jsonl")
    if runs:
        with st.expander("📂 Geçmiş bir ajan çalıştırmasını görüntüle", expanded=True):
            r = st.selectbox("Çalıştırma", runs, format_func=run_label)
            events = read_jsonl(r / "workflow_log.jsonl")
            calls = read_jsonl(r / "llm_calls.jsonl")
            status, dur, current = status_from_events(events)
            render(events, calls, status, dur, None, None, False)
