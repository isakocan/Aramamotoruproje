"""Terminalden ana ajanla konuşma.

    python -m src.agents.cli                         # etkileşimli
    python -m src.agents.cli --auto "evet" "evet"    # soruları hazır cevaplarla geç (deney/test için)
"""
from __future__ import annotations

import argparse

from ..config import load_config
from .orchestrator import Session

DEFAULT_TASK = ("MüşteriYorumları veri setinde 1-5 yıldız tahmini yap. Decision Tree, k-NN ve Random Forest'ı "
                "karşılaştır, her yıldızdan 10.000 yorum kullan, outlier'ları tespit et ve karşılaştırmayı raporla.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--fraction", type=float, default=None)
    ap.add_argument("--auto", nargs="*", default=None, help="sırayla verilecek hazır cevaplar")
    ap.add_argument("--followup", nargs="*", default=[], help="iş bitince gönderilecek takip mesajları")
    a = ap.parse_args()
    cfg = load_config(overrides={"run": {"data_fraction": a.fraction}} if a.fraction else None)

    answers = list(a.auto) if a.auto is not None else None

    def ask(q):
        print(f"\n[ANA AJAN SORUYOR] {q}")
        if answers is not None:
            ans = answers.pop(0) if answers else "evet"
            print(f"[OTOMATİK CEVAP] {ans}")
            return ans
        return input("> ")

    sess = Session(cfg, ask_fn=ask)
    st = sess.state
    print("run:", st.run_dir)
    for msg in [a.task, *a.followup]:
        print(f"\n[KULLANICI] {msg}")
        ans = sess.send(msg)
        print(f"\n[ANA AJAN] {ans}")
    print("\ndurum:", st.status, "| süreler:", st.durations, "| LLM çağrısı:", len(st.llm_calls))


if __name__ == "__main__":
    main()
