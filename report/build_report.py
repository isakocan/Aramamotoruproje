"""Raporu üretir: template.html + experiments/summary.json + ajan günlükleri → report.html → report.pdf

    python report/build_report.py [--agents-run runs/<...>]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import MAIN_PROMPT  # noqa: E402
from src.agents.task_agents import COMMON_RULES, PROMPTS  # noqa: E402
from src.workspace import load_run_config  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
E = html.escape


def table(rows: list[dict], cols: list[tuple[str, str]] | None = None, fmt=None) -> str:
    if not rows:
        return "<p><i>(no data)</i></p>"
    cols = cols or [(k, k) for k in rows[0]]
    out = ["<table><thead><tr>" + "".join(f"<th>{E(h)}</th>" for _, h in cols) + "</tr></thead><tbody>"]
    for r in rows:
        cells = []
        for k, _ in cols:
            v = r.get(k, "")
            if fmt and k in fmt and v not in ("", None):
                v = fmt[k](v)
            cells.append(f"<td>{E(str(v if v is not None else '–'))}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(out) + "</tbody></table>"


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def short(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + " …"


def llm_example(run: Path) -> str:
    """Filtering ajanının ilk LLM çağrısı (görev → tool çağrısı) ve son çağrısı (tool sonucu → rapor), kısaltılmış."""
    calls = [c for c in jl(run / "llm_calls.jsonl") if c["agent"] == "filtering"]
    if not calls:
        return "<p>(no calls)</p>"

    def text(m):
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        return " ".join(str(c).split())

    parts = []
    for c, keep in ((calls[0], None), (calls[-1], 1)):
        msgs = c["messages_sent"]
        lines = [f"# LLM call · agent={c['agent']} · {c['duration_s']} s · tokens in/out "
                 f"{c.get('input_tokens')}/{c.get('output_tokens')} · tools offered: {', '.join(c.get('tools_offered', []))}"]
        if keep is None:
            for m in msgs:
                lines.append(f"[{m.get('role')}] {short(text(m), 230 if m.get('role') == 'system' else 330)}")
        else:
            lines.append(f"[… {len(msgs) - keep} earlier messages: system prompt, task, tool call …]")
            for m in msgs[-keep:]:
                lines.append(f"[{m.get('role')}] {short(text(m), 420)}")
        a = c["answer"] or {}
        for t in a.get("tool_calls") or []:
            args = json.dumps(t["arguments"], ensure_ascii=False)
            lines.append(f"[LLM answer → tool call] {t['name']}({short(args, 420)})")
        if not a.get("tool_calls"):
            lines.append(f"[LLM answer] {short(a.get('content'), 300)}")
        parts.append("\n".join(lines))
    return "<pre class='log'>" + E("\n\n".join(parts)) + "</pre>"


def dialogue(run: Path) -> str:
    out = []
    for e in jl(run / "workflow_log.jsonl"):
        k = e["kind"]
        if k in ("user", "answer"):
            out.append(f"<p class='u'><b>User:</b> {E(e['content'])}</p>")
        elif k == "question":
            out.append(f"<p class='m'><b>Main agent (question):</b> {E(e['content'])}</p>".replace("\n", "<br>"))
        elif k == "final":
            out.append(f"<p class='m'><b>Main agent:</b> {E(short(e["content"], 650))}</p>".replace("\n", " "))
        elif k == "start":
            out.append(f"<p class='s'>→ start <b>{E(e.get('to', ''))}</b>: {E(short(e['content'], 110))}</p>")
        elif k == "report":
            out.append(f"<p class='s'>← report from <b>{E(e['agent'])}</b> ({e.get('status')}, {e.get('seconds')} s)</p>")
        elif k == "config":
            out.append(f"<p class='s'>⚙ update_config {E(e['content'])}</p>")
        elif k == "refused":
            out.append(f"<p class='s'>✋ {E(short(e['content'], 200))}</p>")
    return "\n".join(out)


def prompts_block() -> str:
    main = MAIN_PROMPT.replace("{max_retries}", "2")
    task = "\n".join(f"{k}: {v}" for k, v in PROMPTS.items())
    return ("<pre class='prompt'>" + E(main.strip()) + "</pre>"
            "<p>Every task agent gets its own role line below followed by the same common rules:</p>"
            "<pre class='prompt'>" + E(task) + "\n" + E(COMMON_RULES.strip()) + "</pre>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents-run", default=None)
    a = ap.parse_args()
    S = json.loads((ROOT / "experiments" / "summary.json").read_text())
    T = S["tables"]
    run = Path(a.agents_run) if a.agents_run else Path(T["D. Agent run overview"][0]["run"])
    if not run.is_absolute():
        run = ROOT / "runs" / run.name
    assert load_run_config(run)["run"]["data_fraction"] == 1.0, run

    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    pct = lambda v: f"{int(float(v) * 100)}%"  # noqa: E731
    subs = {
        "PROMPTS": prompts_block(),
        "LLM_EXAMPLE": llm_example(run),
        "DIALOGUE": dialogue(run),
        "AGENT_RUN": run.name,
        "T_SCALING": table(T["A. Scaling: per algorithm"], [
            ("data_fraction", "data"), ("train_records", "train"), ("algorithm", "algorithm"),
            ("search_seconds", "grid+CV (s)"), ("fit_seconds_per_fold", "fit/fold (s)"),
            ("predict_seconds", "predict (s)"), ("peak_memory_mb", "peak MB"), ("best_params", "best param"),
            ("test_macro_f1", "test macro-F1"), ("test_accuracy", "test acc.")], {"data_fraction": pct}),
        "T_STEPS": table(T["A. Scaling: pipeline step times (s)"], [
            ("data_fraction", "data"), ("train_records", "train"), ("transformation", "1 transf."),
            ("filtering", "2 filter"), ("feature_extraction", "3 features"), ("outlier_detection", "4 detect"),
            ("outlier_apply", "4 apply"), ("algorithm_execution", "5 algorithms"), ("evaluation", "6 eval."),
            ("total", "total")], {"data_fraction": pct}),
        "T_AGENTS": table(T.get("A. Task agent time by data size (s)", []), [
            ("data_fraction", "data"), ("transformation", "1"), ("filtering", "2"), ("feature_extraction", "3"),
            ("outlier_detection", "4 (both calls)"), ("algorithm_execution", "5"), ("evaluation", "6"),
            ("user_wait_s", "waiting for user"), ("main_agent_total_s", "whole workflow")], {"data_fraction": pct}),
        "T_PARAMS": table(T["B. Main-parameter effect"], [
            ("algorithm", "algorithm"), ("parameter", "parameter"), ("value", "value"),
            ("test_macro_f1", "test macro-F1"), ("fit_seconds", "fit (s)"), ("predict_seconds", "predict (s)")]),
        "T_OUTLIER": table(T["C. Outlier step on/off"], [
            ("algorithm", "algorithm"), ("setting", "setting"), ("train_records", "train records"),
            ("test_macro_f1", "test macro-F1"), ("test_accuracy", "test acc."), ("fit_seconds", "fit (s)")]),
        "T_LLM": table(T["D. LLM calls per agent"], [
            ("agent", "agent"), ("calls", "LLM calls"), ("llm_seconds", "LLM time (s)"),
            ("agent_wall_seconds", "agent time (s)"), ("times_started", "starts"), ("input_tokens", "input tok."),
            ("output_tokens", "output tok."), ("argument_fixes", "arg. fixes")]),
        "T_LLM_META": table(T["D. Agent run overview"]),
        "T_SIG": table(T["E. Significance (corrected resampled t-test, 5-fold CV macro-F1)"], [
            ("a", "A"), ("b", "B"), ("t", "t"), ("p_value", "p"), ("significant", "significant (α=0.05)"),
            ("better", "better")]),
    }
    full = json.loads((Path(S["full_run"]) / "06_results.json").read_text())
    M = full["metrics"]
    subs["T_MAIN"] = table([{"alg": M[k]["display_name"], **M[k]} for k in M], [
        ("alg", "algorithm"), ("role", "role"), ("accuracy", "accuracy"), ("macro_precision", "macro P"),
        ("macro_recall", "macro R"), ("macro_f1", "macro-F1"), ("within_one_star", "±1★ acc."),
        ("mean_abs_error_stars", "MAE (★)"), ("best_params", "best params"), ("train_seconds", "grid+CV (s)"),
        ("predict_seconds", "predict (s)"), ("peak_memory_mb", "peak MB")],
        {k: f3 for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "within_one_star")})

    tpl = (HERE / "template.html").read_text(encoding="utf-8")
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: subs.get(m.group(1), m.group(0)), tpl)
    missing = re.findall(r"\{\{(\w+)\}\}", out)
    if missing:
        print("UYARI: doldurulmayan alanlar:", missing)
    (HERE / "report.html").write_text(out, encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={HERE / 'report.pdf'}", (HERE / "report.html").as_uri()],
                   check=True, capture_output=True)
    print("report/report.pdf yazıldı")


if __name__ == "__main__":
    main()
