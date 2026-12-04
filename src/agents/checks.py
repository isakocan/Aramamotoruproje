"""Final cevap kontrolleri: raporlardaki sayılar tool'lardan gelmeli (PDF 2.6)."""
from __future__ import annotations

import json
import re

NUM_RE = re.compile(r"(?<![\w.])(\d+[.,]\d+)(?![\w])")


def _collect(obj, out: set):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect(k, out) if isinstance(k, (int, float)) else None
            _collect(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, out)
    elif isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.add(float(m))


def reported_numbers(results: list[dict]) -> set[float]:
    out: set[float] = set()
    for r in results:
        _collect(r, out)
    return out


def _supported(token: str, known: set[float], percent: bool = False, gb: bool = False) -> bool:
    cands = []
    if "," in token:                       # Türkçe ondalık: 0,55
        cands.append(token.replace(",", "."))
    else:
        cands.append(token)
        a, b = token.split(".")
        if len(b) == 3:                     # Türkçe binlik: 10.000
            cands.append(a + b)
    for c in cands:
        x = float(c)
        d = len(c.split(".")[1]) if "." in c else 0
        tol = 0.5 * 10 ** (-d) + 1e-9
        for v in known:
            if abs(x - v) <= tol or (percent and abs(x - 100 * v) <= tol) or \
                    (gb and (abs(x - v / 1000) <= tol or abs(x - v / 1024) <= tol)):
                return True
    return False


def unsupported_numbers(text: str, known: set[float]) -> list[str]:
    text = str(text)
    bad = []
    for m in NUM_RE.finditer(text):
        around = text[max(0, m.start() - 1):m.end() + 2]
        gb = text[m.end():m.end() + 4].strip().upper().startswith("GB")
        if not _supported(m.group(1), known, percent="%" in around, gb=gb):
            bad.append(m.group(1))
    return bad


def make_number_check(get_results, who: str, max_rejections: int = 3):
    """Final cevaptaki sayılar tool sonuçlarında yoksa cevabı reddeder. Model aynı hatayı tekrarlarsa
    `max_rejections` denemeden sonra kabul eder; doğrulanamayan sayılar arayüzde ayrıca işaretlenir."""
    rejections = {"n": 0}

    def numbers_come_from_tools(final_answer, memory, agent=None) -> bool:
        bad = unsupported_numbers(final_answer, reported_numbers(get_results()))
        if bad and rejections["n"] < max_rejections:
            rejections["n"] += 1
            raise ValueError(
                f"{who}: these numbers do not appear in any tool result: {bad[:8]}. Every number must be copied from "
                "the tool results / reports. Do NOT resend the same answer: rewrite it and delete every sentence that "
                "contains these numbers (do not call other tools for this).")
        return True
    return numbers_come_from_tools


def make_tool_used_check(get_results, n_before: int):
    def tools_were_called(final_answer, memory, agent=None) -> bool:
        new = get_results()[n_before:]
        if not any(r.get("status") in ("ok", "flagged") for r in new):
            raise ValueError("You have not obtained a successful tool result yet. Call your tools (do not write code "
                             "and do not describe hypothetical results), then report.")
        return True
    return tools_were_called


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
