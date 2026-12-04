"""İş akışının ortak durumu: run klasörü, config, onaylar, olay günlüğü (GUI bunu okur)."""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from ..workspace import new_run_dir, save_config

TASKS = [
    ("transformation", "Data Transformation"),
    ("filtering", "Data Filtering"),
    ("feature_extraction", "Feature Extraction"),
    ("outlier_detection", "Outlier Detection"),
    ("algorithm_execution", "Algorithm Execution"),
    ("evaluation", "Evaluation"),
]
TASK_TITLES = dict(TASKS)


@dataclass
class WorkflowState:
    cfg: dict
    run_dir: Path | None = None
    plan_approved: bool = False
    outlier_removal_approved: bool | None = None
    awaiting_review: bool = False
    status: dict = field(default_factory=lambda: {k: "pending" for k, _ in TASKS})
    durations: dict = field(default_factory=dict)
    attempts: dict = field(default_factory=lambda: {k: 0 for k, _ in TASKS})
    current: str | None = None
    events: list = field(default_factory=list)
    llm_calls: list = field(default_factory=list)
    tool_results: dict = field(default_factory=dict)
    # kullanıcıya soru sorma: GUI'de kuyruk, terminalde input(), testlerde hazır cevaplar
    ask_fn: Callable[[str], str] | None = None
    question: str | None = None
    answers: "queue.Queue[str]" = field(default_factory=queue.Queue)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def ensure_run_dir(self, tag: str = "agents") -> Path:
        if self.run_dir is None:
            self.run_dir = new_run_dir(self.cfg, tag)
        return self.run_dir

    def save_config(self):
        if self.run_dir:
            save_config(self.run_dir, self.cfg)

    # ---- olay günlüğü -------------------------------------------------
    def emit(self, kind: str, agent: str, content: str, **extra) -> dict:
        ev = {"time": datetime.now().strftime("%H:%M:%S"), "ts": time.time(), "kind": kind,
              "agent": agent, "content": content, **extra}
        with self.lock:
            self.events.append(ev)
        if self.run_dir:
            with open(Path(self.run_dir) / "workflow_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        return ev

    def log_llm_call(self, rec: dict):
        with self.lock:
            self.llm_calls.append(rec)
        if self.run_dir:
            with open(Path(self.run_dir) / "llm_calls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # ---- kullanıcıya soru ---------------------------------------------
    def ask(self, question: str) -> str:
        self.emit("question", "main_agent", question)
        if self.ask_fn is not None:
            answer = self.ask_fn(question)
        else:
            self.question = question
            answer = self.answers.get()      # GUI cevabı kuyruğa koyar
            self.question = None
        self.emit("answer", "user", answer)
        return answer
