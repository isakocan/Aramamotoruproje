"""Ana ajan (orchestrator): kullanıcıyla konuşur, görev ajanlarını tek tek başlatır, raporları kontrol eder.

Ana ajan görev ajanlarını birer tool gibi görür (TaskAgentTool). Bu sarmalayıcı:
  - başlatma mesajını ve raporu günlüğe yazar,
  - kurallara uyulmasını garanti eder (plan onayı, sıra, aynı anda tek ajan, rapor okunmadan yenisi yok),
  - raporun yanına tool'ların gerçek sayılarını ekler (sayılar LLM'den değil tool'dan gelir).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
import traceback

import yaml
from smolagents import Tool, ToolCallingAgent, tool
from smolagents.monitoring import LogLevel

from ..config import get_by_path, resolve, set_by_path
from ..tools.evaluation import tree_rules
from ..workspace import load_report, load_run_config, path
from .checks import make_number_check, reported_numbers, unsupported_numbers
from .llm import LoggedModel
from .state import TASK_TITLES, TASKS, WorkflowState
from .task_agents import build_task_agent, compact

YES = re.compile(r"\b(evet|e|yes|y|ok|okey|tamam|olur|onay\w*|başla\w*|sil\w*|kaldır\w*|devam|approve\w*|go)\b", re.I)
NO = re.compile(r"\b(hayır|hayir|no|n|iptal|dur|silme|kaldırma|tutalım|kalsın|istemiyorum)\b", re.I)

QUESTION = re.compile(r"\?|\b(hangi\w*|nedir|neydi|nelerdi?|ne\b|neden|niye|nasıl|kaç\w*|mı|mi|mu|mü|what|which|why|how)\b", re.I)
ACTION = re.compile(r"\b(yap|çalıştır\w*|başlat\w*|karşılaştır\w*|tekrar\w*|eğit\w*|run|train|start|değiştir\w*|kullan)\b", re.I)


def looks_like_question(msg: str) -> bool:
    """Kullanıcının mesajı iş akışı isteği değil, soru mu? (iş akışı fiili varsa soru sayılmaz)"""
    return bool(msg) and bool(QUESTION.search(msg)) and not ACTION.search(msg)


MAIN_PROMPT = """You are the MAIN AGENT (orchestrator) of a multi-agent data science workflow.
Goal: star-rating prediction (1-5) for Turkish e-commerce reviews (MüşteriYorumları) with supervised learning,
comparing Decision Tree (baseline), k-NN (alternative) and Random Forest (advanced).

Your tools: one tool per task agent, plus ask_user, update_config, get_config, workflow_status, previous_results
and show_tree_rules (the learned Decision Tree rules).
Workflow order: 1 transformation_agent -> 2 filtering_agent -> 3 feature_extraction_agent ->
4 outlier_detection_agent (detect, then apply the user's decision) -> 5 algorithm_execution_agent -> 6 evaluation_agent.

Rules:
- The user talks only to you. ALWAYS write to the user (answers AND ask_user questions) in the user's language (usually Turkish).
- First decide what the user's message is. If it is a QUESTION (about results, algorithms, settings, the method...),
  answer it directly: use previous_results for results of finished runs, get_config for settings, workflow_status for
  progress, and your own knowledge only for general explanations. Do NOT start a workflow and do NOT ask for a plan
  for a question. Only a request to run (or re-run) the workflow starts one.
- Implemented algorithms are ONLY the ones under config "algorithms": decision_tree, knn, random_forest and
  naive_bayes (ComplementNB, disabled by default; enable it with update_config("algorithms.naive_bayes.enabled",
  "true") and re-run agents 5-6). Anything else (SVM, logistic regression, BERT, XGBoost...) is NOT implemented: say
  so and offer Naive Bayes or a parameter change instead. Never start a workflow for an algorithm that does not exist.
- If a request cannot be done with your tools, say so plainly in one or two sentences and say what you can do
  instead. Never start task agents for requests that are not about running the workflow, and do not ask the user
  to choose between options you cannot produce.
- Before starting a new workflow, call ask_user(kind="plan") with a short numbered plan (one step per line) and the
  approval question.
- Start exactly ONE task agent per step and wait for its report. Read the report, decide if it is acceptable
  (status OK, sensible numbers). If it FAILED, retry that task (max {max_retries} retries) with a corrected instruction.
- Give each task agent a clear one-paragraph instruction (what to do, which parameters if the user asked for any).
- Outliers: first start outlier_detection_agent with instruction "detect". Then call ask_user(kind="outlier_removal")
  telling the user how many outliers were found and asking whether to remove them. Then start outlier_detection_agent
  again with instruction "apply: remove" or "apply: keep" according to the answer. Never remove data without approval.
- Disabled agents (by config) are not available as tools: skip them and mention it in the plan.
- Never invent numbers; quote numbers only from the AUTHORITATIVE TOOL RESULT parts of the reports.
- Units: accuracy/F1 may be written as % ; times are seconds ("112.6 sn"), memory MB. Never put % on times or memory.
  "Best" means highest macro-F1; "fastest" must say whether training or prediction time is meant.
- If ask_user returns NOT_A_YES_NO, the user wrote something else: handle it as a new message (answer the
  question or follow the request) instead of repeating the same question.
- Use ask_user ONLY for (a) plan approval, (b) outlier removal approval, (c) a real question that only the user
  can answer. Do not ask the user for permission to continue between normal steps.
- If a task agent reports FAILED or a tool call is REFUSED, read the message and do what it says (usually start the
  missing or failed agent again). Never claim a step is done unless its report status is DONE.
- Instructions to task agents should be short and in English. Parameters you do not mention keep their config values.
- Follow-up requests (e.g. change a parameter and rerun only some agents): use get_config/update_config, explain
  what you will rerun, then start only the needed agents in order. A follow-up does not need the plan question again
  unless it starts a completely new workflow.
- When the workflow is finished, give the final answer: a concise summary in the user's language comparing the
  three algorithms (macro-F1, accuracy, training time), the best one, significance, and mention that the details are
  on the Results & Analysis screen.
"""

PREREQ = {
    "transformation": [],
    "filtering": [1],
    "feature_extraction": [2],
    "outlier_detection": [3],
    "algorithm_execution": [3],
    "evaluation": [5],
}


class TaskAgentTool(Tool):
    output_type = "string"
    inputs = {"instruction": {"type": "string", "description": "The start message / instruction for the task agent."}}

    def __init__(self, key: str, state: WorkflowState):
        self.key = key
        self.state = state
        self.name = f"{key}_agent"
        n = [k for k, _ in TASKS].index(key) + 1
        self.step_no = n
        self.description = (f"Starts task agent {n} – {TASK_TITLES[key]} – with the given instruction and returns its "
                            f"report. Only one task agent may run at a time.")
        super().__init__()

    def _check(self, instruction: str) -> str | None:
        s = self.state
        if not s.plan_approved:
            return "REFUSED: the user has not approved the plan yet. Call ask_user(kind='plan') first."
        if s.awaiting_review:
            return ("REFUSED: another task agent has just reported. Read its report first; start one task agent per step.")
        for p in PREREQ[self.key]:
            if load_report(s.run_dir, p) is None:
                if not s.cfg["agents"]["enabled"].get(TASKS[p - 1][0], True):
                    return (f"REFUSED: {self.name} needs the output of step {p} ({TASKS[p - 1][1]}), but that agent is "
                            "disabled in the configuration. Do not retry; tell the user which agent must be enabled.")
                return (f"REFUSED: prerequisite step {p} ({TASKS[p - 1][1]}) has not been completed successfully. "
                        f"Start {TASKS[p - 1][0]}_agent first (retry it if it failed).")
        if self.key == "algorithm_execution" and s.cfg["agents"]["enabled"].get("outlier_detection", True) \
                and s.cfg["outliers"]["enabled"] and not path(s.run_dir, "X_train_final").exists():
            return "REFUSED: outlier step not finished. Detect outliers, ask the user, then apply the decision."
        if self.key == "outlier_detection" and instruction.lower().startswith("apply") \
                and not path(s.run_dir, "outliers").exists():
            return "REFUSED: run outlier detection ('detect') before applying a decision."
        if s.attempts[self.key] > s.cfg["agents"]["max_retries"] + 1:
            return f"REFUSED: {self.name} already failed {s.attempts[self.key]} times; stop and inform the user."
        return None

    def forward(self, instruction: str) -> str:
        s = self.state
        problem = self._check(instruction)
        if problem:
            s.emit("refused", "main_agent", f"{self.name}: {problem}")
            return problem
        s.attempts[self.key] += 1
        s.current = self.key
        s.status[self.key] = "running"
        s.emit("start", "main_agent", instruction, to=self.key, attempt=s.attempts[self.key])
        n_results_before = len(s.tool_results.get(self.key, []))
        t0 = time.perf_counter()
        try:
            agent = build_task_agent(self.key, s)
            task = (f"Instruction from the main agent:\n{instruction}\n\nRun folder (shared workspace): {s.run_dir}")
            if self.key == "outlier_detection" and instruction.lower().startswith("apply"):
                task += f"\nUser approved removal: {s.outlier_removal_approved is True}"
            report = str(agent.run(task))
            new_results = s.tool_results.get(self.key, [])[n_results_before:]
            ok = bool(new_results) and new_results[-1].get("status") in ("ok", "flagged")
            if self.key == "outlier_detection" and instruction.lower().startswith("detect"):
                status = "waiting" if ok else "failed"
            else:
                status = "done" if ok else "failed"
        except Exception as e:  # noqa: BLE001
            report, new_results, status = f"FAILED with exception: {e!r}", [], "failed"
            s.emit("error", self.key, traceback.format_exc()[-1500:])
        dur = round(time.perf_counter() - t0, 2)
        s.durations[self.key] = round(s.durations.get(self.key, 0) + dur, 2)
        s.status[self.key] = status
        s.current = None
        s.awaiting_review = True
        authoritative = compact(new_results[-1]) if new_results else "{}"
        s.emit("report", self.key, report, to="main_agent", status=status, seconds=dur, tool_result=authoritative)
        s.save_config()
        return (f"REPORT from {self.name} (status: {status.upper()}, {dur}s):\n{report}\n\n"
                f"AUTHORITATIVE TOOL RESULT (numbers computed by the tools):\n{authoritative}")


def build_main_agent(state: WorkflowState) -> ToolCallingAgent:
    state.ensure_run_dir()

    @tool
    def ask_user(question: str, kind: str) -> str:
        """Asks the user a question and waits for the answer. Use kind="plan" to get approval of the workflow plan,
        kind="outlier_removal" before removing outliers, kind="other" for anything else.

        Args:
            question: The question to the user, in the user's language.
            kind: One of "plan", "outlier_removal", "other".
        """
        if kind == "plan" and looks_like_question(getattr(state, "last_user_message", "")):
            msg = ("REFUSED: the user's last message is a question, not a request to run the workflow. Do not start a "
                   "workflow: answer it (previous_results for results, get_config for settings) with final_answer.")
            state.emit("refused", "main_agent", msg)
            return msg
        outlier_q = kind == "outlier_removal" or (kind != "plan" and "outlier" in question.lower())
        if outlier_q and state.status.get("outlier_detection") == "pending":
            msg = ("REFUSED: do not ask the user yet. Call outlier_detection_agent first (it only detects and "
                   "removes nothing). Ask about removal only after its report, quoting how many outliers it found.")
            state.emit("refused", "main_agent", msg)
            return msg
        answer = state.ask(question)
        yes, no = bool(YES.search(answer)), bool(NO.search(answer))
        decision = "APPROVED" if yes and not no else ("REJECTED" if no else "UNCLEAR")
        if kind == "plan":
            state.plan_approved = decision == "APPROVED"
        elif kind == "outlier_removal":
            state.outlier_removal_approved = decision == "APPROVED"
        if decision == "UNCLEAR" and kind in ("plan", "outlier_removal"):
            return (f"NOT_A_YES_NO: the user did not answer the question; they wrote: {answer!r}. Handle this as a new "
                    "message (answer it or follow it). Ask again later only if it is still needed.")
        return f"User answered: {answer!r} -> interpreted as {decision}."

    @tool
    def update_config(key: str, value: str) -> str:
        """Changes one workflow parameter for the following runs, e.g. key="algorithms.knn.grid.n_neighbors",
        value="[5, 11]" or key="filtering.per_class", value="5000". Use it only when the user asks for a change.

        Args:
            key: Dotted config path.
            value: New value written in YAML syntax (number, true/false, list...).
        """
        try:
            old = get_by_path(state.cfg, key)
            new = yaml.safe_load(value)
            set_by_path(state.cfg, key, new)
            state.save_config()
            state.emit("config", "main_agent", f"{key}: {old} -> {new}")
            return f"OK: {key} changed from {old} to {new}."
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {e}"

    @tool
    def get_config(section: str) -> str:
        """Returns one section of the current configuration (e.g. "algorithms", "filtering", "outliers", "features").

        Args:
            section: Top-level config section name.
        """
        return json.dumps(state.cfg.get(section, f"unknown section {section}"), ensure_ascii=False)

    @tool
    def workflow_status() -> str:
        """Returns the status of each task agent (pending / running / waiting / done / failed) and the run folder."""
        return json.dumps({"run_dir": str(state.run_dir), "status": state.status, "attempts": state.attempts,
                           "plan_approved": state.plan_approved,
                           "outlier_removal_approved": state.outlier_removal_approved}, ensure_ascii=False)

    def latest_run(require: str):
        """Bu oturumun run klasörü (dosya varsa), yoksa dosyası olan en son run."""
        if state.run_dir and (Path(state.run_dir) / require).exists():
            return Path(state.run_dir)
        rd = resolve(state.cfg["run"]["runs_dir"])
        done = [p for p in rd.iterdir() if (p / require).exists()] if rd.exists() else []
        return max(done, key=lambda p: (p / require).stat().st_mtime) if done else None

    @tool
    def show_tree_rules(max_depth: int = 3) -> str:
        """Shows the first levels of the trained Decision Tree as text rules (the 'discovered rules'), plus its 10 most
        important features. Feature names: w:... word n-gram TF-IDF weight, c:... character n-gram, hc_... handcrafted
        feature scaled 0-1. A split like "c:iad <= 0.012" means the review (almost) does not contain "iad" (as in iade).
        Put the returned rules text into your answer inside a code block, then explain the top splits briefly.

        Args:
            max_depth: How many levels of the tree to show (1-5).
        """
        run = latest_run("05_models/decision_tree.joblib")
        if run is None:
            return "No trained Decision Tree yet. Offer to run the workflow."
        out = tree_rules(str(run), max(1, min(int(max_depth), 5)))
        state.tool_results.setdefault("main_agent", []).append(out)
        return json.dumps(out, ensure_ascii=False)

    @tool
    def previous_results() -> str:
        """Returns the test-set results of the current run, or of the most recent finished run if this conversation
        has not finished one yet: accuracy, macro-F1, training/prediction time, memory and best parameters of each
        algorithm, the best algorithm and the significance tests. Use it to answer questions about results."""
        run = latest_run("06_results.json")
        if run is None:
            return "No finished run yet. Offer to run the workflow."
        R = json.loads(path(run, "results").read_text(encoding="utf-8"))
        out = {"run": Path(run).name, "data_fraction": load_run_config(run)["run"]["data_fraction"],
               "test_records": R["test_records"], "best_by_macro_f1": R["best_by_macro_f1"],
               "algorithms": {m["display_name"]: {k: m[k] for k in ("role", "accuracy", "macro_f1", "within_one_star",
                                                                    "train_seconds", "predict_seconds",
                                                                    "peak_memory_mb", "best_params") if k in m}
                              for m in R["metrics"].values()},
               "significance": R["significance"]}
        state.tool_results.setdefault("main_agent", []).append(out)
        return json.dumps(out, ensure_ascii=False)

    enabled = state.cfg["agents"]["enabled"]
    task_tools = [TaskAgentTool(k, state) for k, _ in TASKS if enabled.get(k, True)]
    for k, _ in TASKS:
        if not enabled.get(k, True):
            state.status[k] = "disabled"
    llm = state.cfg["llm"]
    disabled = [k for k in enabled if not enabled[k]]
    prompt = MAIN_PROMPT.format(max_retries=state.cfg["agents"]["max_retries"])
    if disabled:
        prompt += f"\nDisabled task agents in this configuration: {', '.join(disabled)}."
    all_results = lambda: [r for rs in state.tool_results.values() for r in rs]  # noqa: E731
    return ToolCallingAgent(
        tools=[*task_tools, ask_user, update_config, get_config, workflow_status, previous_results, show_tree_rules],
        model=LoggedModel("main_agent", state, llm["main_model"], llm),
        instructions=prompt,
        max_steps=state.cfg["agents"]["main_max_steps"],
        name="main_agent",
        max_tool_threads=1,
        verbosity_level=LogLevel.OFF,
        final_answer_checks=[make_number_check(all_results, "main_agent")],
    )


class Session:
    """GUI ve terminal için tek bir sohbet oturumu (ana ajanın hafızası mesajlar arasında korunur)."""

    def __init__(self, cfg: dict, ask_fn=None):
        self.state = WorkflowState(cfg=cfg, ask_fn=ask_fn)
        self.agent = build_main_agent(self.state)
        self.turns = 0

    def send(self, message: str) -> str:
        s = self.state
        s.emit("user", "user", message)
        s.last_user_message = message
        t0 = time.perf_counter()
        try:
            answer = str(self.agent.run(message, reset=self.turns == 0))
        except Exception as e:  # noqa: BLE001
            answer = f"Hata: {e!r}"
            s.emit("error", "main_agent", traceback.format_exc()[-1500:])
        self.turns += 1
        if answer.lstrip().startswith("Calling tools"):      # max_steps sonrası smolagents'ın ham geri dönüşü
            done = [TASK_TITLES[k] for k, v in s.status.items() if v == "done"]
            answer = ("Adım sınırına ulaştım ve düzgün bir özet yazamadım. Tamamlanan görevler: " + ", ".join(done) +
                      ". Sonuçların doğru değerleri Results & Analysis ekranında.")
        bad =unsupported_numbers(answer, reported_numbers([r for rs in s.tool_results.values() for r in rs]))
        if bad and not answer.startswith("Hata"):
            answer += ("\n\n⚠️ Doğrulanamayan sayı(lar): " + ", ".join(bad[:8]) +
                       " — hiçbir tool sonucunda yok; doğru değerler için Results & Analysis ekranına bakın.")
        s.emit("final", "main_agent", answer, seconds=round(time.perf_counter() - t0, 2))
        return answer
