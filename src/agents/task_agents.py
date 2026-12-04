"""Altı görev ajanı: her biri yalnızca kendi tool'larını kullanan bir smolagents ToolCallingAgent.

Tool'lar src/tools altındaki hesaplama fonksiyonlarını çağırır; LLM'e sadece küçük JSON özetleri döner.
"""
from __future__ import annotations

import json

from smolagents import ToolCallingAgent, tool
from smolagents.monitoring import LogLevel

from ..tools import evaluation, execution, features, filtering, outliers, transformation
from .checks import make_number_check, make_tool_used_check
from .llm import LoggedModel
from .state import WorkflowState

COMMON_RULES = """
Rules:
- You are a task agent. You perform ONLY your own task and never start other agents.
- Every number must come from a tool result. Never compute or invent numbers yourself.
- The dataset itself is never shown to you; you only see file paths, counts and summary statistics.
- Call the tools needed for your task, check their status, then finish with final_answer.
- Describe methods exactly as the tool output names them. If the instruction mentions a method your tools do not
  implement, say that the tool used its own method instead.
- Never write code and never describe hypothetical results: the tools do the work. Tools without parameters
  are called with empty arguments {}.
- If a tool returns an error, you may retry once with corrected parameters; otherwise report the failure.
- Your final_answer is a short report (max ~8 lines) for the main agent, in English, containing: what you did,
  the key numbers from the tool output (as listed below), and status OK or FAILED.
"""

PROMPTS = {
    "transformation": "You are the DATA TRANSFORMATION agent. Load the raw Turkish review dataset and convert it into a clean, "
                      "uniform table (types, Turkish-aware normalisation, missing values). First inspect the raw data, then "
                      "transform it. Report: records and features before/after, missing values, texts changed by "
                      "normalisation, and the source artifact (texts starting/ending with lowercase 'n').",
    "filtering": "You are the DATA FILTERING agent. Remove invalid, duplicate and irrelevant (too short) records, draw a "
                 "balanced sample per star rating and set aside a stratified hold-out test set. Report: records removed by "
                 "each rule, per-class sample size, train size and test size.",
    "feature_extraction": "You are the FEATURE EXTRACTION agent. Build the feature-vector representation for supervised "
                          "learning (word + character TF-IDF with chi2 selection and handcrafted features), fitted on the "
                          "training set only. Report: number and type of features, matrix shapes, top discriminative words.",
    "outlier_detection": "You are the OUTLIER DETECTION agent. When asked to DETECT: run detect_outliers and report the "
                         "methods, the number of length outliers, contradiction outliers and total flagged, with 2 short "
                         "examples. Do NOT remove anything during detection. When asked to APPLY the user's decision: call "
                         "apply_outlier_decision with remove=true only if the instruction says the user approved removal, "
                         "otherwise remove=false. Report the decision and the training size after it.",
    "algorithm_execution": "You are the ALGORITHM EXECUTION agent. Train the three supervised algorithms (Decision Tree "
                           "baseline, k-NN alternative, Random Forest advanced) with grid search and stratified k-fold CV. "
                           "Report for each algorithm: best parameters, CV macro-F1 (mean ± std), training time, prediction "
                           "time and peak memory. cv_mean is the cross-validation macro-F1 on the TRAINING data: never call it "
                           "accuracy or test score (the test set is evaluated later by the evaluation agent).",
    "evaluation": "You are the EVALUATION agent. Evaluate the trained models on the hold-out test set. Report for each "
                  "algorithm: accuracy, macro precision, macro recall, macro-F1, the best algorithm, and the significance "
                  "test results (p-values). Report only what the tool returned; do not mention analyses it did not run "
                  "(e.g. feature importance).",
}

DESCRIPTIONS = {
    "transformation": "Task agent 1 – loads the raw dataset and converts it into a clean uniform table.",
    "filtering": "Task agent 2 – removes invalid/duplicate/short records, balanced sampling, hold-out test split.",
    "feature_extraction": "Task agent 3 – builds TF-IDF + handcrafted feature vectors.",
    "outlier_detection": "Task agent 4 – detects outliers (instruction 'detect') or applies the user's decision (instruction 'apply: remove' / 'apply: keep').",
    "algorithm_execution": "Task agent 5 – trains Decision Tree, k-NN and Random Forest with cross-validation.",
    "evaluation": "Task agent 6 – evaluates the three models on the test set with significance tests.",
}

_DROP = {"examples", "output_file", "output_files", "outliers_file", "results_file", "finished_at", "step", "sample"}


def compact(d: dict) -> str:
    """LLM'e gidecek özet: dosya listeleri ve uzun örnekler kırpılır."""
    out = {}
    for k, v in d.items():
        if k in _DROP:
            continue
        out[k] = v
    if "examples" in d:
        out["examples"] = [{"reason": e.get("reason"), "star": e.get("star"), "text": e.get("text", "")[:80]}
                           for e in d["examples"][:2]]
    if "sample" in d:
        out["sample"] = [s[:80] for s in d["sample"][:2]]
    return json.dumps(out, ensure_ascii=False, default=str)


def _merge(cfg: dict, section: str, **kw):
    for k, v in kw.items():
        if v is not None:
            cfg[section][k] = v


def build_tools(name: str, state: WorkflowState) -> list:
    cfg = state.cfg

    cache: dict = {}          # bu ajan çalıştırmasında aynı tool aynı argümanla tekrar çağrılırsa
    last: list = []

    def done(result: dict) -> str:
        state.tool_results.setdefault(name, []).append(result)
        state.emit("tool_result", name, compact(result)[:400])
        if last:
            cache[last[-1]] = compact(result)
        return compact(result)

    def started(tool_name: str, args: dict) -> str | None:
        sig = f"{tool_name}({', '.join(f'{k}={v}' for k, v in args.items() if v is not None)})"
        if sig in cache:
            state.emit("tool_call", name, sig + "  [tekrar – önceki sonuç döndürüldü]")
            return ("ALREADY DONE in this task – same result as before, do not call it again. "
                    "Now write your report with final_answer. Result: " + cache[sig])
        last.append(sig)
        state.emit("tool_call", name, sig)
        return None

    if name == "transformation":
        @tool
        def inspect_raw_data() -> str:
            """Returns summary statistics of the raw dataset (record count, columns, label counts, missing values)
            without changing anything. Downloads the raw files first if they are missing."""
            if (c := started("inspect_raw_data", {})):
                return c
            return done({"status": "ok", **transformation.inspect_raw(cfg)})

        @tool
        def transform_data(turkish_lowercase: bool | None = None, collapse_repeats: bool | None = None) -> str:
            """Merges the raw splits into one table and normalises the text; writes 01_transformed.parquet.

            Args:
                turkish_lowercase: Use Turkish-aware lower-casing (İ->i, I->ı). Default from config (true).
                collapse_repeats: Collapse 3+ repeated characters to 2 ("süpeeeer" -> "süpeer"). Default from config (true).
            """
            if (c := started("transform_data", {"turkish_lowercase": turkish_lowercase, "collapse_repeats": collapse_repeats})):
                return c
            _merge(cfg, "transformation", turkish_lowercase=turkish_lowercase, collapse_repeats=collapse_repeats)
            return done(transformation.transform_data(str(state.run_dir), cfg))
        return [inspect_raw_data, transform_data]

    if name == "filtering":
        @tool
        def filter_data(min_words: int | None = None, per_class: int | None = None, test_size: float | None = None) -> str:
            """Removes invalid, duplicate (and conflicting duplicate) and too-short reviews, draws a balanced sample of
            `per_class` reviews per star and makes a stratified train/test split. Writes 02_train / 02_test.

            Args:
                min_words: Minimum number of words a review must have. Default from config (2).
                per_class: Reviews sampled per star rating (before data_fraction). Default from config (10000).
                test_size: Fraction of the sample kept as hold-out test set. Default from config (0.2).
            """
            if (c := started("filter_data", {"min_words": min_words, "per_class": per_class, "test_size": test_size})):
                return c
            _merge(cfg, "filtering", min_words=min_words, per_class=per_class, test_size=test_size)
            return done(filtering.filter_data(str(state.run_dir), cfg))
        return [filter_data]

    if name == "feature_extraction":
        @tool
        def extract_features(select_k: int | None = None, handcrafted: bool | None = None) -> str:
            """Builds word (1-2 gram) and character (3-5 gram) TF-IDF features, keeps the best `select_k` by chi2 and adds
            handcrafted features. Fitted on the training set only. Writes the feature matrices.

            Args:
                select_k: Number of TF-IDF features kept by chi2 selection. Default from config (5000).
                handcrafted: Add the 5 handcrafted text features. Default from config (true).
            """
            if (c := started("extract_features", {"select_k": select_k, "handcrafted": handcrafted})):
                return c
            _merge(cfg, "features", select_k=select_k, handcrafted=handcrafted)
            return done(features.extract_features(str(state.run_dir), cfg))
        return [extract_features]

    if name == "outlier_detection":
        @tool
        def detect_outliers(length_iqr_k: float | None = None, contradiction_min_gap: int | None = None) -> str:
            """Flags outliers in the training set: overly long reviews (IQR rule) and reviews whose text contradicts
            their star rating (cross-validated helper model). Does NOT remove anything.

            Args:
                length_iqr_k: IQR multiplier for the length rule. Default from config (3.0).
                contradiction_min_gap: Minimum star distance between label and confident prediction. Default from config (3).
            """
            if (c := started("detect_outliers", {"length_iqr_k": length_iqr_k, "contradiction_min_gap": contradiction_min_gap})):
                return c
            _merge(cfg, "outliers", length_iqr_k=length_iqr_k, contradiction_min_gap=contradiction_min_gap)
            return done(outliers.detect_outliers(str(state.run_dir), cfg))

        @tool
        def apply_outlier_decision(remove: bool) -> str:
            """Applies the user's decision about the flagged outliers to the training set.

            Args:
                remove: true = remove the flagged reviews (only allowed after user approval); false = keep all data.
            """
            if (c := started("apply_outlier_decision", {"remove": remove})):
                return c
            if remove and state.outlier_removal_approved is not True:
                return json.dumps({"status": "error", "error": "Removal is not approved by the user. Use remove=false or "
                                   "ask the main agent to get the user's approval."})
            return done(outliers.apply_outlier_decision(str(state.run_dir), cfg, remove=remove))
        return [detect_outliers, apply_outlier_decision]

    if name == "algorithm_execution":
        @tool
        def run_algorithms(algorithms: str | None = None) -> str:
            """Trains the enabled algorithms with grid search + stratified k-fold CV on the training set and measures
            training time, prediction time and peak memory. Writes the models and 05_training.json.

            Args:
                algorithms: Optional comma-separated subset, e.g. "knn,random_forest". Default: all enabled algorithms.
            """
            only = [a.strip() for a in algorithms.split(",")] if algorithms else None
            if (c := started("run_algorithms", {"algorithms": algorithms})):
                return c
            return done(execution.run_algorithms(str(state.run_dir), cfg, only=only))
        return [run_algorithms]

    if name == "evaluation":
        @tool
        def evaluate_models() -> str:
            """Evaluates every trained model on the hold-out test set (accuracy, macro P/R/F1, confusion matrix) and runs
            corrected resampled t-tests on the CV fold scores. Writes 06_results.json."""
            if (c := started("evaluate_models", {})):
                return c
            return done(evaluation.evaluate_models(str(state.run_dir), cfg))
        return [evaluate_models]

    raise KeyError(name)


def build_task_agent(name: str, state: WorkflowState) -> ToolCallingAgent:
    llm = state.cfg["llm"]
    get = lambda: state.tool_results.get(name, [])  # noqa: E731
    n_before = len(get())
    return ToolCallingAgent(
        tools=build_tools(name, state),
        model=LoggedModel(name, state, llm["model"], llm),
        instructions=PROMPTS[name] + "\n" + COMMON_RULES,
        max_steps=state.cfg["agents"]["max_steps"],
        name=name,
        description=DESCRIPTIONS[name],
        max_tool_threads=1,
        verbosity_level=LogLevel.OFF,
        final_answer_checks=[make_tool_used_check(get, n_before),
                             make_number_check(lambda: get()[n_before:], name)],
    )
