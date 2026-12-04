"""LLM'e gitmeden ajan katmanının kurallarını test eder."""
from types import SimpleNamespace

import pytest

from src.agents.checks import reported_numbers, unsupported_numbers
from src.agents.llm import sanitize_tool_calls
from src.agents.orchestrator import YES, NO, TaskAgentTool
from src.agents.state import WorkflowState
from src.config import load_config


def test_number_check_accepts_reported_and_percent():
    known = reported_numbers([{"macro_f1": 0.5549, "accuracy": 0.5578, "records": 10000}])
    assert unsupported_numbers("RF macro-F1 0.5549, doğruluk %55.78, 10.000 kayıt", known) == []
    assert unsupported_numbers("doğruluk %88.7", known) == ["88.7"]


def test_sanitize_unwraps_and_drops_unknown_args():
    tool = SimpleNamespace(name="get_config", inputs={"section": {}})
    tc = SimpleNamespace(function=SimpleNamespace(name="get_config", arguments='{"arguments": "{\\"section\\": \\"x\\"}"}'))
    noarg = SimpleNamespace(name="evaluate_models", inputs={})
    tc2 = SimpleNamespace(function=SimpleNamespace(name="evaluate_models", arguments={"parameter_1": ""}))
    sanitize_tool_calls(SimpleNamespace(tool_calls=[tc, tc2]), [tool, noarg])
    assert tc.function.arguments == {"section": "x"}
    assert tc2.function.arguments == {}


@pytest.mark.parametrize("text,yes", [("evet başla", True), ("Evet, sil", True), ("hayır silme", False), ("tamam", True)])
def test_yes_no(text, yes):
    assert (bool(YES.search(text)) and not NO.search(text)) == yes


def test_task_agent_refused_without_plan_approval(tmp_path):
    cfg = load_config(overrides={"run": {"runs_dir": str(tmp_path)}})
    st = WorkflowState(cfg=cfg)
    st.ensure_run_dir()
    t = TaskAgentTool("filtering", st)
    assert t.forward("filter").startswith("REFUSED: the user has not approved")
    st.plan_approved = True
    assert "prerequisite step 1" in t.forward("filter")


def test_number_check_percent_needs_sign():
    from src.agents.checks import unsupported_numbers
    known = {0.3912, 0.381, 10000.0, 3912.0}
    assert unsupported_numbers("39.120 eğitim", known) == ["39.120"]
    assert unsupported_numbers("%39.12 ve 39.12% ve 3.912 kayıt, 10.000 test, 0.381", known) == []


def test_number_check_gb_conversion():
    from src.agents.checks import unsupported_numbers
    assert unsupported_numbers("bellek 2.5 GB", {2507.0}) == []
    assert unsupported_numbers("değer 2.5", {2507.0}) == ["2.5"]
