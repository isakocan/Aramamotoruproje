"""NVIDIA Build (OpenAI uyumlu) modeli + her LLM çağrısını kaydeden sarmalayıcı."""
from __future__ import annotations

import os
import time
from datetime import datetime

from dotenv import load_dotenv
from smolagents import OpenAIServerModel

from ..config import ROOT

load_dotenv(ROOT / ".env")


def _msg_to_dict(m) -> dict:
    d = m.dict() if hasattr(m, "dict") else dict(m)
    role = d.get("role")
    d["role"] = getattr(role, "value", role)
    content = d.get("content")
    if isinstance(content, list):
        d["content"] = "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return {k: v for k, v in d.items() if k in ("role", "content", "tool_calls") and v}


def sanitize_tool_calls(out, tools) -> list[str]:
    """Küçük modeller bazen argümanları bozuk gönderir: {"arguments": "{...}"} sarmalı, {"parameter_1": ""} gibi
    uydurma anahtarlar. Bunları tool'un gerçek parametrelerine göre düzeltir; yapılan düzeltmeleri döndürür."""
    import json as _json

    fixes = []
    by_name = {t.name: t for t in (tools or [])}
    for tc in out.tool_calls or []:
        args = tc.function.arguments
        if isinstance(args, str):
            try:
                args = _json.loads(args) if args.strip() else {}
            except ValueError:
                continue
        if not isinstance(args, dict):
            continue
        # {"arguments": "{\"section\": \"x\"}"} -> {"section": "x"}
        for wrap in ("arguments", "args", "parameters", "input"):
            if set(args) == {wrap}:
                inner = args[wrap]
                if isinstance(inner, str):
                    try:
                        inner = _json.loads(inner) if inner.strip() else {}
                    except ValueError:
                        inner = None
                if isinstance(inner, dict):
                    fixes.append(f"{tc.function.name}: unwrapped '{wrap}'")
                    args = inner
        t = by_name.get(tc.function.name)
        if t is not None:
            allowed = set(t.inputs)
            extra = [k for k in args if k not in allowed]
            if extra:
                fixes.append(f"{tc.function.name}: dropped unknown args {extra}")
                args = {k: v for k, v in args.items() if k in allowed}
        tc.function.arguments = args
    return fixes


class LoggedModel(OpenAIServerModel):
    """Her generate() çağrısını (ajan, gönderilen mesajlar, cevap, süre) durum nesnesine yazar."""

    def __init__(self, agent_name: str, state, model_id: str, llm_cfg: dict):
        extra = {"chat_template_kwargs": {"enable_thinking": bool(llm_cfg.get("enable_thinking", False))}}
        super().__init__(
            model_id=model_id,
            api_base=llm_cfg["base_url"],
            api_key=os.environ.get(llm_cfg["api_key_env"]),
            temperature=llm_cfg["temperature"],
            max_tokens=llm_cfg["max_tokens"],
            extra_body=extra,
        )
        self.agent_name = agent_name
        self.state = state

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        if self.agent_name == "main_agent":
            # ana ajan yeni bir karar adımına geçti: önceki rapor artık LLM'e gösterildi
            self.state.awaiting_review = False
        sent = [_msg_to_dict(m) for m in messages]
        t0 = time.perf_counter()
        error, fixes = None, []
        try:
            out = super().generate(messages, stop_sequences=stop_sequences, response_format=response_format,
                                   tools_to_call_from=tools_to_call_from, **kwargs)
            fixes = sanitize_tool_calls(out, tools_to_call_from)
            return out
        except Exception as e:  # noqa: BLE001
            error, out = repr(e), None
            raise
        finally:
            dur = round(time.perf_counter() - t0, 3)
            answer = None
            if out is not None:
                answer = {"content": out.content if isinstance(out.content, str) else str(out.content),
                          "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments}
                                         for tc in (out.tool_calls or [])]}
            usage = getattr(out, "token_usage", None) if out is not None else None
            self.state.log_llm_call({
                "agent": self.agent_name,
                "time": datetime.now().isoformat(timespec="seconds"),
                "duration_s": dur,
                "model": self.model_id,
                "n_messages": len(sent),
                "messages_sent": sent,
                "tools_offered": [t.name for t in (tools_to_call_from or [])],
                "answer": answer,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "error": error,
                "argument_fixes": fixes,
            })
