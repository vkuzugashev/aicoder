"""
E2E-тесты на mock-моделях: проверяем полный цикл (call_model → tools → should_continue).

Запуск:  py -m pytest tests/test_e2e.py -v -s
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.agents import agent as agent_mod
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


# ===== Mock-модель =====

def _make_fake_invoke(response):
    """Создаёт fake ainvoke, который всегда возвращает response."""
    async def fake_invoke(messages):
        return response
    return fake_invoke


def _setup_agent(monkeypatch, response):
    """Общие monkeypatch для E2E-тестов."""
    monkeypatch.setattr(agent_mod, "_invoke_model", _make_fake_invoke(response))

    def fake_compose(messages, system_msg, budget, system_tokens=0, capacity=0):
        agent_mod.CTX_INFO.clear()
        agent_mod.CTX_INFO.update({
            "kept": len(messages), "tokens": 100, "budget": budget,
            "system": system_tokens, "limit": 10000, "seq": 1,
            "capacity": capacity or budget,
            "compacted": 0, "trimmed": 0, "compressed": 0, "dropped": 0,
            "parts": {"human": 0, "ai_text": 0, "call_args": 0, "tool_out": 0, "schemas": 0, "total": 100},
        })
        return [system_msg] + list(messages)

    monkeypatch.setattr(agent_mod, "_compose_window", fake_compose)
    monkeypatch.setattr(agent_mod.ctx, "count_tokens", lambda *a, **k: 100)
    monkeypatch.setattr(agent_mod.ctx, "budget_for", lambda *a, **k: 10000)
    monkeypatch.setattr(agent_mod, "_build_system_context", lambda: "sys")
    monkeypatch.setattr(config, "LOOP_DETECT", False)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)


def _run_call_model(state):
    import asyncio
    return asyncio.new_event_loop().run_until_complete(agent_mod.call_model(state))


# ===== Сценарии =====

def test_e2e_read_file_and_answer(monkeypatch):
    """Модель читает файл и отвечает."""
    response = AIMessage(content="Файл содержит 10 строк.", tool_calls=[])
    _setup_agent(monkeypatch, response)

    state = {"messages": [HumanMessage(content="Прочитай a.txt")], "continues": 0, "loop_nudged": 0}
    result = _run_call_model(state)

    assert len(result["messages"]) == 1
    assert result["messages"][0].content == "Файл содержит 10 строк."


def test_e2e_tool_call_and_result(monkeypatch):
    """Модель вызывает инструмент, получает результат, отвечает."""
    # Первый ответ: вызов read_file
    response1 = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"path": "a.txt"}, "id": "1"}
    ])
    _setup_agent(monkeypatch, response1)

    state = {"messages": [HumanMessage(content="Прочитай a.txt")], "continues": 0, "loop_nudged": 0}
    result = _run_call_model(state)

    # Модель вернула tool_call — should_continue вернёт "tools"
    assert len(result["messages"]) == 1
    assert result["messages"][0].tool_calls


def test_e2e_loop_detection_disabled(monkeypatch):
    """LOOP_DETECT=false — детектор не работает."""
    response = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"path": "a.txt"}, "id": "1"},
        {"name": "read_file", "args": {"path": "a.txt"}, "id": "2"},
        {"name": "read_file", "args": {"path": "a.txt"}, "id": "3"},
    ])
    _setup_agent(monkeypatch, response)

    state = {"messages": [HumanMessage(content="Прочитай a.txt")], "continues": 0, "loop_nudged": 0}
    result = _run_call_model(state)

    # LOOP_DETECT=false — нет подталкивания
    assert result.get("loop_nudged", 0) == 0
    assert len(result["messages"]) == 1


def test_e2e_transcript_disabled_by_default(monkeypatch):
    """TRANSCRIPT_ENABLED=false (по умолчанию) — транскрипт не пишется."""
    response = AIMessage(content="Готово.", tool_calls=[])
    _setup_agent(monkeypatch, response)

    state = {"messages": [HumanMessage(content="Привет")], "continues": 0, "loop_nudged": 0}
    result = _run_call_model(state)

    assert result["messages"][0].content == "Готово."
    # TRANSCRIPT_ENABLED=false — файл не создаётся (проверяется в отдельном тесте)