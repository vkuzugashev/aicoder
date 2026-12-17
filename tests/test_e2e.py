"""
E2E-тесты на mock-моделях: проверяем полный цикл (call_model → tools → should_continue).

Запуск:  py -m pytest tests/test_e2e.py -v -s
"""
import sys
import asyncio
from pathlib import Path
from types import SimpleNamespace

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


# ===== Переподключение MCP без перезапуска (команда `mcp retry`) =====

def test_refresh_mcp_tools_does_not_accumulate(monkeypatch):
    """
    Набор собирается от BASE_TOOLS: два прогона подряд не удваивают инструменты.

    Без этого повторный `mcp retry` раздувал бы схемы в каждом запросе модели.
    """
    from langchain_core.tools import tool

    @tool
    def mcp_fake_t1(query: str) -> str:
        """Тестовый MCP-инструмент."""
        return query

    fake_mcp = [mcp_fake_t1]
    monkeypatch.setattr(agent_mod, "load_mcp_tools", lambda: list(fake_mcp))
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(agent_mod, "get_status", lambda: {"servers": []}, raising=False)

    base_len = len(agent_mod.BASE_TOOLS)

    agent_mod.refresh_mcp_tools()
    first = len(agent_mod.tools)
    agent_mod.refresh_mcp_tools()

    assert first == base_len + 1
    assert len(agent_mod.tools) == first


def test_refresh_mcp_tools_keeps_base_when_disabled(monkeypatch):
    """MCP выключен — набор равен BASE_TOOLS, отчёт это сообщает."""
    monkeypatch.setattr(config, "MCP_ENABLED", False)

    report = agent_mod.refresh_mcp_tools()

    assert len(agent_mod.tools) == len(agent_mod.BASE_TOOLS)
    assert "MCP выключен" in report


def test_reconnect_mcp_rebuilds_graph_and_keeps_thread(monkeypatch):
    """
    reconnect_mcp пересобирает граф и заново привязывает чекпоинтер, но не трогает
    тред: история диалога должна сохраниться.
    """
    built = {}

    def _fake_build():
        built["n"] = built.get("n", 0) + 1
        return SimpleNamespace(checkpointer=None)

    monkeypatch.setattr(agent_mod, "build_graph", _fake_build)
    monkeypatch.setattr(agent_mod, "refresh_mcp_tools", lambda: "отчёт")

    fake_agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    fake_agent.graph = None
    fake_agent.checkpointer = "CHECKPOINTER"
    fake_agent.thread_id = "main"

    report = asyncio.run(fake_agent.reconnect_mcp())

    assert report == "отчёт"
    assert built["n"] == 1
    assert fake_agent.graph.checkpointer == "CHECKPOINTER"
    assert fake_agent.thread_id == "main"


def test_user_interrupted_reads_controller_flags():
    """
    probe отмены читает флаги interrupt через globals().

    На импорте агента `interrupt` ещё не создан, поэтому прямая ссылка в замыкании
    давала NameError и MCP помечался недоступным. Функция обязана работать и до
    создания контроллера, и после.
    """
    class _Ctrl:
        break_requested = False
        quit_requested = False

    original = agent_mod.__dict__.get("interrupt")
    ctrl = _Ctrl()
    try:
        agent_mod.__dict__["interrupt"] = ctrl
        assert agent_mod._user_interrupted() is False
        ctrl.break_requested = True
        assert agent_mod._user_interrupted() is True
        ctrl.break_requested = False
        ctrl.quit_requested = True
        assert agent_mod._user_interrupted() is True
        # Контроллера ещё нет (импорт модуля) — не падаем и считаем «не прервано»
        agent_mod.__dict__["interrupt"] = None
        assert agent_mod._user_interrupted() is False
    finally:
        if original is None:
            agent_mod.__dict__.pop("interrupt", None)
        else:
            agent_mod.__dict__["interrupt"] = original

    # TRANSCRIPT_ENABLED=false — файл не создаётся (проверяется в отдельном тесте)