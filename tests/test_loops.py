"""
Тесты защиты от зацикливания: детектор повторов, подталкивание, graceful stop.

Запуск:  py -m pytest tests/test_loops.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.utils import loops as loopdet
from mycoder.agents import agent as agent_mod
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


# ===== call_key =====

def test_call_key_same_path_different_ranges():
    """read_file с разными диапазонами — РАЗНЫЕ ключи (порционное чтение не повтор)."""
    k1 = loopdet.call_key("read_file", {"path": "src/x.go", "start_line": 1, "end_line": 200})
    k2 = loopdet.call_key("read_file", {"path": "src/x.go", "start_line": 201, "end_line": 237})
    assert k1 != k2


def test_call_key_same_path_same_range():
    """read_file с одинаковым диапазоном дважды — ОДИН ключ (настоящий повтор)."""
    k1 = loopdet.call_key("read_file", {"path": "src/x.go", "start_line": 1, "end_line": 200})
    k2 = loopdet.call_key("read_file", {"path": "src/x.go", "start_line": 1, "end_line": 200})
    assert k1 == k2


def test_call_key_no_range():
    """read_file без параметров — ключ без диапазонов."""
    k1 = loopdet.call_key("read_file", {"path": "src/x.go"})
    k2 = loopdet.call_key("read_file", {"path": "src/x.go"})
    assert k1 == k2
    # Ключ без диапазона отличается от ключа с диапазоном
    k3 = loopdet.call_key("read_file", {"path": "src/x.go", "start_line": 1, "end_line": 200})
    assert k1 != k3


def test_call_key_different_paths():
    k1 = loopdet.call_key("read_file", {"path": "src/x.go"})
    k2 = loopdet.call_key("read_file", {"path": "src/y.go"})
    assert k1 != k2


def test_call_key_different_commands():
    k1 = loopdet.call_key("run_command", {"command": "npm test"})
    k2 = loopdet.call_key("run_command", {"command": "npm build"})
    assert k1 != k2


def test_call_key_case_insensitive_name():
    k1 = loopdet.call_key("Read_File", {"path": "src/x.go"})
    k2 = loopdet.call_key("read_file", {"path": "src/x.go"})
    assert k1 == k2


def test_call_key_no_key_args():
    k1 = loopdet.call_key("get_decisions", {})
    k2 = loopdet.call_key("get_decisions", {"other": "value"})
    assert k1 == k2


# ===== detect_loop =====

def test_detect_loop_no_repeats():
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "edit_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "npm test"}},
    ]
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_threshold_reached():
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=6)
    assert key is not None
    assert "read_file" in key
    assert "a.go" in key


def test_detect_loop_below_threshold():
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
    ]
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_with_other_calls_between():
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
        {"name": "read_file", "args": {"path": "a.go"}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=6)
    assert key is not None
    assert "read_file" in key


def test_detect_loop_chunked_reading_no_loop():
    """Порционное чтение (разные диапазоны) — НЕ цикл."""
    calls = [
        {"name": "read_file", "args": {"path": "a.go", "start_line": 1, "end_line": 200}},
        {"name": "read_file", "args": {"path": "a.go", "start_line": 201, "end_line": 400}},
        {"name": "read_file", "args": {"path": "a.go", "start_line": 401, "end_line": 600}},
    ]
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_same_range_repeated_is_loop():
    """Один и тот же диапазон 3 раза — цикл."""
    calls = [
        {"name": "read_file", "args": {"path": "a.go", "start_line": 1, "end_line": 200}},
        {"name": "read_file", "args": {"path": "a.go", "start_line": 1, "end_line": 200}},
        {"name": "read_file", "args": {"path": "a.go", "start_line": 1, "end_line": 200}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=6)
    assert key is not None
    assert "start_line=1" in key
    assert "end_line=200" in key


def test_detect_loop_window_respected():
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "cmd0"}},
        {"name": "run_command", "args": {"command": "cmd1"}},
        {"name": "run_command", "args": {"command": "cmd2"}},
        {"name": "run_command", "args": {"command": "cmd3"}},
    ]
    assert loopdet.detect_loop(calls, threshold=3, window=4) is None


def test_detect_loop_empty():
    assert loopdet.detect_loop([], threshold=3, window=6) is None


def test_detect_loop_invalid_params():
    calls = [{"name": "x", "args": {}}]
    assert loopdet.detect_loop(calls, threshold=1, window=6) is None
    assert loopdet.detect_loop(calls, threshold=3, window=0) is None


# ===== loop_nudge / loop_stop_note =====

def test_loop_nudge_text():
    text = loopdet.loop_nudge("read_file path=a.go", 3)
    assert "3" in text
    assert "read_file" in text
    assert "ДРУГОЙ подход" in text


def test_loop_stop_note_text():
    text = loopdet.loop_stop_note("read_file path=a.go", 5)
    assert "5" in text
    assert "зацикливание" in text


# ===== _turn_tool_calls / _loop_count =====

def _ai_with_calls(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def test_turn_tool_calls_extracts():
    msgs = [
        HumanMessage(content="привет"),
        _ai_with_calls({"name": "read_file", "args": {"path": "a.go"}, "id": "1"}),
        ToolMessage(content="ok", tool_call_id="1", name="read_file"),
        _ai_with_calls(
            {"name": "edit_file", "args": {"path": "a.go"}, "id": "2"},
            {"name": "run_command", "args": {"command": "npm test"}, "id": "3"},
        ),
    ]
    calls = agent_mod._turn_tool_calls(msgs)
    assert len(calls) == 3
    assert calls[0]["name"] == "read_file"
    assert calls[1]["name"] == "edit_file"
    assert calls[2]["name"] == "run_command"


def test_loop_count_counts():
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
    ]
    key = loopdet.call_key("read_file", {"path": "a.go"})
    assert agent_mod._loop_count(calls, key) == 2


# ===== call_model: подталкивание и graceful stop =====

def _make_fake_invoke(response):
    async def fake_invoke(messages):
        return response
    return fake_invoke


def _setup_call_model(monkeypatch, response):
    """Общие monkeypatch для call_model."""
    monkeypatch.setattr(agent_mod, "_invoke_model", _make_fake_invoke(response))

    def fake_compose(messages, system_msg, budget, system_tokens=0):
        # Заполняем CTX_INFO как настоящий _compose_window (иначе KeyError в call_model)
        agent_mod.CTX_INFO.clear()
        agent_mod.CTX_INFO.update({
            "kept": len(messages), "tokens": 100, "budget": budget,
            "system": system_tokens, "limit": 10000, "seq": 1,
            "compacted": 0, "trimmed": 0, "compressed": 0, "dropped": 0,
            "parts": {"human": 0, "ai_text": 0, "call_args": 0, "tool_out": 0, "schemas": 0, "total": 100},
        })
        return [system_msg] + list(messages)

    monkeypatch.setattr(agent_mod, "_compose_window", fake_compose)
    monkeypatch.setattr(agent_mod.ctx, "count_tokens", lambda *a, **k: 100)
    monkeypatch.setattr(agent_mod.ctx, "budget_for", lambda *a, **k: 10000)
    monkeypatch.setattr(agent_mod, "_build_system_context", lambda: "sys")


def _loop_history():
    """История с 2 повторами read_file(a.go)."""
    return [
        _ai_with_calls({"name": "read_file", "args": {"path": "a.go"}, "id": "1"}),
        ToolMessage(content="ok", tool_call_id="1", name="read_file"),
        _ai_with_calls({"name": "read_file", "args": {"path": "a.go"}, "id": "2"}),
        ToolMessage(content="ok", tool_call_id="2", name="read_file"),
    ]


def _loop_response():
    """Модель снова вызывает read_file(a.go) — 3-й раз."""
    return AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"path": "a.go"}, "id": "3"}
    ])


def test_call_model_loop_nudge_first_time(monkeypatch):
    """1-й цикл → подталкивание (loop_nudged=1, HumanMessage в ответе)."""
    monkeypatch.setattr(config, "LOOP_DETECT", True)
    monkeypatch.setattr(config, "LOOP_THRESHOLD", 3)
    monkeypatch.setattr(config, "LOOP_WINDOW", 6)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    _setup_call_model(monkeypatch, _loop_response())

    state = {"messages": _loop_history(), "continues": 0, "loop_nudged": 0}
    import asyncio
    result = asyncio.new_event_loop().run_until_complete(agent_mod.call_model(state))

    assert result.get("loop_nudged") == 1
    last = result["messages"][-1]
    assert isinstance(last, HumanMessage)
    assert "повторяешь" in last.content


def test_call_model_loop_graceful_stop_second_time(monkeypatch):
    """2-й цикл (loop_nudged=1) → graceful stop (AIMessage без tool_calls)."""
    monkeypatch.setattr(config, "LOOP_DETECT", True)
    monkeypatch.setattr(config, "LOOP_THRESHOLD", 3)
    monkeypatch.setattr(config, "LOOP_WINDOW", 6)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    _setup_call_model(monkeypatch, _loop_response())

    state = {"messages": _loop_history(), "continues": 0, "loop_nudged": 1}
    import asyncio
    result = asyncio.new_event_loop().run_until_complete(agent_mod.call_model(state))

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "Остановился" in last.content


def test_call_model_no_loop_detect_disabled(monkeypatch):
    """LOOP_DETECT=false → детектор не работает."""
    monkeypatch.setattr(config, "LOOP_DETECT", False)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    _setup_call_model(monkeypatch, _loop_response())

    state = {"messages": _loop_history(), "continues": 0, "loop_nudged": 0}
    import asyncio
    result = asyncio.new_event_loop().run_until_complete(agent_mod.call_model(state))

    assert result.get("loop_nudged", 0) == 0
    assert len(result["messages"]) == 1