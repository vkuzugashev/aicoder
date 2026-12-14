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


def test_call_key_edit_different_payloads():
    """edit_file с разными old_text/new_text — РАЗНЫЕ ключи (разные правки не повтор)."""
    k1 = loopdet.call_key("edit_file", {"path": "src/x.go", "old_text": "A", "new_text": "B"})
    k2 = loopdet.call_key("edit_file", {"path": "src/x.go", "old_text": "C", "new_text": "D"})
    assert k1 != k2


def test_call_key_edit_same_payload():
    """edit_file с одинаковым old_text/new_text дважды — ОДИН ключ (настоящий повтор)."""
    k1 = loopdet.call_key("edit_file", {"path": "src/x.go", "old_text": "A", "new_text": "B"})
    k2 = loopdet.call_key("edit_file", {"path": "src/x.go", "old_text": "A", "new_text": "B"})
    assert k1 == k2


def test_call_key_write_different_content():
    """write_file с разным content — РАЗНЫЕ ключи."""
    k1 = loopdet.call_key("write_file", {"path": "src/x.go", "content": "v1"})
    k2 = loopdet.call_key("write_file", {"path": "src/x.go", "content": "v2"})
    assert k1 != k2


def test_call_key_search_different_queries():
    """search_codebase с разными queries — РАЗНЫЕ ключи."""
    k1 = loopdet.call_key("search_codebase", {"queries": ["foo"]})
    k2 = loopdet.call_key("search_codebase", {"queries": ["bar"]})
    assert k1 != k2


def test_call_key_search_same_queries():
    """search_codebase с одинаковыми queries — ОДИН ключ."""
    k1 = loopdet.call_key("search_codebase", {"queries": ["foo", "bar"]})
    k2 = loopdet.call_key("search_codebase", {"queries": ["foo", "bar"]})
    assert k1 == k2


def test_call_key_fetch_different_urls():
    """fetch_web_content с разными URL — РАЗНЫЕ ключи."""
    k1 = loopdet.call_key("fetch_web_content", {"requests": [{"url": "a.com", "prompt": "x"}]})
    k2 = loopdet.call_key("fetch_web_content", {"requests": [{"url": "b.com", "prompt": "x"}]})
    assert k1 != k2


def test_call_key_fetch_same_urls():
    """fetch_web_content с одинаковыми URL — ОДИН ключ."""
    k1 = loopdet.call_key("fetch_web_content", {"requests": [{"url": "a.com", "prompt": "x"}]})
    k2 = loopdet.call_key("fetch_web_content", {"requests": [{"url": "a.com", "prompt": "x"}]})
    assert k1 == k2


def test_call_key_ask_different_questions():
    """ask_question с разными question — РАЗНЫЕ ключи."""
    k1 = loopdet.call_key("ask_question", {"question": "Как?", "options": ["A", "B"]})
    k2 = loopdet.call_key("ask_question", {"question": "Почему?", "options": ["A", "B"]})
    assert k1 != k2


def test_call_key_all_args_included():
    """Все аргументы участвуют в ключе (не только _KEY_ARGS)."""
    k1 = loopdet.call_key("custom_tool", {"custom_arg": "value1"})
    k2 = loopdet.call_key("custom_tool", {"custom_arg": "value2"})
    assert k1 != k2
    k3 = loopdet.call_key("custom_tool", {"custom_arg": "value1"})
    assert k1 == k3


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


def test_call_key_no_args():
    """get_decisions без аргументов — ключ только из name."""
    k1 = loopdet.call_key("get_decisions", {})
    k2 = loopdet.call_key("get_decisions", {})
    assert k1 == k2
    # Ключ без аргументов отличается от ключа с аргументами
    k3 = loopdet.call_key("get_decisions", {"other": "value"})
    assert k1 != k3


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


def test_detect_loop_with_progress_no_loop():
    """Повторяющиеся вызовы с «прогрессом» между ними (другие вызовы) — НЕ цикл."""
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
        {"name": "read_file", "args": {"path": "a.go"}},
    ]
    # Между read_file есть run_command (прогресс) → нет цикла
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_no_progress_is_loop():
    """Повторяющиеся вызовы БЕЗ «прогресса» (подряд) — цикл."""
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "read_file", "args": {"path": "a.go"}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=6)
    assert key is not None
    assert "read_file" in key


def test_detect_loop_run_command_with_edits_no_loop():
    """run_command с edit_file между запусками — НЕ цикл (тест → фикс → тест)."""
    calls = [
        {"name": "run_command", "args": {"command": "go test ./..."}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}},
        {"name": "run_command", "args": {"command": "go test ./..."}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "C", "new_text": "D"}},
        {"name": "run_command", "args": {"command": "go test ./..."}},
    ]
    # Между run_command есть edit_file (прогресс) → нет цикла
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_run_command_no_edits_is_loop():
    """run_command БЕЗ edit_file между запусками — цикл."""
    calls = [
        {"name": "run_command", "args": {"command": "go test ./..."}},
        {"name": "run_command", "args": {"command": "go test ./..."}},
        {"name": "run_command", "args": {"command": "go test ./..."}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=6)
    assert key is not None
    assert "run_command" in key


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


def test_detect_loop_different_edits_no_loop():
    """Разные правки одного файла (разные old_text/new_text) — НЕ цикл."""
    calls = [
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "C", "new_text": "D"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "E", "new_text": "F"}},
    ]
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_same_edit_repeated_is_loop():
    """Одна и та же правка 3 раза — цикл."""
    calls = [
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=6)
    assert key is not None
    assert "old_text=A" in key
    assert "new_text=B" in key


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

    def fake_compose(messages, system_msg, budget, system_tokens=0, capacity=0):
        # Заполняем CTX_INFO как настоящий _compose_window (иначе KeyError в call_model)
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
    """2-й цикл (loop_nudged=1), LOOP_ASK=false → graceful stop (AIMessage без tool_calls)."""
    monkeypatch.setattr(config, "LOOP_DETECT", True)
    monkeypatch.setattr(config, "LOOP_THRESHOLD", 3)
    monkeypatch.setattr(config, "LOOP_WINDOW", 6)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    monkeypatch.setattr(config, "LOOP_ASK", False)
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


# ===== LOOP_ASK: вопрос модели до остановки =====

def _loop_answer(text, tool_calls=None):
    """Ответ модели на LOOP-вопрос (текст и/или tool_calls)."""
    return AIMessage(content=text, tool_calls=tool_calls or [])


def _ask_patches(monkeypatch):
    """Общие патчи для LOOP_ASK-сценариев: детектор включён, вопрос включён."""
    monkeypatch.setattr(config, "LOOP_DETECT", True)
    monkeypatch.setattr(config, "LOOP_THRESHOLD", 3)
    monkeypatch.setattr(config, "LOOP_WINDOW", 6)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    monkeypatch.setattr(config, "LOOP_ASK", True)
    monkeypatch.setattr(config, "LOOP_MAX_OVERRIDES", 1)


def _run_call_model(state):
    import asyncio
    return asyncio.new_event_loop().run_until_complete(agent_mod.call_model(state))


def _ask_state(**extra):
    """Состояние для LOOP_ASK-сценариев (по умолчанию: ждём ответ на вопрос)."""
    state = {"messages": _loop_history(), "continues": 0, "loop_nudged": 1,
             "loop_asked": 1, "loop_overrides": 0, "loop_key": "read_file path=a.go"}
    state.update(extra)
    return state


def test_loop_ask_note_text():
    text = loopdet.loop_ask_note("read_file path=a.go", 4)
    assert "4" in text
    assert "read_file" in text
    assert "LOOP=YES" in text
    assert "LOOP=NO" in text


def test_parse_loop_answer_yes():
    assert loopdet.parse_loop_answer("LOOP=YES\nНе знаю, как посчитать покрытие.") == "yes"


def test_parse_loop_answer_no():
    assert loopdet.parse_loop_answer("LOOP=NO\nЖду завершения долгого теста.") == "no"


def test_parse_loop_answer_case_and_spaces():
    assert loopdet.parse_loop_answer("loop = yes") == "yes"
    assert loopdet.parse_loop_answer("  Loop: NO  ") == "no"


def test_parse_loop_answer_no_marker():
    assert loopdet.parse_loop_answer("Кажется, я застряла и не знаю, что делать.") is None


def test_parse_loop_answer_empty():
    assert loopdet.parse_loop_answer("") is None
    assert loopdet.parse_loop_answer(None) is None


def test_call_model_loop_ask_second_time(monkeypatch):
    """2-й цикл, LOOP_ASK=true → вопрос модели (loop_asked=1), а не стоп."""
    _ask_patches(monkeypatch)
    _setup_call_model(monkeypatch, _loop_response())

    result = _run_call_model(_ask_state(loop_asked=0, loop_overrides=0, loop_key=""))

    assert result.get("loop_asked") == 1
    assert result.get("loop_key")  # ключ сохранён для стоп-сообщения после ответа
    last = result["messages"][-1]
    assert isinstance(last, HumanMessage)
    assert "LOOP=YES" in last.content
    assert "LOOP=NO" in last.content


def test_call_model_loop_ask_answer_yes_stops(monkeypatch):
    """Ответ LOOP=YES → graceful stop, пояснение модели — в стоп-сообщении."""
    _ask_patches(monkeypatch)
    _setup_call_model(monkeypatch, _loop_answer("LOOP=YES\nНе знаю, как посчитать итоговое покрытие."))

    result = _run_call_model(_ask_state())

    assert result.get("loop_asked") == 2
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "Остановился" in last.content
    assert "Не знаю, как посчитать итоговое покрытие." in last.content


def test_call_model_loop_ask_answer_no_text_continues(monkeypatch):
    """Ответ LOOP=NO (чистый текст) → ход продолжается, loop_overrides=1."""
    _ask_patches(monkeypatch)
    _setup_call_model(monkeypatch, _loop_answer("LOOP=NO\nЖду завершения теста, потом проверю."))

    result = _run_call_model(_ask_state())

    assert result.get("loop_asked") == 2
    assert result.get("loop_overrides") == 1
    last = result["messages"][-1]
    assert isinstance(last, HumanMessage)  # «продолжай по плану»
    assert "Продолжай" in last.content


def test_call_model_loop_ask_answer_no_tools_continues(monkeypatch):
    """Ответ LOOP=NO + tool_calls → продолжение без дополнительного сообщения."""
    _ask_patches(monkeypatch)
    answer = AIMessage(content="LOOP=NO\nПроверю иначе.", tool_calls=[
        {"name": "run_command", "args": {"command": "go test -count=1"}, "id": "9"}
    ])
    _setup_call_model(monkeypatch, answer)

    result = _run_call_model(_ask_state())

    assert result.get("loop_asked") == 2
    assert result.get("loop_overrides") == 1
    assert len(result["messages"]) == 1  # только ответ модели — ход продолжается


def test_call_model_loop_ask_answer_garbage_text_stops(monkeypatch):
    """Ответ без маркера (чистый текст) → консервативный graceful stop."""
    _ask_patches(monkeypatch)
    _setup_call_model(monkeypatch, _loop_answer("Я застряла, не знаю что делать."))

    result = _run_call_model(_ask_state())

    assert result.get("loop_asked") == 2
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "Остановился" in last.content
    assert "Я застряла" in last.content  # пояснение модели всё равно в резюме


def test_call_model_loop_ask_answer_garbage_tools_continues(monkeypatch):
    """Ответ без маркера + tool_calls → продолжение (повтор поймает детектор)."""
    _ask_patches(monkeypatch)
    answer = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"path": "a.go"}, "id": "9"}
    ])
    _setup_call_model(monkeypatch, answer)

    result = _run_call_model(_ask_state())

    assert result.get("loop_asked") == 2
    assert result.get("loop_overrides") == 1
    assert len(result["messages"]) == 1


def test_call_model_loop_ask_overrides_exhausted(monkeypatch):
    """loop_overrides исчерпаны (LOOP_MAX_OVERRIDES=1) → стоп без вопроса."""
    _ask_patches(monkeypatch)
    _setup_call_model(monkeypatch, _loop_response())

    result = _run_call_model(_ask_state(loop_asked=0, loop_overrides=1, loop_key=""))

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "Остановился" in last.content


def test_call_model_loop_ask_not_asked_twice(monkeypatch):
    """Вопрос уже задавался (loop_asked=2) → повторное зацикливание = стоп без вопроса."""
    _ask_patches(monkeypatch)
    _setup_call_model(monkeypatch, _loop_response())

    result = _run_call_model(_ask_state(loop_asked=2, loop_overrides=1))

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "Остановился" in last.content


def test_call_model_loop_ask_max_overrides_zero(monkeypatch):
    """LOOP_MAX_OVERRIDES=0 → вопроса не будет, старое поведение (сразу стоп)."""
    _ask_patches(monkeypatch)
    monkeypatch.setattr(config, "LOOP_MAX_OVERRIDES", 0)
    _setup_call_model(monkeypatch, _loop_response())

    result = _run_call_model(_ask_state(loop_asked=0, loop_overrides=0, loop_key=""))

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "Остановился" in last.content


# ===== Детекция пар (паттернов) =====

def test_detect_loop_pattern_ab_ab_ab():
    """A → B → A → B → A → B (write_file → file_exists) = цикл (3 повтора пары)."""
    calls = [
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
    ]
    result = loopdet.detect_loop(calls, 3, 10)
    assert result is not None
    assert "write_file" in result
    assert "file_exists" in result


def test_detect_loop_pattern_ab_ab_not_loop():
    """A → B → A → B (2 повтора пары) = НЕ цикл (threshold=3)."""
    calls = [
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
    ]
    result = loopdet.detect_loop(calls, 3, 10)
    assert result is None


def test_detect_loop_pattern_with_progress_not_loop():
    """A → B → C → A → B → C (с прогрессом) = НЕ цикл."""
    calls = [
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "x", "new_text": "y"}},
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "x", "new_text": "y"}},
    ]
    result = loopdet.detect_loop(calls, 3, 10)
    assert result is None


def test_detect_loop_pattern_different_args_not_loop():
    """A1 → B → A2 → B (разные аргументы) = НЕ цикл."""
    calls = [
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "write_file", "args": {"path": "b.go"}},
        {"name": "file_exists", "args": {"path": "b.go"}},
    ]
    result = loopdet.detect_loop(calls, 3, 10)
    assert result is None