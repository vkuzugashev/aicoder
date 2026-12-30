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
    """Повторяющиеся вызовы с «прогрессом» (мутирующий вызов) между ними — НЕ цикл."""
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "edit_file", "args": {"path": "a.go", "old_text": "C", "new_text": "D"}},
        {"name": "read_file", "args": {"path": "a.go"}},
    ]
    # Между read_file есть edit_file (реальный прогресс) → нет цикла
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None


def test_detect_loop_reads_without_mutations_is_loop():
    """Чередование read/run_command без единой правки — цикл: прогресса нет.

    Раньше прогрессом считался ЛЮБОЙ другой вызов, поэтому такая карусель
    не ловилась (реальный инцидент: 61 минута однотипных чтений).
    """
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
    """Одна и та же правка 3 раза подряд (без перепроверки) — цикл.

    Регресс: после исключения мутирующих вызовов из одиночной детекции
    (legit edit → test → edit → test с одной правкой теперь не цикл)
    подряд идущие одинаковые правки без проверки между ними всё равно
    должны ловиться — это чистое зацикливание.
    """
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


def test_call_model_sends_adjacent_history(monkeypatch):
    """Незакрытый вызов закрывается заглушкой В ЗАПРОСЕ (сразу после вызова).
    В состояние заглушки больше не дописываются в конец — это само порождало
    разрыв смежности; смежно их закрывают _normalize_history_once (начало хода)
    и _close_orphan_calls (graceful stop)."""
    import asyncio
    monkeypatch.setattr(config, "LOOP_DETECT", False)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    response = AIMessage(content="Привет!", tool_calls=[])
    _setup_call_model(monkeypatch, response)
    seen = {}

    async def capturing_invoke(messages):
        seen["messages"] = list(messages)
        return response

    monkeypatch.setattr(agent_mod, "_invoke_model", capturing_invoke)

    history = [
        HumanMessage(content="сделай"),
        _ai_with_calls({"name": "read_file", "args": {"path": "a.go"}, "id": "orphan"}),
        # результата для "orphan" нет — это и есть источник 422
    ]
    result = asyncio.new_event_loop().run_until_complete(
        agent_mod.call_model({"messages": history, "continues": 0, "loop_nudged": 0}))

    sent = seen["messages"]
    stubs = [m for m in sent if isinstance(m, ToolMessage) and m.tool_call_id == "orphan"]
    assert len(stubs) == 1, "незакрытый вызов закрыт заглушкой в запросе"
    ai_idx = next(i for i, m in enumerate(sent) if m is history[1])
    assert sent[ai_idx + 1] is stubs[0], "заглушка стоит непосредственно после вызова"
    assert result["messages"] == [response], "заглушки не дописываются в конец состояния"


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
    """A → B → A → B → A → B (write_file → file_exists) = НЕ цикл.

    Регресс: раньше это считалось циклом, но write_file — мутирующий вызов
    (реальный прогресс: модель записывает файл и проверяет). Легитимный
    цикл «запись → проверка → запись → проверка» не должен останавливаться.
    Настоящий цикл без мутирующих вызовов (read_file → run_command) всё
    равно ловится — см. test_detect_loop_read_check_cycle_without_mutating_is_loop.
    """
    calls = [
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
        {"name": "write_file", "args": {"path": "a.go"}},
        {"name": "file_exists", "args": {"path": "a.go"}},
    ]
    result = loopdet.detect_loop(calls, 3, 10)
    assert result is None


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


def test_detect_loop_edit_test_cycle_with_mutating_not_loop():
    """edit → test → edit → test с ОДИНАКОВЫМИ аргументами = НЕ цикл.

    Регресс: карусельная проверка (p=2) ловила период [edit, test] и
    останавливала ход, хотя edit_file — мутирующий вызов (реальный прогресс:
    модель правит и перепроверяет). Легитимный цикл отладки не должен
    считаться зацикливанием.
    """
    edit = {"name": "edit_file", "args": {"path": "a.go", "old_text": "A", "new_text": "B"}}
    test = {"name": "run_command", "args": {"command": "go test ./..."}}
    calls = [edit, test, edit, test, edit, test]
    assert loopdet.detect_loop(calls, threshold=3, window=12) is None


def test_detect_loop_write_check_cycle_with_mutating_not_loop():
    """write_file → file_exists → write_file → file_exists (одинаковые аргументы)
    = НЕ цикл: write_file мутирует, это прогресс, а не круг."""
    write = {"name": "write_file", "args": {"path": "a.go"}}
    check = {"name": "file_exists", "args": {"path": "a.go"}}
    calls = [write, check, write, check, write, check]
    assert loopdet.detect_loop(calls, threshold=3, window=12) is None


def test_detect_loop_read_check_cycle_without_mutating_is_loop():
    """read_file → run_command → read_file → run_command (без правок) = цикл:
    ни один вызов периода не мутирует — модель ходит по кругу."""
    calls = [
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
        {"name": "read_file", "args": {"path": "a.go"}},
        {"name": "run_command", "args": {"command": "ls"}},
    ]
    key = loopdet.detect_loop(calls, threshold=3, window=12)
    assert key is not None


# ===== Детекция «карусели» (период 3..6) =====

def _read(cur, start, end):
    return {"name": "read_file", "args": {"path": cur, "start_line": start, "end_line": end}}


def test_detect_loop_rotation_4cycle_is_loop():
    """Реальный инцидент: 4 диапазона одного файла по кругу, 3 круга — цикл."""
    cycle = [
        _read("v1.cs", 1, 78),
        _read("v1.cs", 79, 198),
        _read("v1.cs", 199, 342),
        _read("v1.cs", 343, 527),
    ]
    key = loopdet.detect_loop(cycle * 3, threshold=3, window=12)
    assert key is not None
    assert key.count(" → ") == 3, "в описании цикла должно быть 4 вызова"
    assert "start_line=199" in key


def test_detect_loop_rotation_3cycle_is_loop():
    """Три разных вызова по кругу трижды — цикл (период 3)."""
    cycle = [
        {"name": "read_file", "args": {"path": "a.go", "start_line": 1, "end_line": 100}},
        {"name": "read_file", "args": {"path": "a.go", "start_line": 101, "end_line": 200}},
        {"name": "search_codebase", "args": {"queries": ["Foo"]}},
    ]
    key = loopdet.detect_loop(cycle * 3, threshold=3, window=12)
    assert key is not None
    assert "search_codebase" in key


def test_detect_loop_rotation_two_rounds_not_loop():
    """Два круга по 4 вызова — ещё не цикл при threshold=3."""
    cycle = [
        _read("v1.cs", 1, 78),
        _read("v1.cs", 79, 198),
        _read("v1.cs", 199, 342),
        _read("v1.cs", 343, 527),
    ]
    assert loopdet.detect_loop(cycle * 2, threshold=3, window=12) is None


def test_detect_loop_window6_misses_rotation_window12_catches():
    """Окно 6 не видит карусель периода 4, окно 12 — видит (защита дефолта)."""
    cycle = [
        _read("v1.cs", 1, 78),
        _read("v1.cs", 79, 198),
        _read("v1.cs", 199, 342),
        _read("v1.cs", 343, 527),
    ]
    calls = cycle * 5
    assert loopdet.detect_loop(calls, threshold=3, window=6) is None
    assert loopdet.detect_loop(calls, threshold=3, window=12) is not None


def test_chunked_reading_full_file_once_not_loop():
    """Один проход по файлу четырьмя диапазонами — не цикл (нет повторов)."""
    calls = [
        _read("v1.cs", 1, 78),
        _read("v1.cs", 79, 198),
        _read("v1.cs", 199, 342),
        _read("v1.cs", 343, 527),
    ]
    assert loopdet.detect_loop(calls, threshold=3, window=12) is None


# ===== is_mutating / describe_tail =====

def test_is_mutating_writes_and_plan():
    assert loopdet.is_mutating("write_file")
    assert loopdet.is_mutating("edit_file")
    assert loopdet.is_mutating("append_file")
    assert loopdet.is_mutating("START_ITEM")
    assert not loopdet.is_mutating("read_file")
    assert not loopdet.is_mutating("run_command")
    assert not loopdet.is_mutating("")
    assert not loopdet.is_mutating(None)


def test_describe_tail_shows_names_and_ranges():
    text = loopdet.describe_tail([
        {"name": "read_file", "args": {"path": "src/v1.cs", "start_line": 40, "end_line": 199}},
        {"name": "write_file", "args": {"path": "src/x.cs"}},
        {"name": "read_file", "args": {}},
    ])
    assert "read_file(v1.cs:40-199)" in text
    assert "write_file(x.cs)" in text
    assert "read_file()" in text


def test_describe_tail_limit_and_empty():
    assert loopdet.describe_tail([]) == ""
    calls = [{"name": f"t{i}", "args": {}} for i in range(20)]
    text = loopdet.describe_tail(calls, 3)
    assert "t19" in text and "t17" in text and "t16" not in text


def test_describe_tail_truncates_long_values():
    long_path = "a/" * 60 + "file.cs"
    text = loopdet.describe_tail([{"name": "read_file", "args": {"path": long_path}}])
    assert len(text) < 80


# ===== Тексты подсказок для цикла из нескольких вызовов =====

def test_loop_nudge_cycle_text_mentions_rotation():
    key = "read_file path=a.go start_line=1 → read_file path=a.go start_line=101"
    text = loopdet.loop_nudge(key, 3)
    assert "по кругу" in text
    assert "микро-компакт" in text


def test_loop_stop_note_cycle_text():
    key = "read_file(path=a) → read_file(path=b)"
    text = loopdet.loop_stop_note(key, 4)
    assert "последовательность вызовов" in text
    assert "4" in text


def test_loop_ask_note_cycle_text():
    key = "read_file(path=a) → read_file(path=b)"
    text = loopdet.loop_ask_note(key, 5)
    assert "последовательность вызовов" in text
    assert "LOOP=YES" in text and "LOOP=NO" in text


# ===== detect_reread: карусель со сдвигом диапазона =====
# Реальный инцидент (лог 2026-12-14): ~270 чтений v1/SynchroService.cs за час,
# границы всё время разные (40–77 → 40–78 → 39–78 → 78–199 …), ноль правок.

def _rf(path, start=0, end=0):
    args = {"path": path}
    if start:
        args["start_line"] = start
    if end:
        args["end_line"] = end
    return {"name": "read_file", "args": args}


def _incident_reads(path="src/v1.cs"):
    """Точная последовательность из инцидента (сдвиг границ на 1–2 строки)."""
    return [
        _rf(path, 1, 100), _rf(path, 100, 200), _rf(path, 199, 300),
        _rf(path, 300, 420), _rf(path, 420, 527), _rf(path, 24, 102),
        _rf(path, 39, 78), _rf(path, 40, 77), _rf(path, 78, 199),
        _rf(path, 199, 342),
    ]


def test_detect_reread_shifted_ranges_caught():
    """Сдвиг диапазона не ловится detect_loop, но ловится detect_reread."""
    calls = _incident_reads()
    assert loopdet.detect_loop(calls, threshold=3, window=12) is None
    key = loopdet.detect_reread(calls, max_reads=3, overlap=90, window=0)
    assert key is not None
    assert key.startswith("reread:")
    assert "v1.cs" in key


def test_detect_reread_chunked_reading_not_loop():
    """Порционный обход нового файла (1–200, 201–400, 401–600) — не цикл."""
    calls = [
        _rf("big.cs", 1, 200),
        _rf("big.cs", 201, 400),
        _rf("big.cs", 401, 600),
        _rf("big.cs", 601, 800),
    ]
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90) is None


def test_detect_reread_two_files_not_loop():
    """Разные файлы не мешают друг другу: v1 и v2 — не повтор одного файла."""
    calls = [
        _rf("src/v1.cs", 1, 200), _rf("src/v1.cs", 201, 400),
        _rf("src/v2.cs", 1, 200), _rf("src/v2.cs", 201, 400),
    ]
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90) is None


def test_detect_reread_edit_resets_coverage():
    """Правка файла сбрасывает покрытие: после edit чтение того же места законно."""
    calls = [
        _rf("a.cs", 1, 200), _rf("a.cs", 1, 200),
        {"name": "edit_file", "args": {"path": "a.cs", "old_text": "A", "new_text": "B"}},
        _rf("a.cs", 1, 200), _rf("a.cs", 1, 200),
    ]
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90) is None


def test_detect_reread_respects_window():
    """Старые чтения вне окна не учитываются."""
    calls = _incident_reads() + [{"name": "run_command", "args": {"command": "ls"}} for _ in range(10)]
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90, window=5) is None


def test_reread_nudge_text():
    text = loopdet.reread_nudge("reread:src/v1.cs", 4)
    assert "v1.cs" in text
    assert "4" in text
    assert "ДЕЙСТВИЮ" in text


def test_overlap_helpers():
    assert loopdet.overlap_percent([(1, 100)], 40, 120) == 75  # 61 из 81 строки
    assert loopdet.overlap_percent([(1, 100)], 200, 300) == 0
    assert loopdet.overlap_percent([(1, 50), (51, 100)], 1, 100) == 100
    assert loopdet.merge_ranges([(1, 10), (5, 20), (30, 40)]) == [(1, 20), (30, 40)]
    assert loopdet.read_span({}) == (1, 10 ** 9)          # без границ — «весь файл»
    assert loopdet.read_span({"start_line": 5, "end_line": 0}) == (5, 10 ** 9)
    assert loopdet.read_span({"start_line": 10, "end_line": 5}) is None


def test_reread_count_per_path():
    calls = _incident_reads()
    assert agent_mod._reread_count(calls, "reread:src/v1.cs") == 10
    calls.append({"name": "edit_file", "args": {"path": "src/v1.cs"}})
    assert agent_mod._reread_count(calls, "reread:src/v1.cs") == 0


def test_call_model_reread_nudge_first_time(monkeypatch):
    """Первый повтор чтения файла со сдвигом → подталкивание (nudge), key=reread:..."""
    monkeypatch.setattr(config, "LOOP_DETECT", True)
    monkeypatch.setattr(config, "LOOP_THRESHOLD", 99)       # точный детектор отключаем
    monkeypatch.setattr(config, "LOOP_WINDOW", 0)
    monkeypatch.setattr(config, "READ_PATH_BLOCK", 3)
    monkeypatch.setattr(config, "READ_PATH_OVERLAP_PERCENT", 90)
    monkeypatch.setattr(config, "AUTO_CONTINUE", False)
    history = []
    for i, call in enumerate(_incident_reads()[:5]):
        history.append(_ai_with_calls({**call, "id": str(i)}))
        history.append(ToolMessage(content="ok", tool_call_id=str(i), name="read_file"))
    response = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"path": "src/v1.cs", "start_line": 199, "end_line": 300}, "id": "x"}
    ])
    _setup_call_model(monkeypatch, response)
    result = _run_call_model({"messages": history + [response], "loop_nudged": 0})
    assert result.get("loop_nudged") == 1
    notes = [m for m in result["messages"] if isinstance(m, HumanMessage)]
    assert any("повторно" in str(m.content) for m in notes)


# ===== бюджет действий: жёсткий предохранитель =====

def test_action_limit_uses_hard_limit_when_budget_off(monkeypatch):
    """MAX_ACTIONS_PER_TURN=0 не отключает защиту: действует ACTIONS_HARD_LIMIT."""
    monkeypatch.setattr(config, "MAX_ACTIONS_PER_TURN", 0)
    monkeypatch.setattr(config, "ACTIONS_HARD_LIMIT", 400)
    limits = [n for n in (config.MAX_ACTIONS_PER_TURN, config.ACTIONS_HARD_LIMIT) if n]
    assert min(limits) == 400


def test_action_limit_takes_smaller(monkeypatch):
    monkeypatch.setattr(config, "MAX_ACTIONS_PER_TURN", 80)
    monkeypatch.setattr(config, "ACTIONS_HARD_LIMIT", 400)
    limits = [n for n in (config.MAX_ACTIONS_PER_TURN, config.ACTIONS_HARD_LIMIT) if n]
    assert min(limits) == 80



# ===== read_file: блокировка чтения того же места со сдвигом границ =====
# Дублирует detect_reread на уровне инструмента: модель обходит детектор в графе
# (например, пока подсказка вытеснена), но инструмент отказывает сам.

def _read_shift_tool(tmp_path, monkeypatch, spans):
    """Прогоняет read_file по списку (start, end); возвращает список результатов."""
    from mycoder.tools import file_tools as ft
    from mycoder.utils import sandbox

    (tmp_path / "big.txt").write_text("\n".join(f"line {i}" for i in range(1, 601)), encoding="utf-8")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path)
    ft.WORK_DIR = tmp_path
    sandbox.reset_cache()
    ft.reset_read_cache()
    try:
        return [ft.read_file.func(str(tmp_path / "big.txt"), s, e) for s, e in spans]
    finally:
        ft.reset_read_cache()
        sandbox.reset_cache()


def test_read_file_blocks_shifted_range_repeat(tmp_path, monkeypatch):
    """40–77 → 40–78 → 39–78: третий повтор отклоняется (READ_PATH_BLOCK=3)."""
    monkeypatch.setattr(config, "READ_PATH_WARN", 2)
    monkeypatch.setattr(config, "READ_PATH_BLOCK", 3)
    monkeypatch.setattr(config, "READ_PATH_OVERLAP_PERCENT", 90)
    monkeypatch.setattr(config, "READ_REPEAT_WARN", 0)
    monkeypatch.setattr(config, "READ_REPEAT_BLOCK", 0)
    results = _read_shift_tool(tmp_path, monkeypatch, [(40, 77), (40, 78), (39, 78), (40, 77)])
    assert not results[0].startswith("⛔")
    assert "повтор #2" in results[1] or "⚠️" in results[1], "со 2-го повтора — предупреждение"
    assert results[2].startswith("⛔"), "3-й повтор со сдвигом границ — отказ"
    assert "уже прочитаны" in results[2]
    assert results[3].startswith("⛔")


def test_read_file_allows_sequential_new_regions(tmp_path, monkeypatch):
    """Порционный обход (1–200, 201–400, 401–600) не блокируется никогда."""
    monkeypatch.setattr(config, "READ_PATH_WARN", 2)
    monkeypatch.setattr(config, "READ_PATH_BLOCK", 3)
    monkeypatch.setattr(config, "READ_PATH_OVERLAP_PERCENT", 90)
    monkeypatch.setattr(config, "READ_REPEAT_WARN", 0)
    monkeypatch.setattr(config, "READ_REPEAT_BLOCK", 0)
    results = _read_shift_tool(
        tmp_path, monkeypatch, [(1, 200), (201, 400), (401, 600)])
    for i, res in enumerate(results):
        assert not res.startswith("⛔"), f"чтение #{i + 1} не должно блокироваться"
        assert "⚠️" not in res, f"чтение новых участков #{i + 1} — не повтор"


def test_read_file_edit_resets_path_coverage(tmp_path, monkeypatch):
    """После правки файла перечитывание того же места разрешено (покрытие сброшено)."""
    from mycoder.tools import file_tools as ft
    from mycoder.utils import sandbox

    monkeypatch.setattr(config, "READ_PATH_WARN", 2)
    monkeypatch.setattr(config, "READ_PATH_BLOCK", 2)
    monkeypatch.setattr(config, "READ_PATH_OVERLAP_PERCENT", 90)
    monkeypatch.setattr(config, "READ_REPEAT_WARN", 0)
    monkeypatch.setattr(config, "READ_REPEAT_BLOCK", 0)
    (tmp_path / "a.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path)
    ft.WORK_DIR = tmp_path
    sandbox.reset_cache()
    ft.reset_read_cache()
    try:
        first = ft.read_file.func(str(tmp_path / "a.txt"), 1, 3)
        second = ft.read_file.func(str(tmp_path / "a.txt"), 1, 3)
        assert not first.startswith("⛔")
        assert second.startswith("⛔"), "повтор без правки — отказ"
        ft.write_file.func(str(tmp_path / "a.txt"), "alpha\nBETA\ngamma\n", overwrite=True)
        after = ft.read_file.func(str(tmp_path / "a.txt"), 1, 3)
        assert not after.startswith("⛔"), "после правки читать законно"
        assert "BETA" in after
    finally:
        ft.reset_read_cache()
        sandbox.reset_cache()

# ===== read_file: файл целиком одним вызовом и бюджет чтения =====

def _read_whole(tmp_path, monkeypatch, name, lines, max_lines=None, max_chars=None):
    """Пишет файл и читает его без границ; возвращает результат read_file."""
    from mycoder.tools import file_tools as ft
    from mycoder.utils import sandbox

    (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path)
    if max_lines is not None:
        monkeypatch.setattr(config, "MAX_READ_LINES", max_lines)
    if max_chars is not None:
        monkeypatch.setattr(config, "MAX_READ_CHARS", max_chars)
    ft.WORK_DIR = tmp_path
    sandbox.reset_cache()
    ft.reset_read_cache()
    try:
        return ft.read_file.func(str(tmp_path / name))
    finally:
        ft.reset_read_cache()
        sandbox.reset_cache()


def test_read_file_returns_small_file_whole(tmp_path, monkeypatch):
    """Файл до MAX_READ_LINES строк отдаётся целиком: один вызов, без «Дальше»."""
    lines = [f"line {i}" for i in range(1, 121)]
    res = _read_whole(tmp_path, monkeypatch, "small.txt", lines)
    assert "файл целиком" in res, "заголовок должен сообщать, что файл прочитан полностью"
    assert "Дальше:" not in res, "для целого файла подсказки о продолжении быть не должно"
    assert "line 120" in res and "line 1" in res


def test_read_file_default_chunk_uses_max_read_lines(tmp_path, monkeypatch):
    """Файл больше лимита читается порцией ровно MAX_READ_LINES строк с подсказкой."""
    lines = [f"line {i}" for i in range(1, 1001)]
    res = _read_whole(tmp_path, monkeypatch, "big1000.txt", lines, max_lines=400)
    assert "показано 1–400" in res
    assert "start_line=401" in res, "должна быть подсказка, с какой строки продолжать"
    assert "файл целиком" not in res


def test_read_file_budget_below_output_limit(tmp_path, monkeypatch):
    """Бюджет чтения не превышает потолок одного вывода: вывод не срезается молча."""
    lines = [f"line {i} " + "x" * 40 for i in range(1, 501)]
    res = _read_whole(tmp_path, monkeypatch, "wide.txt", lines,
                      max_lines=400, max_chars=20000)
    assert config._read_char_budget <= config._tool_output_limit
    assert len(res) <= config._tool_output_limit, "read_file не должен превышать потолок вывода"
    assert "…[вывод обрезан" not in res, "тихого среза ступенью _clip_tool_outputs быть не должно"



# ===== detect_reread: no-bounds read_file не отравляет покрытие =====
# Регресс: read_file(path) БЕЗ границ на большом файле возвращает только первые
# ~MAX_READ_LINES строк, а read_span отдаёт sentinel (1, 10**9). Раньше он
# записывался в покрытие как «весь файл», и любое порционное продолжение того же
# файла перекрывало его на 100% → ложный reread. Теперь sentinel каппится до
# реально показываемого максимума.

def test_detect_reread_no_bounds_then_chunks_not_loop():
    """read_file(path) без границ + порционное продолжение — НЕ цикл."""
    calls = [_rf("big.cs")] + [_rf("big.cs", s, e) for s, e in [(401, 800), (801, 1200), (1201, 1600)]]
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90, window=0) is None


def test_detect_reread_no_bounds_reread_of_covered_prefix_is_loop():
    """no-bounds повтор поверх уже покрытого префикса — расточительно, ловится."""
    calls = [_rf("big.cs", 1, 400), _rf("big.cs"), _rf("big.cs")]
    key = loopdet.detect_reread(calls, max_reads=3, overlap=90, window=0)
    assert key == "reread:big.cs"


def test_detect_reread_explicit_large_range_not_capped():
    """Явный большой диапазон (1, 2000) не каппится (в отличие от sentinel)."""
    calls = [_rf("big.cs", 1, 2000), _rf("big.cs", 1, 2000), _rf("big.cs", 1, 2000)]
    key = loopdet.detect_reread(calls, max_reads=3, overlap=90, window=0)
    assert key == "reread:big.cs"


def test_detect_reread_no_bounds_max_param():
    """no_bounds_max управляет каппом sentinel: маленький капп → продолжение ловится."""
    calls = [_rf("big.cs")] + [_rf("big.cs", s, e) for s, e in [(2, 10), (11, 20)]]
    # дефолтный капп 400: sentinel → (1, 400), чанки (2,10)/(11,20) внутри → повторы
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90, window=0) == "reread:big.cs"
    # большой капп (>= файла) тоже каппит sentinel, но чанки всё равно внутри покрытия
    assert loopdet.detect_reread(calls, max_reads=3, overlap=90, window=0,
                                 no_bounds_max=10 ** 6) == "reread:big.cs"


# ===== read_file: покрытие по фактически показанным строкам (клиппинг) =====
# Регресс: символьный бюджет обрезает вывод (shown_to < запрошенного e). Раньше
# покрытие писалось как (s, e) — завышенное, и следующий чанк «shown_to+1..»
# перекрывал его → ложный ⛔ на законном продолжении. Теперь пишется (s, shown_to).

def _read_clipped(tmp_path, monkeypatch, spans):
    """Файл с длинными строками (клиппинг по бюджету), прогон read_file по spans."""
    from mycoder.tools import file_tools as ft
    from mycoder.utils import sandbox

    lines = [f"line {i} " + "x" * 30 for i in range(1, 401)]
    (tmp_path / "clip.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "READ_PATH_WARN", 2)
    monkeypatch.setattr(config, "READ_PATH_BLOCK", 3)
    monkeypatch.setattr(config, "READ_PATH_OVERLAP_PERCENT", 90)
    monkeypatch.setattr(config, "READ_REPEAT_WARN", 0)
    monkeypatch.setattr(config, "READ_REPEAT_BLOCK", 0)
    monkeypatch.setattr(config, "WORK_DIR", tmp_path)
    ft.WORK_DIR = tmp_path
    sandbox.reset_cache()
    ft.reset_read_cache()
    try:
        return [ft.read_file.func(str(tmp_path / "clip.txt"), s, e) for s, e in spans]
    finally:
        ft.reset_read_cache()
        sandbox.reset_cache()


def test_read_file_coverage_uses_shown_range(tmp_path, monkeypatch):
    """Клиппинг: продолжение (shown_to+1..) после обрезанного чтения — не блокируется."""
    results = _read_clipped(tmp_path, monkeypatch, [(1, 400), (300, 400), (300, 400)])
    assert "достигнут лимит" in results[0], "первое чтение должно обрезаться бюджетом"
    assert not results[0].startswith("⛔")
    # новый участок после клипа — не повтор (покрытие записано по shown_to, а не по 400)
    assert not results[1].startswith("⛔"), "продолжение после клипа не должно блокироваться"
    # первый повтор (pcount=2) при BLOCK=3 ещё не блокируется
    assert not results[2].startswith("⛔"), "первый повтор (pcount=2) не блокируется при BLOCK=3"
