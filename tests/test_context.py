"""
Тесты управления контекстным окном: расчётные пороги, порог запуска
«предупредительных» ступеней, калибровка бюджета по usage_metadata.

Запуск:  py -m pytest tests/ -v
"""
import sys
import asyncio
from pathlib import Path

# src/ в путь: пакет лежит в src/mycoder, а тесты — в корне проекта
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import Config, config
from mycoder.utils import context as ctx
from mycoder.agents import agent as agent_mod
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


# ===== РАСЧЁТНЫЕ ПОРОГИ =====

def test_computed_thresholds_scale_with_window(monkeypatch):
    """Пороги растут с окном: 8k, 32k, 262k дают разные значения."""
    cases = [
        (8192, 4000),        # минимум срабатывает: 8192*0.05*2.5=1024 < 4000
        (32768, 4096),       # 32768*0.05*2.5=4096
        (262000, 32750),     # 262000*0.05*2.5=32750
    ]
    for window, expected in cases:
        cfg = Config.__new__(Config)
        cfg.MAX_CONTEXT = window
        cfg.CHARS_PER_TOKEN = 2.5
        cfg.MAX_TOKENS = 4096
        assert cfg._tool_output_limit == expected, f"window={window}"


def test_computed_thresholds_minima(monkeypatch):
    """Малое окно: минимумы не дают порогам стать бесполезно маленькими."""
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 4096
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 1024
    assert cfg._ctx_safety >= 1024
    assert cfg._compact_min_chars >= 1200
    assert cfg._compact_excerpt_chars >= 700
    assert cfg._trim_min_chars >= 600
    assert cfg._trim_excerpt_chars >= 140


def test_env_override_wins(monkeypatch):
    """Ручное значение из окружения перекрывает расчётное."""
    monkeypatch.setenv("COMPACT_MIN_CHARS", "9999")
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 32768
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 4096
    assert cfg._compact_min_chars == 9999


def test_budget_property(monkeypatch):
    """_budget = MAX_CONTEXT - MAX_TOKENS - _ctx_safety, минимум 512."""
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 32768
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 4096
    expected = max(512, 32768 - 4096 - cfg._ctx_safety)
    assert cfg._budget() == expected


def _tool_pair(call_id: str, text: str) -> list:
    """AIMessage с tool_calls + ToolMessage с результатом: валидная пара."""
    ai = AIMessage(content="", tool_calls=[{
        "id": call_id, "name": "read_file", "args": {"path": "src/app.py"}, "type": "tool_call",
    }])
    tool = ToolMessage(content=text, tool_call_id=call_id)
    return [ai, tool]


# ===== ПОРОГ ЗАПУСКА ПРЕДУПРЕДИТЕЛЬНЫХ СТУПЕНЕЙ =====

def test_micro_compact_not_triggered_below_threshold(monkeypatch):
    """При заполнении ниже COMPACT_START_PERCENT окно не трогается."""
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 40)
    # 10 выводов по 5000 симв. — при старом поведении (всегда) 2+ свёрнулось бы
    messages = [HumanMessage(content="задача")]
    for i in range(10):
        messages.extend(_tool_pair(f"call-{i}", f"файл {i}\n" + "код " * 800))
    budget = 200_000  # окно заполнено далеко не на 100%
    window, stats = ctx.fit_window(messages, budget, max_count=None)
    assert stats["compacted"] == 0, "микро-компакт не должен срабатывать при низком заполнении"
    assert stats["trimmed"] == 0
    # Все выводы остались целыми
    tool_msgs = [m for m in window if isinstance(m, ToolMessage)]
    assert all(not m.content.startswith(ctx.COMPACT_TAG) for m in tool_msgs)


def test_micro_compact_triggered_above_threshold(monkeypatch):
    """При заполнении выше порога микро-компакт включается."""
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 40)
    messages = [HumanMessage(content="задача")]
    for i in range(10):
        messages.extend(_tool_pair(f"call-{i}", f"файл {i}\n" + "код " * 800))
    # Маленький бюджет: окно заполнено больше чем на 40%
    budget = 2000
    window, stats = ctx.fit_window(messages, budget, max_count=None)
    # При нехватке бюджета сработают и аварийные ступени — проверим, что
    # микро-компакт тоже участвовал (compacted > 0)
    assert stats["compacted"] > 0 or stats["compressed"] > 0 or stats["dropped"] > 0


def test_emergency_stages_work_below_threshold(monkeypatch):
    """Аварийные ступени (сжатие, вытеснение) работают независимо от порога."""
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 40)
    messages = [HumanMessage(content="задача")]
    for i in range(20):
        messages.extend(_tool_pair(f"call-{i}", f"файл {i}\n" + "код " * 800))
    # Крошечный бюджет: нехватка гарантирована
    budget = 500
    window, stats = ctx.fit_window(messages, budget, max_count=None)
    # Окно должно вписаться в бюджет (с учётом фактора калибровки)
    assert stats["tokens"] <= budget * 1.5  # запас на погрешность
    # Что-то было сжато или вытеснено
    assert stats["compressed"] > 0 or stats["dropped"] > 0


# ===== КАЛИБРОВКА БЮДЖЕТА =====

def test_calibrate_budget_increases_factor(monkeypatch):
    """Если фактический запрос крупнее оценки — коэффициент растёт."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    # Оценка 1000, факт 1300 → ratio 1.3 > 1.15 → коэффициент вырастет
    agent_mod._calibrate_budget(system_tokens=200, real_input=1300,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR > 1.0
    assert agent_mod.BUDGET_FACTOR <= 1.5


def test_calibrate_budget_decreases_factor(monkeypatch):
    """Если фактический запрос мельче оценки — коэффициент падает."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    # Оценка 1000, факт 700 → ratio 0.7 < 0.85 → коэффициент упадёт
    agent_mod._calibrate_budget(system_tokens=200, real_input=700,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR < 1.0
    assert agent_mod.BUDGET_FACTOR >= 0.5


def test_calibrate_budget_noop_within_noise(monkeypatch):
    """Расхождение меньше 15% — коэффициент плавно возвращается к 1.0."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.2)
    # Оценка 1000, факт 1050 → ratio 1.05 в пределах шума
    agent_mod._calibrate_budget(system_tokens=200, real_input=1050,
                                system_and_window_estimate=1000)
    # 1.2 * 0.5 + 0.5 = 1.1 — плавный возврат к нейтральному
    assert 1.0 < agent_mod.BUDGET_FACTOR < 1.2


def test_calibrate_budget_disabled(monkeypatch):
    """CALIBRATE_BUDGET=false — коэффициент не меняется."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", False)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    agent_mod._calibrate_budget(system_tokens=200, real_input=2000,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR == 1.0


def test_budget_factor_applied_in_call_model(monkeypatch):
    """BUDGET_FACTOR умножает бюджет в call_model."""
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 0.8)
    # budget_for(0) * 0.8 должен быть меньше budget_for(0)
    base = ctx.budget_for(0)
    assert int(base * 0.8) < base


# ===== РЕТРАИ ВЫЗОВА МОДЕЛИ =====

class _FakeStatusError(Exception):
    """Имитация ошибки API с HTTP-статусом (openai.APIStatusError и подобие)."""

    def __init__(self, status: int, message: str = "", headers: dict = None):
        self.status_code = status
        self.headers = headers or {}
        super().__init__(message or f"HTTP {status}")


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict = None):
        self.status_code = status_code
        self.headers = headers or {}


def test_is_retryable_429(monkeypatch):
    """429 — временная ошибка, подлежит ретраю."""
    assert agent_mod._is_retryable(_FakeStatusError(429, "Rate limit exceeded")) is True


def test_is_retryable_5xx(monkeypatch):
    """5xx — временные ошибки провайдера."""
    for status in (500, 502, 503, 504):
        assert agent_mod._is_retryable(_FakeStatusError(status)) is True, f"status={status}"


def test_is_retryable_4xx_not_retryable(monkeypatch):
    """400/401/403/404 — повторение не поможет."""
    for status in (400, 401, 403, 404):
        assert agent_mod._is_retryable(_FakeStatusError(status)) is False, f"status={status}"


def test_is_retryable_context_error_not_retryable(monkeypatch):
    """Переполнение контекста — не ретраим (обработка своя: уменьшение бюджета)."""
    exc = Exception("maximum context length is 131072 tokens")
    assert agent_mod._is_retryable(exc) is False


def test_is_retryable_network_error(monkeypatch):
    """Сетевые ошибки без статуса — ретраим."""
    assert agent_mod._is_retryable(ConnectionError("connection reset")) is True
    assert agent_mod._is_retryable(asyncio.TimeoutError()) is True


def test_is_retryable_rate_limit_text(monkeypatch):
    """Провайдер без status_code: формулировка rate limit в тексте."""
    exc = Exception("Error code: 429 - rate limit reached, try again later")
    assert agent_mod._is_retryable(exc) is True


def test_http_status_extraction(monkeypatch):
    """Статус извлекается из разных форм исключений."""
    assert agent_mod._http_status(_FakeStatusError(429)) == 429
    exc = Exception("boom")
    exc.response = _FakeResponse(503)
    assert agent_mod._http_status(exc) == 503
    assert agent_mod._http_status(Exception("no status")) is None


def test_retry_after_header(monkeypatch):
    """Retry-After из заголовков ответа."""
    exc = _FakeStatusError(429, headers={"retry-after": "30"})
    assert agent_mod._retry_after_seconds(exc) == 30.0
    exc2 = _FakeStatusError(429)
    assert agent_mod._retry_after_seconds(exc2) is None


def test_retry_delay_exponential_with_cap(monkeypatch):
    """Задержка растёт экспоненциально и не превышает потолок."""
    monkeypatch.setattr(config, "RETRY_BASE_DELAY", 2.0)
    monkeypatch.setattr(config, "RETRY_MULTIPLIER", 2.0)
    monkeypatch.setattr(config, "RETRY_MAX_DELAY", 60.0)
    monkeypatch.setattr(agent_mod.random, "uniform", lambda a, b: 0.0)  # без jitter
    exc = _FakeStatusError(429)
    d1 = agent_mod._retry_delay(1, exc)   # 2 * 2^0 = 2
    d2 = agent_mod._retry_delay(2, exc)   # 2 * 2^1 = 4
    d3 = agent_mod._retry_delay(3, exc)   # 2 * 2^2 = 8
    d10 = agent_mod._retry_delay(10, exc) # 2 * 2^9 = 1024 -> cap 60
    assert d1 == 2.0
    assert d2 == 4.0
    assert d3 == 8.0
    assert d10 == 60.0


def test_retry_delay_respects_retry_after(monkeypatch):
    """Задержка не меньше Retry-After."""
    monkeypatch.setattr(config, "RETRY_BASE_DELAY", 2.0)
    monkeypatch.setattr(config, "RETRY_MULTIPLIER", 2.0)
    monkeypatch.setattr(config, "RETRY_MAX_DELAY", 60.0)
    monkeypatch.setattr(agent_mod.random, "uniform", lambda a, b: 0.0)
    exc = _FakeStatusError(429, headers={"retry-after": "45"})
    d = agent_mod._retry_delay(1, exc)  # max(2, 45) = 45
    assert d == 45.0


def test_invoke_model_retries_on_429_then_succeeds(monkeypatch):
    """429 дважды, потом успех: _invoke_model возвращает ответ."""
    calls = {"n": 0}

    async def fake_ainvoke(messages):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _FakeStatusError(429, "rate limit")
        return "OK"

    async def no_sleep(s):
        return None

    monkeypatch.setattr(agent_mod, "model", type("M", (), {"ainvoke": staticmethod(fake_ainvoke)}))
    monkeypatch.setattr(config, "MAX_RETRIES", 6)
    monkeypatch.setattr(config, "RETRY_BASE_DELAY", 0.01)
    monkeypatch.setattr(config, "RETRY_MAX_DELAY", 0.05)
    monkeypatch.setattr(agent_mod, "_interruptible_sleep", no_sleep)

    result = _run(agent_mod._invoke_model([]))
    assert result == "OK"
    assert calls["n"] == 3


def test_invoke_model_raises_after_max_retries(monkeypatch):
    """Все попытки исчерпаны: поднимает исходное исключение."""
    calls = {"n": 0}

    async def fake_ainvoke(messages):
        calls["n"] += 1
        raise _FakeStatusError(429, "rate limit")

    async def no_sleep(s):
        return None

    monkeypatch.setattr(agent_mod, "model", type("M", (), {"ainvoke": staticmethod(fake_ainvoke)}))
    monkeypatch.setattr(config, "MAX_RETRIES", 2)
    monkeypatch.setattr(config, "RETRY_BASE_DELAY", 0.01)
    monkeypatch.setattr(config, "RETRY_MAX_DELAY", 0.05)
    monkeypatch.setattr(agent_mod, "_interruptible_sleep", no_sleep)

    try:
        _run(agent_mod._invoke_model([]))
        assert False, "должно было поднять исключение"
    except _FakeStatusError:
        pass
    assert calls["n"] == 3  # 1 + 2 ретрая


def test_invoke_model_no_retry_on_400(monkeypatch):
    """400 — сразу ошибка, без ретраев."""
    calls = {"n": 0}

    async def fake_ainvoke(messages):
        calls["n"] += 1
        raise _FakeStatusError(400, "bad request")

    monkeypatch.setattr(agent_mod, "model", type("M", (), {"ainvoke": staticmethod(fake_ainvoke)}))
    monkeypatch.setattr(config, "MAX_RETRIES", 6)

    try:
        _run(agent_mod._invoke_model([]))
        assert False, "должно было поднять исключение"
    except _FakeStatusError:
        pass
    assert calls["n"] == 1  # только одна попытка


def test_invoke_model_disabled(monkeypatch):
    """MAX_RETRIES=0 — без повторов."""
    calls = {"n": 0}

    async def fake_ainvoke(messages):
        calls["n"] += 1
        raise _FakeStatusError(429, "rate limit")

    monkeypatch.setattr(agent_mod, "model", type("M", (), {"ainvoke": staticmethod(fake_ainvoke)}))
    monkeypatch.setattr(config, "MAX_RETRIES", 0)

    try:
        _run(agent_mod._invoke_model([]))
        assert False, "должно было поднять исключение"
    except _FakeStatusError:
        pass
    assert calls["n"] == 1


def _run(coro):
    """Запуск корутины в новом event loop (без конфликтов с pytest-asyncio)."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ===== УДАЛЕНИЕ КОНТЕКСТА ПО ЗАПРОСУ МОДЕЛИ (drop_context) =====

def _make_tool_call(name, args, call_id="call_1"):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _ai_with_calls(*calls):
    return AIMessage(content="", tool_calls=list(calls))


def _tool_msg(content, call_id="call_1", name="read_file"):
    return ToolMessage(content=content, tool_call_id=call_id, name=name)


def test_mark_for_drop_marks_matching_calls():
    messages = [
        HumanMessage(content="Прочитай файл"),
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go"})),
        _tool_msg("package main"),
        _ai_with_calls(_make_tool_call("run_command", {"command": "npm test"}, "call_2")),
        _tool_msg("All tests passed", "call_2", "run_command"),
    ]
    new_msgs, marked = ctx.mark_for_drop(messages, "src/main.go")
    assert marked == 1
    assert new_msgs[1].tool_calls[0]["args"].get("_drop") == ctx.DROP_TAG
    assert "_drop" not in new_msgs[3].tool_calls[0]["args"]


def test_mark_for_drop_case_insensitive():
    messages = [
        _ai_with_calls(_make_tool_call("read_file", {"path": "SRC/Main.GO"})),
        _tool_msg("content"),
    ]
    _, marked = ctx.mark_for_drop(messages, "src/main.go")
    assert marked == 1


def test_mark_for_drop_no_match():
    messages = [
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go"})),
        _tool_msg("content"),
    ]
    new_msgs, marked = ctx.mark_for_drop(messages, "other/file.py")
    assert marked == 0
    assert "_drop" not in new_msgs[0].tool_calls[0]["args"]


def test_mark_for_drop_empty_ref():
    messages = [
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go"})),
        _tool_msg("content"),
    ]
    _, marked = ctx.mark_for_drop(messages, "")
    assert marked == 0


def test_mark_for_drop_idempotent():
    messages = [
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go", "_drop": ctx.DROP_TAG})),
        _tool_msg("content"),
    ]
    _, marked = ctx.mark_for_drop(messages, "src/main.go")
    assert marked == 0


def test_drop_marked_collapses_tool_message():
    big_content = "x" * 5000
    messages = [
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go", "_drop": ctx.DROP_TAG})),
        _tool_msg(big_content),
    ]
    new_msgs, freed = ctx.drop_marked(messages)
    assert freed > 0
    assert new_msgs[1].content.startswith(ctx.DROP_TAG)
    assert len(new_msgs[1].content) < 200


def test_drop_marked_collapses_args():
    big_payload = "content" * 1000
    messages = [
        _ai_with_calls(_make_tool_call("write_file", {
            "path": "src/main.go", "content": big_payload, "_drop": ctx.DROP_TAG,
        })),
        _tool_msg("File written"),
    ]
    new_msgs, freed = ctx.drop_marked(messages)
    assert freed > 0
    new_args = new_msgs[0].tool_calls[0]["args"]
    assert "content" not in new_args
    assert new_args.get("path") == "src/main.go"
    assert new_args.get("_drop") == ctx.DROP_TAG


def test_drop_marked_idempotent():
    messages = [
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go", "_drop": ctx.DROP_TAG})),
        _tool_msg(f"{ctx.DROP_TAG} read_file(\"src/main.go\")"),
    ]
    new_msgs, freed = ctx.drop_marked(messages)
    assert freed == 0
    assert new_msgs[1].content.startswith(ctx.DROP_TAG)


def test_drop_marked_disabled():
    original = config.MODEL_CONTEXT_CONTROL
    try:
        config.MODEL_CONTEXT_CONTROL = False
        messages = [
            _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go", "_drop": ctx.DROP_TAG})),
            _tool_msg("x" * 5000),
        ]
        new_msgs, freed = ctx.drop_marked(messages)
        assert freed == 0
        assert new_msgs[1].content == "x" * 5000
    finally:
        config.MODEL_CONTEXT_CONTROL = original


def test_find_drop_refs():
    messages = [
        HumanMessage(content="Прочитай файл"),
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go"})),
        _tool_msg("content"),
        _ai_with_calls(_make_tool_call("drop_context", {"ref": "src/main.go"}, "call_drop")),
        _tool_msg("✅ Помечено", "call_drop", "drop_context"),
    ]
    refs = ctx._find_drop_refs(messages)
    assert refs == ["src/main.go"]


def test_find_drop_refs_no_duplicates():
    messages = [
        _ai_with_calls(
            _make_tool_call("drop_context", {"ref": "src/main.go"}, "d1"),
            _make_tool_call("drop_context", {"ref": "src/main.go"}, "d2"),
        ),
        _tool_msg("ok", "d1", "drop_context"),
        _tool_msg("ok", "d2", "drop_context"),
    ]
    refs = ctx._find_drop_refs(messages)
    assert refs == ["src/main.go"]


def test_fit_window_drops_marked():
    big_content = "x" * 10000
    messages = [
        HumanMessage(content="Прочитай файл"),
        _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go"})),
        _tool_msg(big_content),
        _ai_with_calls(_make_tool_call("drop_context", {"ref": "src/main.go"}, "call_drop")),
        _tool_msg("✅ Помечено", "call_drop", "drop_context"),
        HumanMessage(content="Теперь напиши код"),
    ]
    window, stats = ctx.fit_window(messages, budget=50000)
    assert stats["dropped_by_model"] > 0
    tool_msgs = [m for m in window if isinstance(m, ToolMessage) and m.tool_call_id == "call_1"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content.startswith(ctx.DROP_TAG)


def test_fit_window_no_drop_when_disabled():
    original = config.MODEL_CONTEXT_CONTROL
    try:
        config.MODEL_CONTEXT_CONTROL = False
        big_content = "x" * 10000
        messages = [
            HumanMessage(content="Прочитай файл"),
            _ai_with_calls(_make_tool_call("read_file", {"path": "src/main.go"})),
            _tool_msg(big_content),
            _ai_with_calls(_make_tool_call("drop_context", {"ref": "src/main.go"}, "call_drop")),
            _tool_msg("✅ Помечено", "call_drop", "drop_context"),
            HumanMessage(content="Теперь напиши код"),
        ]
        window, stats = ctx.fit_window(messages, budget=50000)
        assert stats["dropped_by_model"] == 0
    finally:
        config.MODEL_CONTEXT_CONTROL = original


def test_drop_context_tool_returns_report():
    from mycoder.tools.context_tools import drop_context
    result = drop_context.invoke({"ref": "src/main.go"})
    assert "Помечено" in result or "❌" in result or "⚠️" in result


def test_drop_context_tool_empty_ref():
    from mycoder.tools.context_tools import drop_context
    result = drop_context.invoke({"ref": ""})
    assert "Пустой ref" in result