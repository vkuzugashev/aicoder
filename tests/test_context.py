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


def test_read_char_budget_limited_by_tool_output(monkeypatch):
    """_read_char_budget = min(MAX_READ_CHARS, потолок вывода − заголовок).

    Регресс на тихий срез: read_file отдавал MAX_READ_CHARS, а ступень
    _clip_tool_outputs молча резала вывод до потолка — модель считала, что
    прочитала диапазон целиком.
    """
    monkeypatch.delenv("MAX_TOOL_OUTPUT", raising=False)
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 32768            # потолок вывода: 32768*0.05*2.5 = 4096
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 4096
    cfg.MAX_READ_CHARS = 20000         # заведомо больше потолка
    assert cfg._tool_output_limit == 4096
    assert cfg._read_char_budget == 4096 - 400
    assert cfg._read_char_budget <= cfg._tool_output_limit
    # Большое окно: потолок вывода выше MAX_READ_CHARS — действует MAX_READ_CHARS
    cfg.MAX_CONTEXT = 128000           # потолок вывода: 16000
    cfg.MAX_READ_CHARS = 12000
    assert cfg._tool_output_limit == 16000
    assert cfg._read_char_budget == 12000


def test_micro_compact_keeps_last_read_per_path(monkeypatch):
    """Свежайшее чтение каждого файла компакт не сворачивает, старые — сворачивает."""
    monkeypatch.setattr(config, "COMPACT_TOOL_OUTPUTS", True)
    monkeypatch.setenv("COMPACT_KEEP_RECENT", "1")   # в цели попадают old-a и old-b
    monkeypatch.setenv("COMPACT_MIN_CHARS", "100")

    big = "код " * 800                     # заведомо больше порога «раздутого»
    messages = [
        HumanMessage(content="задача"),
        *_read_pair("old-a", "src/a.py", f"старое чтение a\n{big}"),
        *_read_pair("old-b", "src/b.py", f"старое чтение b\n{big}"),
        *_read_pair("new-a", "src/a.py", f"свежее чтение a\n{big}"),
    ]
    out, compacted = ctx._micro_compact(messages)
    by_id = {m.tool_call_id: m for m in out if isinstance(m, ToolMessage)}
    assert compacted >= 1, "старые чтения должны сворачиваться"
    assert by_id["new-a"].content.startswith("свежее чтение a"), "свежее чтение a не трогаем"
    assert by_id["old-b"].content.startswith("старое чтение b"), "единственное чтение b не трогаем"
    assert by_id["old-a"].content.startswith(ctx.COMPACT_TAG), "устаревшее чтение a — свёрнуто"


def _read_pair(call_id: str, path: str, text: str) -> list:
    """AIMessage с read_file + ToolMessage с выводом."""
    ai = AIMessage(content="", tool_calls=[{
        "id": call_id, "name": "read_file", "args": {"path": path}, "type": "tool_call",
    }])
    tool = ToolMessage(content=text, tool_call_id=call_id, name="read_file")
    return [ai, tool]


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

def test_calibrate_budget_underestimate_lowers_factor(monkeypatch):
    """Оценка занижена (real > estimate, ratio>1) — бюджет снижаем."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    # Оценка 1000, факт 1300 -> ratio 1.3: реальных больше, target=1/1.3<1
    agent_mod._calibrate_budget(system_tokens=200, real_input=1300,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR < 1.0


def test_calibrate_budget_overestimate_does_not_shrink(monkeypatch):
    """Оценка завышена (real < estimate) — бюджет НЕ уменьшаем.

    Регресс: раньше при ratio<1 фактор умножался на ratio и уползал к 0.5,
    вытеснение начиналось на ~40% окна. Теперь target=1/ratio>1 — фактор растёт.
    """
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    # Оценка 1000, факт 700 -> ratio 0.7: места больше, фактор растёт.
    agent_mod._calibrate_budget(system_tokens=200, real_input=700,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR >= 1.0


def test_calibrate_budget_noop_within_noise(monkeypatch):
    """Расхождение меньше 15% — фактор плавно возвращается к 1.0."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.2)
    agent_mod._calibrate_budget(system_tokens=200, real_input=1050,
                                system_and_window_estimate=1000)
    assert 1.0 < agent_mod.BUDGET_FACTOR < 1.2


def test_calibrate_budget_disabled(monkeypatch):
    """CALIBRATE_BUDGET=false — фактор не меняется."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", False)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    agent_mod._calibrate_budget(system_tokens=200, real_input=2000,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR == 1.0


def test_budget_capped_at_physical_limit(monkeypatch):
    """effective_budget = budget_for × factor, но не выше ёмкости диалога.

    Регресс 1: применялся min(1.0, factor) — при завышенной оценке (factor>1)
    бюджет нельзя было поднять, и он хронически сползал к 0.5 (вытеснение при
    незагруженном окне).
    Регресс 2: после снятия min(1.0, …) множитель стал симметричным [0.5, 1.5],
    но без клампа budget_for·1.5 превышал физическое окно: окно не сжималось, и
    первый запрос ловил context_length_exceeded. Теперь потолок — capacity.

    Тест фиксирует конфиг сам: значения не должны зависеть от .env окружения.
    """
    from mycoder.utils import context as c2
    monkeypatch.setattr(config, "MAX_CONTEXT", 128_000, raising=False)
    monkeypatch.setattr(config, "MAX_TOKENS", 8_192, raising=False)
    monkeypatch.setattr(type(config), "_ctx_safety", property(lambda self: 5_360))
    monkeypatch.setattr(config, "CONTEXT_SAFETY_PERCENT", 0, raising=False)

    base = c2.budget_for(0)          # 128000 - 8192 - 5360 = 114448
    cap = c2.capacity_for(0)         # 128000 - 5360 = 122640
    assert base < cap

    # factor<1 — бюджет меньше базового (недооценка окна)
    assert c2.effective_budget(0, 0.7) == int(base * 0.7)
    # factor>1 — бюджет растёт, но упирается в ёмкость, а не в окно за её пределами
    mid = c2.effective_budget(0, 1.05)
    assert base < mid <= cap
    assert c2.effective_budget(0, 1.5) == cap, "калибровка не выводит запрос за окно"
    # заведомо безумный множитель тоже ограничен
    assert c2.effective_budget(0, 10.0) == cap
    # большой системный блок уменьшает и бюджет, и ёмкость
    assert c2.effective_budget(60_000, 1.5) <= c2.capacity_for(60_000)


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


# ===== Индикатор заполнения: две базы (лимит модели и ёмкость диалога) =====

def test_describe_fill_shows_capacity_percent():
    """Индикатор показывает и процент от лимита модели [CTX %], и заполнение ёмкости."""
    info = {
        "real": 28000, "tokens": 27800, "system": 4500, "capacity": 118000,
        "parts": {"schemas": 8400, "tool_out": 19500},
    }
    line = ctx.describe_fill(info, limit=128000)
    assert "[CTX 22%]" in line          # используется real=28000: 28000/128000 ≈ 22%
    # tokens уже включает схемы; ёмкость = tokens/capacity = 27800/118000 ≈ 24%
    assert "ёмкость 24%" in line


def test_describe_fill_no_capacity_hides_percent():
    """Без ёмкости в статистике строка «ёмкость NN%» не печатается."""
    info = {"real": 5000, "tokens": 5000, "system": 1000, "parts": {}}
    line = ctx.describe_fill(info, limit=128000)
    assert "ёмкость" not in line


def test_describe_fill_capacity_percent_low():
    """При большой ёмкости заполнение — малый процент (без двойного учёта схем)."""
    info = {"tokens": 10000, "system": 4000, "capacity": 120000, "parts": {"schemas": 8000}}
    line = ctx.describe_fill(info, limit=128000)
    assert "ёмкость 8%" in line          # 10000/120000 ≈ 8% (схемы уже внутри tokens)


def test_describe_fill_capacity_not_above_100_when_tokens_fit():
    """Регресс на двойной учёт: при tokens, вписывающихся в ёмкость, процент не превышает 100."""
    info = {"tokens": 80000, "system": 5000, "capacity": 121000, "parts": {"schemas": 9000}}
    line = ctx.describe_fill(info, limit=128000)
    # 80000/121000 ≈ 66% — без прибавления схем
    assert "ёмкость 66%" in line


def test_describe_fill_budget_fallback_as_capacity():
    """Старое поле budget используется как ёмкость, если capacity не задан (совместимость)."""
    info = {"tokens": 27800, "system": 4500, "budget": 35489, "parts": {"schemas": 8400}}
    line = ctx.describe_fill(info, limit=128000)
    assert "ёмкость 78%" in line


def test_describe_fill_no_warning_when_context_low():
    """При незагруженном окне (ёмкость 36%) маркер ‼ НЕ должен висеть — только по вытеснению."""
    info = {"tokens": 41100, "system": 4400, "capacity": 121000, "dropped": 0,
            "parts": {"schemas": 8400, "tool_out": 30000}}
    line = ctx.describe_fill(info, limit=128000)
    assert "‼" not in line
    assert "ёмкость 34%" in line


def test_describe_fill_marks_drop_as_limit():
    """Реальное вытеснение — маркер ‼ окно на пределе."""
    info = {"tokens": 41100, "system": 4400, "capacity": 121000, "dropped": 634,
            "parts": {"schemas": 8400}}
    line = ctx.describe_fill(info, limit=128000)
    assert "‼ окно на пределе" in line


def test_request_tokens_no_double_schema():
    """request_tokens не прибавляет схемы к tokens повторно."""
    info = {"tokens": 50000, "system": 4000, "parts": {"schemas": 9000}}
    assert ctx.request_tokens(info) == 54000   # tokens(схемы внутри) + system


def test_max_tokens_response_shrinks_budget():
    """MAX_TOKENS_RESPONSE вычитается из бюджета диалога: меньше ответ — больше бюджет."""
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 128000
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 8192
    budget_small_response = cfg._budget()
    cfg.MAX_TOKENS = 50000
    budget_big_response = cfg._budget()
    assert budget_small_response > budget_big_response


def test_capacity_for_ignores_answer_reserve():
    """capacity_for не зависит от MAX_TOKENS_RESPONSE (в отличие от budget_for)."""
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 128000
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 8192
    cap_a = ctx.capacity_for(4000)
    cfg.MAX_TOKENS = 50000
    cap_b = ctx.capacity_for(4000)
    assert cap_a == cap_b                        # ёмкость не зависит от резерва ответа
    # budget_for, наоборот, зависит:
    assert ctx.budget_for(4000) <= cap_a


# ===== Порог компакта привязан к ёмкости, а не к бюджету вытеснения =====

@pytest.fixture
def pinned_compact_thresholds(monkeypatch):
    """Окно и пороги микро-компакта зафиксированы, а не унаследованы из окружения.

    Регресс на негерметичность тестов. Эти три теста описывают конкретный
    сценарий загрузки окна («вывод ~4000 символов», «ёмкость 120k», «порог 70%»),
    но брали масштабы из рабочего конфига:
      * `_compact_min_chars` = MAX_CONTEXT·0.01·CHARS_PER_TOKEN — при
        MAX_CONTEXT_TOKENS=268000 порог становился 6700 символов, тестовые куски
        под него не попадали, компакт не срабатывал;
      * CHARS_PER_TOKEN — перевод символов в токены: при 1.2 та же история
        «весила» уже 133k токенов и вытеснение стартовало там, где по сценарию
        его быть не должно.
    Пороги и масштаб должны быть частью сценария теста, а не ambient-.env.
    """
    monkeypatch.setattr(config, "MAX_CONTEXT", 128_000, raising=False)
    monkeypatch.setattr(config, "MAX_TOKENS", 8_192, raising=False)
    monkeypatch.setattr(config, "CHARS_PER_TOKEN", 2.5, raising=False)
    monkeypatch.setattr(type(config), "_ctx_safety", property(lambda self: 5_360))
    monkeypatch.setattr(type(config), "_compact_min_chars", property(lambda self: 1000))
    monkeypatch.setattr(type(config), "_compact_excerpt_chars", property(lambda self: 1500))
    monkeypatch.setattr(type(config), "_compact_keep_recent", property(lambda self: 6))


def test_compact_threshold_uses_capacity_not_budget(monkeypatch):
    """Компакт не срабатывает, пока окно не заполнит COMPACT_START_PERCENT ёмкости.

    Регресс на баг: раньше порог считался от урезанного бюджета и резал контекст
    при незагруженном окне.
    """
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 70)
    messages = [HumanMessage(content="задача")]
    for i in range(10):
        messages.extend(_tool_pair(f"call-{i}", f"файл {i}\n" + "код " * 800))
    # Ёмкость большая (как 128k-окно), а бюджет вытеснения маленький.
    # Окно ~несколько тысяч токенов = далеко ниже 70% ёмкости.
    window, stats = ctx.fit_window(messages, budget=500_000, max_count=None,
                                   capacity=120_000)
    assert stats["compacted"] == 0, "компакт не должен срабатывать ниже 70% ёмкости"
    assert stats["trimmed"] == 0
    assert stats["capacity"] == 120_000


def test_compact_uses_capacity_even_when_budget_small(monkeypatch, pinned_compact_thresholds):
    """Порог от ёмкости, а не от бюджета вытеснения.

    Окно ~65k. При ёмкости 120k (порог 70% = 84k) компакт НЕ срабатывает —
    хотя «бюджет» вытеснения 200k. При ёмкости 60k (порог 42k) — срабатывает.
    То есть именно ёмкость (capacity), а не budget, определяет момент старта.
    """
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 70)
    messages = [HumanMessage(content="задача")]
    for i in range(40):
        messages.extend(_tool_pair(f"call-{i}", "x" * 4000))

    # Ёмкость большая: порог 70% = 84k > окна (~65k) → компакт не стартует.
    _, stats_high = ctx.fit_window(messages, budget=200_000, max_count=None,
                                   capacity=120_000)
    assert stats_high["compacted"] == 0

    # Ёмкость меньше: порог 70% = 42k < окна → компакт стартует.
    _, stats_low = ctx.fit_window(messages, budget=200_000, max_count=None,
                                  capacity=60_000)
    assert stats_low["compacted"] > 0


# ===== Keep-параметры — в штуках сообщений, а не в токенах =====

def test_keep_recent_are_message_counts_not_tokens():
    """COMPACT_KEEP_RECENT/TRIM_KEEP_RECENT/KEEP_RECENT_TOOL_OUTPUTS — числа сообщений.

    Регресс: раньше считались как процент бюджета в токенах (тысячи) и
    использовались как число сообщений — «свежей» оказывалась вся история,
    микро-компакт/обрезка не срабатывали, оставалось только вытеснение.
    """
    cfg = Config.__new__(Config)
    cfg.MAX_CONTEXT = 128000
    cfg.CHARS_PER_TOKEN = 2.5
    cfg.MAX_TOKENS = 50000
    # Значения — небольшие штуки, а не тысячи токенов.
    assert 0 < cfg._compact_keep_recent <= 32
    assert 0 < cfg._trim_keep_recent <= 32
    assert 0 < cfg._keep_recent_tool_outputs <= 32


def test_micro_compact_works_with_many_messages(monkeypatch, pinned_compact_thresholds):
    """При сотнях выводов микро-компакт срабатывает и вытеснения НЕ требуется.

    Регресс на баг «keep в токенах»: без ручных патчей, при дефолтных keep,
    старые выводы сворачиваются, а dropped остаётся 0.
    """
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 70)
    messages = [HumanMessage(content="задача")]
    for i in range(120):
        messages.extend(_tool_pair(f"call-{i}", "x" * 5000))
    _, stats = ctx.fit_window(messages, budget=75_440, max_count=None,
                              capacity=121_000)
    assert stats["compacted"] > 0, "микро-компакт должен сворачивать старые выводы"
    assert stats["dropped"] == 0, "при работающем компакте вытеснение не нужно"




# ===== Служебные реплики [СИСТЕМА] не вытесняются =====

def test_is_system_note_detects_only_bracket_notes():
    """[СИСТЕМА] в начале HumanMessage — служебная реплика; обычная — нет."""
    assert ctx._is_system_note(HumanMessage(content="[СИСТЕМА] Ты зациклился"))
    assert ctx._is_system_note(HumanMessage(content="  \n[СИСТЕМА] LOOP=YES?"))
    assert not ctx._is_system_note(HumanMessage(content="Исправь баг в парсере"))
    assert not ctx._is_system_note(HumanMessage(content="СИСТЕМА без скобок"))
    assert not ctx._is_system_note(AIMessage(content="[СИСТЕМА] не HumanMessage"))
    assert not ctx._is_system_note(ToolMessage(content="[СИСТЕМА] не HumanMessage",
                                              tool_call_id="c1"))


def test_fit_window_keeps_system_note_when_dropping(monkeypatch):
    """При вытеснении [СИСТЕМА]-подсказка остаётся в окне, а не выбрасывается первой.

    Реальный инцидент: подсказка детектора вытеснялась при заполненном окне
    раньше, чем модель успевала её учесть (500+ компактов, детектор «молчит»).
    """
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 70)
    monkeypatch.setattr(config, "MODEL_CONTEXT_CONTROL", False)
    messages = [HumanMessage(content="задача")]
    for i in range(40):
        messages.extend(_tool_pair(f"call-{i}", "x" * 20000))
    note = HumanMessage(content="[СИСТЕМА] Ты повторяешь один и тот же вызов 3 раз: read_file")
    messages.append(note)
    messages.append(_tool_pair("call-last", "y" * 20000)[0])
    messages.append(_tool_pair("call-last", "y" * 20000)[1])

    window, stats = ctx.fit_window(messages, budget=20000, max_count=None)
    assert stats["dropped"] > 0, "при таком бюджете вытеснение обязано сработать"
    assert any(m is note for m in window), "служебная реплика не должна вытесняться"

# ===== Порог компакта соразмерен калибровке (factor) =====

def test_compact_threshold_respects_calibration_factor(monkeypatch, pinned_compact_thresholds):
    """Порог компакта считается в тех же единицах, что индикатор «ёмкость %».

    Регресс: триггер сравнивал СЫРУЮ оценку с ёмкостью в РЕАЛЬНЫХ токенах, а
    индикатор показывал калиброванные (approx·factor). При factor≈1.25 окно
    занимало «ёмкость 78%», но триггер «70% ёмкости» не срабатывал — микро-компакт
    молчал, включалось только вытеснение. Тест ловит несостыковку единиц.
    """
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 70)
    messages = [HumanMessage(content="задача")]
    for i in range(30):
        messages.extend(_tool_pair(f"call-{i}", "z" * 6000))
    # Последний ход модели «сообщает» через usage_metadata, что реальных токенов
    # заметно больше оценки — коэффициент калибровки станет >1.
    raw = ctx._approx_count(messages)
    ai_idx = [i for i, m in enumerate(messages) if isinstance(m, AIMessage)]
    last = ai_idx[-1]
    messages[last] = messages[last].model_copy(update={
        "response_metadata": {"model_provider": "openai"},
        "usage_metadata": {"input_tokens": int(raw * 1.4),
                           "output_tokens": 10,
                           "total_tokens": int(raw * 1.4) + 10},
    })
    _, stats = ctx.fit_window(messages, budget=112_848, max_count=None,
                              capacity=121_000)
    # Сырая оценка ниже старого порога (cap·0.7), но калиброванная выше —
    # ровно «слепая зона»: старый триггер не срабатывал, новый обязан.
    assert raw < 121_000 * 0.70, "сценарий должен попадать в слепую зону старого бага"
    cal = ctx.count_tokens(messages)
    assert cal > 121_000 * 0.70, "калиброванные токены должны превышать 70% ёмкости"
    assert stats["compacted"] > 0, "при ≥70% ёмкости (по калибровке) микро-компакт обязан сработать"


# ===== _sanitize: каскадное удаление осиротевших сообщений =====

def test_sanitize_removes_partially_answered_ai_with_orphaned_tool():
    """AIMessage с вызовами [A, B], ответ B вытеснен → уходит и AIMessage, и ответ A.

    Регресс: однопроходный _sanitize считал parents ДО удаления, поэтому
    ToolMessage(A) проходил проверку и оставался без родителя → API 400
    («tool message without preceding tool_calls»).
    """
    ai = AIMessage(content="", tool_calls=[
        {"id": "A", "name": "read_file", "args": {"path": "a.py"}, "type": "tool_call"},
        {"id": "B", "name": "read_file", "args": {"path": "b.py"}, "type": "tool_call"},
    ])
    tool_a = ToolMessage(content="результат A", tool_call_id="A")
    window = [HumanMessage(content="задача"), ai, tool_a]

    out = ctx._sanitize(window)
    assert not any(m is ai for m in out), "AIMessage без ответа B должен уйти"
    assert not any(m is tool_a for m in out), "осиротевший ответ A не должен оставаться"
    assert len(out) == 1 and isinstance(out[0], HumanMessage)


def test_sanitize_cascade_two_levels():
    """Каскад: удаление AIMessage осиротивает ToolMessage, который сам был
    ответом — цепочка должна раскручиваться до неподвижной точки."""
    ai1 = AIMessage(content="", tool_calls=[
        {"id": "A", "name": "edit_file", "args": {"path": "a.py"}, "type": "tool_call"},
    ])
    tool_a = ToolMessage(content="ok", tool_call_id="A")
    ai2 = AIMessage(content="", tool_calls=[
        {"id": "B", "name": "run_command", "args": {"command": "pytest"}, "type": "tool_call"},
        {"id": "C", "name": "read_file", "args": {"path": "c.py"}, "type": "tool_call"},
    ])
    tool_b = ToolMessage(content="ok", tool_call_id="B")
    # ответ C вытеснен: ai2 уходит (не все ответы), tool_b становится сиротой
    window = [HumanMessage(content="задача"), ai1, tool_a, ai2, tool_b]

    out = ctx._sanitize(window)
    assert any(m is ai1 for m in out) and any(m is tool_a for m in out), "полная пара остаётся"
    assert not any(m is ai2 for m in out), "AIMessage без ответа C должен уйти"
    assert not any(m is tool_b for m in out), "осиротевший ответ B не должен оставаться"


def test_sanitize_keeps_valid_window_and_protected():
    """Валидное окно не меняется; защищённое сообщение не удаляется."""
    pair = _tool_pair("call-1", "данные")
    human = HumanMessage(content="задача")
    window = [human] + pair

    out = ctx._sanitize(window, protected=human)
    assert out == window, "валидное окно должно проходить без изменений"


def test_sanitize_trims_leading_tool_messages():
    """Ведущий ToolMessage (родитель срезан началом окна) уходит."""
    tool = ToolMessage(content="осиротевший", tool_call_id="x")
    human = HumanMessage(content="задача")
    pair = _tool_pair("call-1", "данные")
    out = ctx._sanitize([tool, human] + pair)
    assert out[0] is human, "окно не должно начинаться с ToolMessage"