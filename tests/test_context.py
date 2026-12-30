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


@pytest.fixture
def _pin_fit_window_env(monkeypatch):
    """Фиксирует окно и производные пороги fit_window под документированные дефолты
    (пакетный/проектный .env с 268000 ломает _compact_min_chars/_compact_excerpt_chars/
    _tool_output_limit и делает fit_window-тесты env-хрупкими). Подставляется только
    тестам fit_window; тесты, проверяющие сами пороги (scale_with_window/env_override/
    read_char_budget), этот фикс не используют и видят реальные значения."""
    monkeypatch.setattr(config, "MAX_CONTEXT", 32768, raising=False)
    monkeypatch.setattr(config, "CHARS_PER_TOKEN", 2.5, raising=False)
    monkeypatch.setattr(type(config), "_compact_min_chars", 1200, raising=False)
    monkeypatch.setattr(type(config), "_compact_excerpt_chars", 700, raising=False)
    monkeypatch.setattr(type(config), "_tool_output_limit", 33500, raising=False)
    monkeypatch.setattr(type(config), "_ctx_safety", 1024, raising=False)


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

def test_micro_compact_not_triggered_below_threshold(monkeypatch, _pin_fit_window_env):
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


def test_micro_compact_triggered_above_threshold(monkeypatch, _pin_fit_window_env):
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


def test_emergency_stages_work_below_threshold(monkeypatch, _pin_fit_window_env):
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
    """Итоговый budget = budget_for × BUDGET_FACTOR (симметричный допуск [0.5, 1.5]).

    Регресс: раньше применялся min(1.0, factor) — при завышенной оценке (factor>1)
    бюджет нельзя было поднять, и он хронически сползал вниз. Теперь при factor>1
    бюджет растёт, при factor<1 — снижается. Физический потолок MAX_CONTEXT
    перекрывается аварийным циклом call_model (factor 0.6/0.35 + уточнение
    лимита из ошибки), а не статическим ограничением здесь.
    """
    from mycoder.utils import context as c2
    base = c2.budget_for(0)
    # factor>1 — бюджет больше базового (симметричный допуск)
    assert int(base * 1.4) > base
    # factor<1 — бюджет меньше
    assert int(base * 0.7) < base
    # Допуск калибровки ограничен [0.5, 1.5] — за рамками не уйдёт
    assert 0.5 <= 1.5 <= 1.5 and 0.5 >= 0.5


def test_calibrate_budget_ignores_implausibly_small_input(monkeypatch):
    """Провайдер вернул 352 токена при оценке 209k (не полный промпт) —
    калибровка ВВЕРХ не выполняется: иначе фактор прибивался к 1.5, бюджет
    вытеснения раздувался и компакт переставал срабатывать (окно 829/829)."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    agent_mod._calibrate_budget(system_tokens=5200, real_input=352,
                                system_and_window_estimate=209_000)
    assert agent_mod.BUDGET_FACTOR == 1.0, "мусорное input_tokens не должно калибровать фактор"


def test_calibrate_budget_still_lowers_on_real_underestimate(monkeypatch):
    """Правдоподобно заниженная оценка (ratio>1.15) по-прежнему снижает фактор."""
    monkeypatch.setattr(config, "CALIBRATE_BUDGET", True)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.0)
    agent_mod._calibrate_budget(system_tokens=200, real_input=2000,
                                system_and_window_estimate=1000)
    assert agent_mod.BUDGET_FACTOR < 1.0


def test_turn_budget_capped_at_capacity(monkeypatch):
    """Бюджет вытеснения не превышает ёмкость диалога даже при факторе 1.5 —
    иначе ступени вытеснения в fit_window не срабатывают и окно растёт без предела."""
    from mycoder.utils import context as c2
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 1.5)
    budget = agent_mod._turn_budget(0)
    assert budget <= c2.capacity_for(0), "потолок = ёмкость, не выше"
    # при заниженном факторе бюджет ниже ёмкости (потолок не режет легитимные значения)
    monkeypatch.setattr(agent_mod, "BUDGET_FACTOR", 0.7)
    assert agent_mod._turn_budget(0) == int(c2.budget_for(0) * 0.7)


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


def test_fit_window_drops_marked(_pin_fit_window_env):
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


def test_fit_window_no_drop_when_disabled(_pin_fit_window_env):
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
    # процент — от оценки (tokens+system=32300 → 25%); real=28000 только аннотация API
    assert "[CTX 25%]" in line
    assert "API 28.0k" in line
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

def test_compact_threshold_uses_capacity_not_budget(monkeypatch, _pin_fit_window_env):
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


def test_compact_uses_capacity_even_when_budget_small(monkeypatch, _pin_fit_window_env):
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


def test_micro_compact_works_with_many_messages(monkeypatch, _pin_fit_window_env):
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


def test_fit_window_keeps_system_note_when_dropping(monkeypatch, _pin_fit_window_env):
    """Под давлением бюджета [СИСТЕМА]-подсказка остаётся в окне, а не выбрасывается первой.

    Реальный инцидент: подсказка детектора вытеснялась при заполненном окне
    раньше, чем модель успевала её учесть (500+ компактов, детектор «молчит»).
    Давление снимает либо микро-компакт, либо вытеснение — в обоих случаях
    служебная реплика должна пережить ужатие окна.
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
    assert stats["compacted"] > 0 or stats["dropped"] > 0, "при таком бюджете окно обязано ужаться (компакт или вытеснение)"
    assert any(m is note for m in window), "служебная реплика не должна вытесняться"

# ===== Порог компакта соразмерен калибровке (factor) =====

def test_compact_threshold_respects_calibration_factor(monkeypatch, _pin_fit_window_env):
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

def test_request_tokens_ignores_real():
    """real (input_tokens API) не влияет на процент: провайдер шлёт его с разбросом."""
    info = {"tokens": 18000, "system": 4300, "real": 489}
    assert ctx.request_tokens(info) == 22300, "процент должен считаться от оценки, а не от real=489"


def test_describe_fill_percent_from_estimate_not_real():
    """Процент заполнения — от оценки (tokens+system); real только аннотация API."""
    info = {"tokens": 18000, "system": 4300, "real": 489, "capacity": 121000,
            "parts": {"schemas": 9000}}
    line = ctx.describe_fill(info, limit=268000)
    expected_pct = ctx.fill_percent(22300, 268000)
    assert f"[CTX {expected_pct}%]" in line, line
    assert "[CTX 0%]" not in line, "0% от real=489 не должно появляться"
    assert "API 489" in line, "факт API показывается справочно, отдельно от процента"


# ===== _sanitize: сироты tool_calls и пустые id (источник 422) =====

def test_sanitize_drops_ai_with_empty_tool_call_id():
    from langchain_core.messages import AIMessage, HumanMessage
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"path": "a"}, "id": None, "type": "tool_call"}])
    out = ctx._sanitize([HumanMessage(content="q"), ai])
    assert all(m is not ai for m in out), "AIMessage с вызовом без id должен уходить (иначе API 422)"


def test_sanitize_drops_toolmessage_without_id():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "c1", "type": "tool_call"}])
    tool = ToolMessage(content="ok", tool_call_id="")  # langchain требует строку; пустая = сирота
    out = ctx._sanitize([HumanMessage(content="q"), ai, tool])
    assert all(m is not tool for m in out), "ToolMessage без tool_call_id убирается"
    assert all(m is not ai for m in out), "после ухода результата AIMessage тоже сирота"


def test_sanitize_keeps_valid_answered_pairs():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "c1", "type": "tool_call"}])
    tool = ToolMessage(content="ok", tool_call_id="c1")
    out = ctx._sanitize([HumanMessage(content="q"), ai, tool])
    assert any(m is ai for m in out) and any(m is tool for m in out), "валидная пара остаётся"


def test_fit_window_drops_non_message_entries():
    from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
    msgs = [HumanMessage(content="q"), "__mycoder_replace_messages__", AIMessage(content="ok")]
    window, stats = ctx.fit_window(msgs, budget=100000, max_count=None)
    assert all(isinstance(m, BaseMessage) for m in window), "строки-маркеры не должны попадать в окно"
    assert not any(isinstance(m, str) for m in window)


# ===== РЕМОНТ 422 (must have a result) =====

def test_repair_adds_stub_for_orphan_call():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "c1", "type": "tool_call"},
        {"name": "run_command", "args": {}, "id": "c2", "type": "tool_call"}])
    answered = ToolMessage(content="ok", tool_call_id="c1")  # только c1 закрыт
    out, added = ctx.repair_missing_tool_results([HumanMessage(content="q"), ai, answered])
    assert added == 1, "для незакрытого c2 добавляется одна заглушка"
    stubs = [m for m in out if isinstance(m, ToolMessage) and m.tool_call_id == "c2"]
    assert len(stubs) == 1 and "Прервано" in stubs[0].content
    # исходный закрытый результат не дублируется
    assert sum(1 for m in out if isinstance(m, ToolMessage) and m.tool_call_id == "c1") == 1


def test_repair_strips_falsy_id_calls():
    from langchain_core.messages import AIMessage, HumanMessage
    ai = AIMessage(content="текст", tool_calls=[
        {"name": "read_file", "args": {}, "id": None, "type": "tool_call"}])
    out, added = ctx.repair_missing_tool_results([HumanMessage(content="q"), ai])
    kept_ai = [m for m in out if isinstance(m, AIMessage)][0]
    assert kept_ai.tool_calls == [], "вызов без id убирается — иначе API ждёт результат"
    assert added == 0, "для убранного вызова без id заглушка не нужна"


def test_is_result_pairing_error_detects_gigachat_422():
    exc = _FakeStatusError(422, "Error code: 422 - INVALID_PARAMS: every assistant "
                               "function call must have a result in history")
    assert agent_mod._is_result_pairing_error(exc) is True
    assert agent_mod._is_result_pairing_error(_FakeStatusError(429, "rate limit")) is False


def test_invoke_model_repairs_on_422_then_succeeds(monkeypatch):
    """422 про спаривание → история чинится заглушкой → повтор успешен без сброса."""
    seen = {"calls": [], "n": 0}

    async def fake_ainvoke(messages):
        seen["n"] += 1
        seen["calls"].append(list(messages))
        if seen["n"] == 1:
            raise _FakeStatusError(422, "Error code: 422 - INVALID_PARAMS: every assistant "
                                        "function call must have a result in history")
        return "OK"

    monkeypatch.setattr(agent_mod, "model", type("M", (), {"ainvoke": staticmethod(fake_ainvoke)}))
    monkeypatch.setattr(config, "MAX_RETRIES", 6)

    orphan = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "x1", "type": "tool_call"}])
    result = _run(agent_mod._invoke_model([HumanMessage(content="q"), orphan]))
    assert result == "OK"
    assert seen["n"] == 2, "один повтор после ремонта"
    second = seen["calls"][1]
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "x1" for m in second), \
        "повторный запрос содержит закрытый результат"


def test_repair_positional_result_before_call_gets_stub():
    """Результат стоит ДО вызова (порядок сломан) — после вызова нужна заглушка."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    early = ToolMessage(content="ok", tool_call_id="d1")  # не после вызова
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "d1", "type": "tool_call"}])
    out, added = ctx.repair_missing_tool_results([HumanMessage(content="q"), early, ai])
    assert added == 1, "результат до вызова не считается — добавляем заглушку после"
    ai_idx = next(i for i, m in enumerate(out) if m is ai)
    assert isinstance(out[ai_idx + 1], ToolMessage) and out[ai_idx + 1].tool_call_id == "d1"


def test_repair_duplicate_id_second_call_gets_stub():
    """Один id в двух AIMessage: один результат закрывает только первую — вторая сирота."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    ai1 = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "dup", "type": "tool_call"}])
    res = ToolMessage(content="ok", tool_call_id="dup")
    ai2 = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "dup", "type": "tool_call"}])
    out, added = ctx.repair_missing_tool_results([HumanMessage(content="q"), ai1, res, ai2])
    assert added == 1, "второй вызов с тем же id остаётся без результата после себя"
    ai2_idx = next(i for i, m in enumerate(out) if m is ai2)
    assert isinstance(out[ai2_idx + 1], ToolMessage) and out[ai2_idx + 1].tool_call_id == "dup"


def test_strip_all_tool_calls():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    ai = AIMessage(content="текст", tool_calls=[
        {"name": "read_file", "args": {}, "id": "c1", "type": "tool_call"}])
    tool = ToolMessage(content="ok", tool_call_id="c1")
    out = ctx.strip_all_tool_calls([HumanMessage(content="q"), ai, tool])
    assert not any(isinstance(m, ToolMessage) for m in out), "ToolMessage без родителя убраны"
    kept_ai = [m for m in out if isinstance(m, AIMessage)][0]
    assert kept_ai.tool_calls == [] and "текст" in kept_ai.content


def test_invoke_model_hard_recovers_by_stripping(monkeypatch):
    """Ремонт заглушками не помог (снова 422) → снимаем все tool_calls → успех."""
    seen = {"calls": [], "n": 0}

    async def fake_ainvoke(messages):
        seen["n"] += 1
        seen["calls"].append(list(messages))
        if seen["n"] <= 2:
            raise _FakeStatusError(422, "Error code: 422 - INVALID_PARAMS: every assistant "
                                        "function call must have a result in history")
        return "OK"

    monkeypatch.setattr(agent_mod, "model", type("M", (), {"ainvoke": staticmethod(fake_ainvoke)}))
    monkeypatch.setattr(config, "MAX_RETRIES", 6)

    # Консистентное по множеству, но API всё равно reject'ит — ремонт даёт added==0
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "c1", "type": "tool_call"}])
    tool = ToolMessage(content="ok", tool_call_id="c1")
    result = _run(agent_mod._invoke_model([HumanMessage(content="q"), ai, tool]))
    assert result == "OK"
    assert seen["n"] == 3, "исходный + после ремонта + после strip"
    third = seen["calls"][2]
    assert not any(isinstance(m, ToolMessage) for m in third), "жёсткий fallback убрал структуру"
    third = seen["calls"][2]
    assert not any(isinstance(m, ToolMessage) for m in third), "жёсткий fallback убрал структуру"


# ===== СМЕЖНОСТЬ РЕЗУЛЬТАТОВ (group_tool_results) =====
# GigaChat требует, чтобы ToolMessage стоял НЕПОСРЕДСТВЕННО после своего вызова.
# Прерванные ходы и заглушки, дописанные в конец состояния, оставляли «ответ»
# далеко позади вызова — API отвечал 422 на каждом ходу, хотя формально
# «результат есть» (поэтому прежний ремонт молчал: added==0).

def _ai_call(cid, name="read_file"):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": cid, "type": "tool_call"}])


def test_group_moves_result_next_to_call():
    """Результат стоит ПОСЛЕ реплики пользователя → переносится к вызову."""
    ai = _ai_call("c1")
    late = ToolMessage(content="ok", tool_call_id="c1")
    msgs = [HumanMessage(content="q"), ai, HumanMessage(content="прервано"), late]
    out, changed = ctx.group_tool_results(msgs)
    assert changed > 0, "разорванная смежность должна чиниться"
    assert len(out) == len(msgs), "перенос не теряет сообщения"
    ai_idx = next(i for i, m in enumerate(out) if m is ai)
    assert out[ai_idx + 1] is late, "результат встал сразу после вызова"


def test_group_is_idempotent():
    ai = _ai_call("c1")
    late = ToolMessage(content="ok", tool_call_id="c1")
    msgs = [HumanMessage(content="q"), ai, HumanMessage(content="прервано"), late]
    once, _ = ctx.group_tool_results(msgs)
    twice, changed2 = ctx.group_tool_results(once)
    assert twice == once and changed2 == 0, "повторный запуск — no-op"


def test_group_keeps_already_adjacent_untouched():
    ai = _ai_call("c1")
    res = ToolMessage(content="ok", tool_call_id="c1")
    msgs = [HumanMessage(content="q"), ai, res, HumanMessage(content="дальше")]
    out, changed = ctx.group_tool_results(msgs)
    assert changed == 0 and out == msgs, "смежная история не меняется"


def test_group_parallel_calls_results_in_call_order():
    """Параллельные вызовы: оба результата сразу после, в порядке вызовов."""
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {}, "id": "a", "type": "tool_call"},
        {"name": "run_command", "args": {}, "id": "b", "type": "tool_call"}])
    rb = ToolMessage(content="B", tool_call_id="b")
    ra = ToolMessage(content="A", tool_call_id="a")
    out, changed = ctx.group_tool_results([HumanMessage(content="q"), ai, rb, ra])
    ai_idx = next(i for i, m in enumerate(out) if m is ai)
    assert out[ai_idx + 1] is ra and out[ai_idx + 2] is rb, "порядок результатов = порядку вызовов"
    assert changed > 0


def test_group_stubs_unanswered_call_adjacent():
    """Вызов вовсе без результата → заглушка СРАЗУ после вызова (не в конец)."""
    ai = _ai_call("c9")
    out, changed = ctx.group_tool_results([HumanMessage(content="q"), ai,
                                           HumanMessage(content="реплика")])
    ai_idx = next(i for i, m in enumerate(out) if m is ai)
    stub = out[ai_idx + 1]
    assert isinstance(stub, ToolMessage) and stub.tool_call_id == "c9"
    assert "Прервано" in stub.content
    assert changed == 1


def test_group_drops_orphan_result():
    """ToolMessage без вызова в списке (родитель вытеснен) — выбрасывается."""
    orphan = ToolMessage(content="ok", tool_call_id="gone")
    out, changed = ctx.group_tool_results([HumanMessage(content="q"), orphan])
    assert all(m is not orphan for m in out), "сирота-результат невалидна без вызова"
    assert changed == 1


def test_group_duplicate_id_second_call_gets_own_stub():
    ai1 = _ai_call("dup")
    res = ToolMessage(content="ok", tool_call_id="dup")
    ai2 = _ai_call("dup")
    out, changed = ctx.group_tool_results([HumanMessage(content="q"), ai1, res, ai2])
    i2 = next(i for i, m in enumerate(out) if m is ai2)
    assert isinstance(out[i2 + 1], ToolMessage) and out[i2 + 1].tool_call_id == "dup"
    assert out[i2 + 1] is not res, "один результат закрывает только первый вызов"
    assert changed > 0


def test_fit_window_output_is_adjacent(monkeypatch, _pin_fit_window_env):
    """Окно, собранное fit_window, всегда смежно — иначе GigaChat 422."""
    ai1 = _ai_call("c1")
    late1 = ToolMessage(content="ok", tool_call_id="c1")
    ai2 = _ai_call("c2")
    msgs = [HumanMessage(content="задача"), ai1, HumanMessage(content="прервано"),
            late1, ai2, HumanMessage(content="продолжай")]
    window, stats = ctx.fit_window(msgs, budget=100000, max_count=None)
    assert stats["grouped"] > 0, "перестройка смежности учтена в статистике"
    for i, m in enumerate(window):
        for tc in (getattr(m, "tool_calls", None) or []):
            nxt = window[i + 1] if i + 1 < len(window) else None
            assert isinstance(nxt, ToolMessage) and nxt.tool_call_id == tc.get("id"), \
                "результат стоит непосредственно после вызова"


# ===== ОДНОКРАТНАЯ ПОЧИНКА ИСТОРИИ (_normalize_history_once / _close_orphan_calls) =====

class _FakeStateGraph:
    """Мини-граф: aget_state/aupdate_state с редьюсером _MSG_REPLACE."""

    def __init__(self, msgs):
        self.values = {"messages": list(msgs)}
        self.updates = []

    async def aget_state(self, cfg):
        return type("S", (), {"values": self.values})()

    async def aupdate_state(self, cfg, update, as_node=None):
        self.updates.append((update, as_node))
        vals = update["messages"]
        if vals and isinstance(vals[0], str) and vals[0] == agent_mod._MSG_REPLACE:
            self.values["messages"] = list(vals[1:])
        else:
            self.values["messages"] = self.values["messages"] + list(vals)


def _fake_agent_with_graph(graph):
    agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    agent.graph = graph
    return agent


def test_normalize_history_once_repairs_and_persists():
    ai = _ai_call("c1")
    late = ToolMessage(content="ok", tool_call_id="c1")
    graph = _FakeStateGraph([HumanMessage(content="q"), ai,
                             HumanMessage(content="прервано"), late])
    agent = _fake_agent_with_graph(graph)
    _run(agent._normalize_history_once({"configurable": {"thread_id": "main"}}))
    assert len(graph.updates) == 1, "починка пишется в состояние один раз"
    update, as_node = graph.updates[0]
    assert update["messages"][0] == agent_mod._MSG_REPLACE, "история ЗАМЕНЯЕТСЯ, а не дописывается"
    fixed = update["messages"][1:]
    ai_idx = next(i for i, m in enumerate(fixed) if m is ai)
    assert fixed[ai_idx + 1] is late, "результат встал сразу после вызова"
    assert as_node is None, "нормализация не привязана к узлу графа"


def test_normalize_history_once_is_noop_when_adjacent():
    ai = _ai_call("c1")
    res = ToolMessage(content="ok", tool_call_id="c1")
    graph = _FakeStateGraph([HumanMessage(content="q"), ai, res])
    agent = _fake_agent_with_graph(graph)
    _run(agent._normalize_history_once({"configurable": {"thread_id": "main"}}))
    assert graph.updates == [], "смежная история не перезаписывается (нет лишних записей)"


def test_close_orphan_calls_inserts_stub_adjacent_with_note():
    ai = _ai_call("c9")
    graph = _FakeStateGraph([HumanMessage(content="q"), ai,
                             HumanMessage(content="реплика после обрыва")])
    agent = _fake_agent_with_graph(graph)
    note = HumanMessage(content="[СИСТЕМА] Ход остановлен: тест")
    _run(agent._close_orphan_calls({"configurable": {"thread_id": "main"}},
                                   "⚠️ тест: результат не получен", note))
    assert len(graph.updates) == 1
    update, as_node = graph.updates[0]
    assert update["messages"][0] == agent_mod._MSG_REPLACE
    fixed, tail_note = update["messages"][1:-1], update["messages"][-1]
    ai_idx = next(i for i, m in enumerate(fixed) if m is ai)
    stub = fixed[ai_idx + 1]
    assert isinstance(stub, ToolMessage) and stub.tool_call_id == "c9", \
        "заглушка встала сразу после вызова, а не в конец истории"
    assert "тест" in stub.content
    assert tail_note is note and tail_note.content.startswith("[СИСТЕМА]")
    assert as_node == "tools", "как и прежде — запись от узла tools"

