"""
Тесты MCP-интеграции: парсинг config.MCP_SERVERS, обёртка инструментов, ошибки.

Сетевые вызовы не делаются: сессии мокаются. Проверяется логика парсинга,
имена инструментов, извлечение текста, обработка ошибок подключения.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mycoder import config as config_mod
from mycoder.config import config, McpServerConfig, _parse_mcp_headers, _parse_mcp_servers
from mycoder.tools import mcp_tools


# ===== Парсинг заголовков =====

def test_parse_mcp_headers_basic():
    assert _parse_mcp_headers("Authorization=Bearer TOKEN") == {"Authorization": "Bearer TOKEN"}


def test_parse_mcp_headers_multiple():
    assert _parse_mcp_headers("A=1;B=2") == {"A": "1", "B": "2"}


def test_parse_mcp_headers_empty():
    assert _parse_mcp_headers("") == {}
    assert _parse_mcp_headers(None) == {}


def test_parse_mcp_headers_invalid_parts_skipped():
    assert _parse_mcp_headers("A=1;garbage;B=2") == {"A": "1", "B": "2"}


def test_parse_mcp_headers_value_with_equals():
    assert _parse_mcp_headers("Token=a=b") == {"Token": "a=b"}


# ===== Парсинг серверов =====

def test_parse_mcp_servers_empty(monkeypatch):
    for i in range(1, 5):
        monkeypatch.delenv(f"MCP_{i}_NAME", raising=False)
        monkeypatch.delenv(f"MCP_{i}_URL", raising=False)
    assert _parse_mcp_servers() == []


def test_parse_mcp_servers_single(monkeypatch):
    monkeypatch.setenv("MCP_1_NAME", "jira")
    monkeypatch.setenv("MCP_1_URL", "https://jira.example.com/mcp")
    monkeypatch.setenv("MCP_1_HEADERS", "Authorization=Bearer T1")
    # Изоляция от реального .env: там MCP_1_TIMEOUT задан, иначе тест недетерминирован.
    monkeypatch.delenv("MCP_1_TIMEOUT", raising=False)
    monkeypatch.delenv("MCP_2_NAME", raising=False)
    servers = _parse_mcp_servers()
    assert len(servers) == 1
    assert servers[0].name == "jira"
    assert servers[0].url == "https://jira.example.com/mcp"
    assert servers[0].headers == {"Authorization": "Bearer T1"}
    assert servers[0].timeout is None


def test_parse_mcp_servers_multiple(monkeypatch):
    monkeypatch.setenv("MCP_1_NAME", "jira")
    monkeypatch.setenv("MCP_1_URL", "https://jira.example.com/mcp")
    monkeypatch.setenv("MCP_2_NAME", "gitlab")
    monkeypatch.setenv("MCP_2_URL", "https://gitlab.example.com/mcp")
    monkeypatch.setenv("MCP_2_TIMEOUT", "90")
    monkeypatch.delenv("MCP_3_NAME", raising=False)
    servers = _parse_mcp_servers()
    assert [s.name for s in servers] == ["jira", "gitlab"]
    assert servers[1].timeout == 90


def test_parse_mcp_servers_skip_no_url(monkeypatch):
    monkeypatch.setenv("MCP_1_NAME", "no_url")
    monkeypatch.delenv("MCP_1_URL", raising=False)
    monkeypatch.setenv("MCP_2_NAME", "ok")
    monkeypatch.setenv("MCP_2_URL", "https://ok.example.com/mcp")
    monkeypatch.delenv("MCP_3_NAME", raising=False)
    servers = _parse_mcp_servers()
    assert [s.name for s in servers] == ["ok"]


def test_parse_mcp_servers_bad_timeout(monkeypatch):
    monkeypatch.setenv("MCP_1_NAME", "jira")
    monkeypatch.setenv("MCP_1_URL", "https://jira.example.com/mcp")
    monkeypatch.setenv("MCP_1_TIMEOUT", "not_a_number")
    monkeypatch.delenv("MCP_2_NAME", raising=False)
    servers = _parse_mcp_servers()
    assert servers[0].timeout is None


# ===== McpServerConfig =====

def test_mcp_server_config_defaults():
    s = McpServerConfig(name="x", url="https://x", headers={})
    assert s.timeout is None


# ===== load_mcp_tools: выключено / нет серверов =====

def test_load_mcp_tools_disabled(monkeypatch):
    monkeypatch.setattr(config, "MCP_ENABLED", False)
    monkeypatch.setattr(config, "MCP_SERVERS", [McpServerConfig("jira", "https://j", {})])
    assert mcp_tools.load_mcp_tools() == []


def test_load_mcp_tools_no_servers(monkeypatch):
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [])
    assert mcp_tools.load_mcp_tools() == []


# ===== load_mcp_tools: с мок-сервером =====

def _fake_mcp_tool(name, description="desc", schema=None):
    return SimpleNamespace(
        name=name,
        description=description,
        inputSchema=schema or {"type": "object", "properties": {}},
    )


def test_load_mcp_tools_with_mock(monkeypatch):
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [McpServerConfig("jira", "https://j", {})])

    # Мокаем asyncio.run: load_mcp_tools вызывает asyncio.run(_fetch()), где _fetch —
    # async-функция. Мок игнорирует корутину и возвращает список инструментов напрямую.
    def _fake_run(coro):
        # Корутину закрываем, чтобы не было предупреждения о неиспользованной.
        coro.close()
        return [_fake_mcp_tool("search_issues"), _fake_mcp_tool("create_issue")]
    monkeypatch.setattr(mcp_tools.asyncio, "run", _fake_run)

    tools = mcp_tools.load_mcp_tools()
    assert len(tools) == 2
    assert tools[0].name == "mcp_jira_search_issues"
    assert tools[1].name == "mcp_jira_create_issue"


def test_load_mcp_tools_connect_error_skipped(monkeypatch):
    # Ошибка подключения к одному серверу не роняет остальные
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [
        McpServerConfig("bad", "https://bad", {}),
        McpServerConfig("good", "https://good", {}),
    ])

    calls = {"n": 0}
    def _fake_run(coro):
        coro.close()
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("refused")
        return [_fake_mcp_tool("t1")]
    monkeypatch.setattr(mcp_tools.asyncio, "run", _fake_run)

    tools = mcp_tools.load_mcp_tools()
    assert len(tools) == 1
    assert tools[0].name == "mcp_good_t1"


# ===== _tool_name =====

def test_tool_name_prefix():
    assert mcp_tools._tool_name("jira", "search_issues") == "mcp_jira_search_issues"


def test_tool_name_sanitized():
    assert mcp_tools._tool_name("my-server", "get issue") == "mcp_my_server_get_issue"


# ===== _extract_text =====

def test_extract_text_content():
    result = SimpleNamespace(
        content=[SimpleNamespace(text="hello"), SimpleNamespace(text="world")],
        structured_content=None,
        is_error=False,
    )
    assert mcp_tools._extract_text(result) == "hello\nworld"


def test_extract_text_structured():
    result = SimpleNamespace(
        content=[],
        structured_content={"key": "value"},
        is_error=False,
    )
    text = mcp_tools._extract_text(result)
    assert "key" in text and "value" in text


def test_extract_text_empty():
    result = SimpleNamespace(content=[], structured_content=None, is_error=False)
    assert mcp_tools._extract_text(result) == "(пустой ответ)"


# ===== _make_tool: вызов с мок-сессией =====

def test_make_tool_call_success(monkeypatch):
    server = McpServerConfig("jira", "https://j", {})
    mcp_tool = _fake_mcp_tool("search_issues", schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    })
    tool = mcp_tools._make_tool(server, mcp_tool)
    assert tool.name == "mcp_jira_search_issues"

    fake_result = SimpleNamespace(
        content=[SimpleNamespace(text="found 3 issues")],
        structured_content=None,
        is_error=False,
    )
    class FakeSession:
        async def call_tool(self, name, args):
            return fake_result
    async def _fake_get_session(srv):
        return FakeSession()
    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    import asyncio
    out = asyncio.run(tool.coroutine(query="bug"))
    assert out.startswith("✅")
    assert "found 3 issues" in out


def test_make_tool_call_error(monkeypatch):
    server = McpServerConfig("jira", "https://j", {})
    mcp_tool = _fake_mcp_tool("search_issues")
    tool = mcp_tools._make_tool(server, mcp_tool)

    class FakeSession:
        async def call_tool(self, name, args):
            raise RuntimeError("boom")
    async def _fake_get_session(srv):
        return FakeSession()
    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    import asyncio
    out = asyncio.run(tool.coroutine())
    assert out.startswith("❌")
    assert "boom" in out


def test_make_tool_connect_error(monkeypatch):
    server = McpServerConfig("jira", "https://j", {})
    mcp_tool = _fake_mcp_tool("search_issues")
    tool = mcp_tools._make_tool(server, mcp_tool)

    async def _fake_get_session(srv):
        raise ConnectionError("refused")
    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    import asyncio
    out = asyncio.run(tool.coroutine())
    assert out.startswith("❌")
    assert "подключиться" in out


def test_make_tool_is_error_result(monkeypatch):
    server = McpServerConfig("jira", "https://j", {})
    mcp_tool = _fake_mcp_tool("search_issues")
    tool = mcp_tools._make_tool(server, mcp_tool)

    fake_result = SimpleNamespace(
        content=[SimpleNamespace(text="permission denied")],
        structured_content=None,
        is_error=True,
    )
    class FakeSession:
        async def call_tool(self, name, args):
            return fake_result
    async def _fake_get_session(srv):
        return FakeSession()
    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    import asyncio
    out = asyncio.run(tool.coroutine())
    assert out.startswith("❌")
    assert "permission denied" in out


# ===== Регрессии SDK 1.30 (camelCase) и жизненный цикл сессий =====

def test_extract_text_structured_camel_case():
    # SDK 1.30 отдаёт structuredContent (camelCase) — он не должен теряться.
    result = SimpleNamespace(
        content=[],
        structuredContent={"key": "value"},
        isError=False,
    )
    text = mcp_tools._extract_text(result)
    assert "key" in text and "value" in text


def test_make_tool_is_error_camel_case(monkeypatch):
    # isError=True в реальном SDK — ответ должен помечаться как ошибка, а не ✅.
    server = McpServerConfig("jira", "https://j", {})
    mcp_tool = _fake_mcp_tool("search_issues")
    tool = mcp_tools._make_tool(server, mcp_tool)

    fake_result = SimpleNamespace(
        content=[SimpleNamespace(text="permission denied")],
        structuredContent=None,
        isError=True,
    )
    class FakeSession:
        async def call_tool(self, name, args):
            return fake_result
    async def _fake_get_session(srv):
        return FakeSession()
    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    import asyncio
    out = asyncio.run(tool.coroutine())
    assert out.startswith("❌")
    assert "permission denied" in out


def test_make_tool_structured_content_in_success(monkeypatch):
    # Успешный ответ: structuredContent тоже должен попасть в текст.
    server = McpServerConfig("jira", "https://j", {})
    mcp_tool = _fake_mcp_tool("get_issue")
    tool = mcp_tools._make_tool(server, mcp_tool)

    fake_result = SimpleNamespace(
        content=[],
        structuredContent={"issue": "MTSGRD-1", "status": "Done"},
        isError=False,
    )
    class FakeSession:
        async def call_tool(self, name, args):
            return fake_result
    async def _fake_get_session(srv):
        return FakeSession()
    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    import asyncio
    out = asyncio.run(tool.coroutine())
    assert out.startswith("✅")
    assert "MTSGRD-1" in out and "Done" in out


class _FakeStack:
    """Заглушка AsyncExitStack: фиксирует факт закрытия."""
    def __init__(self):
        self.closed = False

    async def aclose(self):
        self.closed = True


def test_get_session_reuses_and_closes(monkeypatch):
    """_get_session открывает сессию один раз и переиспользует её; close_sessions закрывает."""
    server = McpServerConfig("jira", "https://j", {})
    state = {"opens": 0, "stack": None}

    async def _fake_open(srv):
        state["opens"] += 1
        stack = _FakeStack()
        state["stack"] = stack
        return object(), stack
    monkeypatch.setattr(mcp_tools, "_open_session", _fake_open)
    monkeypatch.setattr(mcp_tools, "_sessions", {})

    import asyncio

    async def scenario():
        s1 = await mcp_tools._get_session(server)
        s2 = await mcp_tools._get_session(server)
        assert s1 is s2
        assert state["opens"] == 1
        await mcp_tools.close_sessions()
        assert state["stack"].closed is True
        assert mcp_tools._sessions == {}

    asyncio.run(scenario())


def test_get_session_reconnects_on_config_change(monkeypatch):
    """Смена URL закрывает старую сессию и открывает новую."""
    old = McpServerConfig("jira", "https://old", {})
    new = McpServerConfig("jira", "https://new", {})
    stacks = []

    async def _fake_open(srv):
        stack = _FakeStack()
        stacks.append((srv.url, stack))
        return object(), stack
    monkeypatch.setattr(mcp_tools, "_open_session", _fake_open)
    monkeypatch.setattr(mcp_tools, "_sessions", {})

    import asyncio

    async def scenario():
        await mcp_tools._get_session(old)
        await mcp_tools._get_session(new)
        assert [u for u, _ in stacks] == ["https://old", "https://new"]
        assert stacks[0][1].closed is True
        assert stacks[1][1].closed is False

    asyncio.run(scenario())


def test_fetch_tools_closes_session(monkeypatch):
    """_fetch_tools обязан закрыть стек сессии после list_tools."""
    server = McpServerConfig("jira", "https://j", {})
    stack = _FakeStack()

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[_fake_mcp_tool("t1")])

    async def _fake_open(srv):
        return FakeSession(), stack
    monkeypatch.setattr(mcp_tools, "_open_session", _fake_open)

    import asyncio
    tools = asyncio.run(mcp_tools._fetch_tools(server))
    assert len(tools) == 1
    assert stack.closed is True


def test_drop_session_closes_stack(monkeypatch):
    """_drop_session убирает запись из кэша и закрывает её стек."""
    stack = _FakeStack()
    monkeypatch.setattr(mcp_tools, "_sessions", {"jira": (object(), stack, "u", {}, 60)})

    import asyncio
    asyncio.run(mcp_tools._drop_session("jira"))
    assert stack.closed is True
    assert "jira" not in mcp_tools._sessions


# ===== Повтор вызова после транспортной ошибки =====

def _call_tool_once(server, mcp_tool, kwargs=None):
    tool = mcp_tools._make_tool(server, mcp_tool)
    import asyncio
    return asyncio.run(tool.coroutine(**(kwargs or {})))


def test_make_tool_retries_once_on_transport_error(monkeypatch):
    """Транспортный сбой (мёртвая сессия) — один повтор на новой сессии, ответ ✅."""
    monkeypatch.setattr(config, "MCP_RETRY_DELAY", 0)
    server = McpServerConfig("jira", "https://j", {})
    state = {"calls": 0}

    ok_result = SimpleNamespace(
        content=[SimpleNamespace(text="issue MTSGRD-1")],
        structuredContent=None,
        isError=False,
    )

    class FakeSession:
        async def call_tool(self, name, args):
            state["calls"] += 1
            if state["calls"] == 1:
                raise ConnectionError("session terminated")
            return ok_result

    async def _fake_get_session(srv):
        return FakeSession()

    dropped = {"n": 0}

    async def _fake_drop(name):
        dropped["n"] += 1

    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)
    monkeypatch.setattr(mcp_tools, "_drop_session", _fake_drop)

    out = _call_tool_once(server, _fake_mcp_tool("get_issue"))
    assert out.startswith("✅")
    assert "MTSGRD-1" in out
    assert dropped["n"] == 1          # умершая сессия сброшена
    assert state["calls"] == 2        # ровно одна повторная попытка


def test_make_tool_retry_fails_returns_error(monkeypatch):
    """Если падают обе попытки — ❌ с пометкой «повтор не удался», попыток ровно две."""
    monkeypatch.setattr(config, "MCP_RETRY_DELAY", 0)
    server = McpServerConfig("jira", "https://j", {})
    state = {"calls": 0}

    class FakeSession:
        async def call_tool(self, name, args):
            state["calls"] += 1
            raise ConnectionError("refused")

    async def _fake_get_session(srv):
        return FakeSession()

    async def _fake_drop(name):
        pass

    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)
    monkeypatch.setattr(mcp_tools, "_drop_session", _fake_drop)

    out = _call_tool_once(server, _fake_mcp_tool("get_issue"))
    assert out.startswith("❌")
    assert "повтор не удался" in out and "refused" in out
    assert state["calls"] == 2


def test_make_tool_no_retry_on_connect_fail_reported_after_retry(monkeypatch):
    """Недоступный сервер: подключение повторяется, но ошибка остаётся внятной."""
    monkeypatch.setattr(config, "MCP_RETRY_DELAY", 0)
    server = McpServerConfig("jira", "https://j", {})
    state = {"opens": 0}

    async def _fake_get_session(srv):
        state["opens"] += 1
        raise ConnectionError("connect refused")

    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    out = _call_tool_once(server, _fake_mcp_tool("get_issue"))
    assert out.startswith("❌")
    assert "повтор не удался" in out
    assert state["opens"] == 2


def test_make_tool_no_retry_on_iserror(monkeypatch):
    """Логическая ошибка сервера (isError) не повторяется: одна попытка."""
    monkeypatch.setattr(config, "MCP_RETRY_DELAY", 0)
    server = McpServerConfig("jira", "https://j", {})
    state = {"calls": 0}

    class FakeSession:
        async def call_tool(self, name, args):
            state["calls"] += 1
            return SimpleNamespace(
                content=[SimpleNamespace(text="issue not found")],
                structuredContent=None,
                isError=True,
            )

    async def _fake_get_session(srv):
        return FakeSession()

    monkeypatch.setattr(mcp_tools, "_get_session", _fake_get_session)

    out = _call_tool_once(server, _fake_mcp_tool("get_issue"))
    assert out.startswith("❌")
    assert "issue not found" in out
    assert state["calls"] == 1


# ===== Загрузка инструментов внутри живого event loop =====

def test_run_sync_works_inside_running_loop(monkeypatch):
    """_run_sync не падает с RuntimeError, если цикл уже запущен (регрессия импорта)."""
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [McpServerConfig("jira", "https://j", {})])

    async def _fake_fetch(server):
        return [_fake_mcp_tool("search_issues")]

    monkeypatch.setattr(mcp_tools, "_fetch_tools", _fake_fetch)

    import asyncio

    async def scenario():
        return mcp_tools.load_mcp_tools()

    tools = asyncio.run(scenario())
    assert [t.name for t in tools] == ["mcp_jira_search_issues"]


def test_is_cancellation_distinguishes_real_cancel(monkeypatch):
    """
    Настоящая отмена определяется ТОЛЬКО флагами агента (probe).

    Флаг задачи (cancelling()) признаком не является: anyio доставляет отмену
    реальным task.cancel(), поэтому при обрыве соединения он тоже выставлен.
    """
    import asyncio

    monkeypatch.setattr(mcp_tools, "_cancel_probe", None)
    # Без probe любая отмена = транспортный сбой (MCP не должен ронять агент)
    assert mcp_tools._is_cancellation(asyncio.CancelledError()) is False

    # Probe не сработал — это шум anyio, его ретраим
    mcp_tools.set_cancel_probe(lambda: False)
    assert mcp_tools._is_cancellation(asyncio.CancelledError()) is False
    assert mcp_tools._is_cancellation(ConnectionError("x")) is False

    # Пользователь прервал ход — пробрасываем
    mcp_tools.set_cancel_probe(lambda: True)
    assert mcp_tools._is_cancellation(asyncio.CancelledError()) is True
    assert mcp_tools._is_cancellation(ConnectionError("x")) is False

    mcp_tools.set_cancel_probe(None)
    assert mcp_tools._is_cancellation(asyncio.CancelledError()) is False


# ===== Устойчивость загрузки: импорт агента не должен падать =====

def _two_servers(monkeypatch):
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [
        McpServerConfig("bad", "https://bad", {}),
        McpServerConfig("good", "https://good", {}),
    ])


def test_load_mcp_tools_survives_cancelled_error(monkeypatch):
    """
    Регрессия старта: SDK отдаёт CancelledError при недоступном сервере.

    Раньше он вылетал из load_mcp_tools (ловушка `except Exception`) и ронял
    импорт agent.py — агент не запускался вовсе.
    """
    import asyncio

    _two_servers(monkeypatch)
    mcp_tools.set_cancel_probe(None)

    calls = {"n": 0}

    def _fake_run(coro):
        coro.close()
        calls["n"] += 1
        if calls["n"] == 1:
            raise asyncio.CancelledError()
        return [_fake_mcp_tool("t1")]

    monkeypatch.setattr(mcp_tools.asyncio, "run", _fake_run)

    tools = mcp_tools.load_mcp_tools()  # не должно бросить
    assert [t.name for t in tools] == ["mcp_good_t1"]


def test_load_mcp_tools_survives_exception_group(monkeypatch):
    """Причина сбоя в ExceptionGroup тоже не должна ронять загрузку."""
    _two_servers(monkeypatch)
    mcp_tools.set_cancel_probe(None)

    calls = {"n": 0}

    def _fake_run(coro):
        coro.close()
        calls["n"] += 1
        if calls["n"] == 1:
            raise ExceptionGroup("boom", [ConnectionError("refused")])
        return [_fake_mcp_tool("t1")]

    monkeypatch.setattr(mcp_tools.asyncio, "run", _fake_run)

    tools = mcp_tools.load_mcp_tools()
    assert [t.name for t in tools] == ["mcp_good_t1"]


def test_load_mcp_tools_propagates_real_cancel(monkeypatch):
    """Пользовательская отмена (probe=True) по-прежнему пробрасывается."""
    import asyncio

    _two_servers(monkeypatch)
    mcp_tools.set_cancel_probe(lambda: True)

    def _fake_run(coro):
        coro.close()
        raise asyncio.CancelledError()

    monkeypatch.setattr(mcp_tools.asyncio, "run", _fake_run)

    with pytest.raises(asyncio.CancelledError):
        mcp_tools.load_mcp_tools()
    mcp_tools.set_cancel_probe(None)


def test_collect_errors_flattens_nested_groups():
    """Вложенные группы разворачиваются в плоский список причин."""
    inner = ExceptionGroup("inner", [ConnectionError("refused")])
    outer = BaseExceptionGroup("outer", [inner, TimeoutError("slow")])
    reasons = mcp_tools._collect_errors(outer)
    assert [type(r) for r in reasons] == [ConnectionError, TimeoutError]


def test_error_reason_prefers_real_error():
    """CancelledError без текста пропускается в пользу транспортной причины."""
    import asyncio

    group = BaseExceptionGroup("g", [asyncio.CancelledError(), ConnectionError("refused")])
    assert mcp_tools._error_reason(group) == "ConnectionError: refused"


def test_close_stack_returns_errors():
    """_close_stack не глотает причины: они нужны для отчёта о сбое."""
    import asyncio

    class _BadStack:
        async def aclose(self):
            raise ExceptionGroup("boom", [ConnectionError("refused")])

    reasons = asyncio.run(mcp_tools._close_stack(_BadStack()))
    assert len(reasons) == 1
    assert "refused" in mcp_tools._error_reason(reasons[0])



def test_system_prompt_mentions_transient_mcp_error():
    """Промпт объясняет, что транспортный ❌ — временный и требует одного повтора."""
    text = config.load_prompt("system.txt")
    assert "повтор не удался" in text
    assert "ВРЕМЕННЫЙ сбой транспорта" in text


def test_system_prompt_points_to_mcp_commands():
    """
    Промпт не даёт модели выдумывать конфигурацию: вместо рассуждений о .env —
    команды `mcp` / `mcp retry` и прямой запрет домыслов.
    """
    text = config.load_prompt("system.txt")
    assert "`mcp retry`" in text
    assert "содержимое `.mycoder/.env` тебе недоступно" in text


# ===== Статус и подсказки (команда CLI `mcp`) =====

def test_is_local_detects_loopback():
    """Локальные адреса распознаются, внешние — нет."""
    assert mcp_tools._is_local("http://127.0.0.1:8000/mcp") is True
    assert mcp_tools._is_local("http://localhost:8000/mcp") is True
    assert mcp_tools._is_local("https://mcp.example.com/mcp") is False
    assert mcp_tools._is_local("") is False


def test_hint_local_says_start_server():
    """Для локального адреса подсказка — «запустите сервер», а не «проверьте сеть»."""
    server = McpServerConfig("jira", "http://127.0.0.1:8000/mcp", {})
    hint = mcp_tools._hint(server, "ConnectError: refused")
    assert "Запустите" in hint
    assert "mcp retry" in hint
    assert "127.0.0.1:8000" in hint


def test_hint_remote_says_check_network():
    """Для внешнего адреса — сеть/прокси/токен."""
    server = McpServerConfig("jira", "https://jira.example.com/mcp", {})
    hint = mcp_tools._hint(server, "ConnectError: refused")
    assert "проверьте сеть" in hint
    assert "mcp retry" in hint


def test_get_status_disabled(monkeypatch):
    """При выключенном MCP серверов нет, enabled=False."""
    monkeypatch.setattr(config, "MCP_ENABLED", False)
    status = mcp_tools.get_status()
    assert status["enabled"] is False
    assert status["servers"] == []


def test_get_status_reports_last_attempt(monkeypatch):
    """
    Ошибка старта видна в статусе: пользователь спрашивает `mcp` и получает причину,
    а не «подключение не выполнялось».
    """
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [McpServerConfig("jira", "http://127.0.0.1:8000/mcp", {})])
    monkeypatch.setattr(mcp_tools, "_sessions", {})
    monkeypatch.setattr(mcp_tools, "_last_status", {"jira": "ошибка: ConnectError: refused"})

    status = mcp_tools.get_status()

    assert status["enabled"] is True
    assert len(status["servers"]) == 1
    srv = status["servers"][0]
    assert srv["name"] == "jira"
    assert "ConnectError: refused" in srv["status"]
    assert srv["session"] == "нет"


def test_get_status_unknown_server(monkeypatch):
    """Сервер, к которому ещё не подключались, помечается явно."""
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [McpServerConfig("new", "https://n/mcp", {})])
    monkeypatch.setattr(mcp_tools, "_sessions", {})
    monkeypatch.setattr(mcp_tools, "_last_status", {})
    assert "не выполнялось" in mcp_tools.get_status()["servers"][0]["status"]


def test_load_mcp_tools_records_status(monkeypatch):
    """Успешная и неудачная загрузки попадают в _last_status для команды `mcp`."""
    monkeypatch.setattr(config, "MCP_ENABLED", True)
    monkeypatch.setattr(config, "MCP_SERVERS", [
        McpServerConfig("bad", "https://bad", {}),
        McpServerConfig("good", "https://good", {}),
    ])
    monkeypatch.setattr(mcp_tools, "_last_status", {})
    mcp_tools.set_cancel_probe(None)

    calls = {"n": 0}

    def _fake_run(coro):
        coro.close()
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("refused")
        return [_fake_mcp_tool("t1")]

    monkeypatch.setattr(mcp_tools.asyncio, "run", _fake_run)

    mcp_tools.load_mcp_tools()

    assert "refused" in mcp_tools._last_status["bad"]
    assert "подключено" in mcp_tools._last_status["good"]

