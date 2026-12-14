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