"""
Подключение внешних MCP-серверов (Jira, Confluence, GitLab и т.п.).

Агент — только КЛИЕНТ: он подключается к внешним MCP-серверам по streamable HTTP
(config.MCP_SERVERS) и получает их инструменты. Своих серверов агент не запускает.

Каждый инструмент сервера оборачивается в langchain StructuredTool с async-корутиной
(ToolNode исполняет их через ainvoke, граф запускается через astream). Имена
префиксируются mcp_<server>_<tool>, чтобы не коллизировать с локальными инструментами
и чтобы детектор зацикливания (utils/loops.py) корректно их различал.

Сессия на сервер открывается лениво при первом вызове его инструментов и переиспользуется;
при ошибке — кэш сбрасывается, следующий вызов переподключается.
"""
import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.tools import StructuredTool

from ..config import config
from ..utils.streams import say

logger = logging.getLogger(__name__)

# Кэш сессий: name -> (session, url, headers, timeout). Ленивое открытие, переиспользование.
_sessions: Dict[str, tuple] = {}
# Замок на открытие, чтобы параллельные вызовы не создали две сессии на один сервер.
_lock = asyncio.Lock()


def _safe_name(value: str) -> str:
    """Имя сервера/инструмента в допустимом для tool-имени виде (без спецсимволов)."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", str(value or "")).strip("_") or "x"


def _tool_name(server: str, tool: str) -> str:
    """mcp_<server>_<tool> — анти-коллизия с локальными инструментами."""
    return f"mcp_{_safe_name(server)}_{_safe_name(tool)}"


async def _open_session(server):
    """Открывает MCP-сессию на сервер (streamable HTTP) и делает initialize."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client, create_mcp_http_client

    timeout = server.timeout or config.MCP_TIMEOUT
    http_client = create_mcp_http_client(headers=server.headers or None, timeout=timeout)
    async with streamable_http_client(server.url, http_client=http_client) as streams:
        session = ClientSession(streams[0], streams[1])
        await session.initialize()
        return session


async def _get_session(server):
    """Возвращает живую сессию на сервер; при несовпадении конфига — переподключается."""
    async with _lock:
        cached = _sessions.get(server.name)
        if cached is not None:
            session, url, headers, timeout = cached
            if (url == server.url
                    and headers == (server.headers or {})
                    and timeout == (server.timeout or config.MCP_TIMEOUT)):
                return session
            # Конфигурация сервера изменилась — сбрасываем старую сессию.
            _sessions.pop(server.name, None)
        session = await _open_session(server)
        _sessions[server.name] = (
            session, server.url, server.headers or {},
            server.timeout or config.MCP_TIMEOUT,
        )
        return session


def _extract_text(result) -> str:
    """Текст из CallToolResult: конкатенация TextContent + structured_content."""
    parts: List[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    structured = getattr(result, "structured_content", None)
    if structured:
        try:
            parts.append(json.dumps(structured, ensure_ascii=False))
        except (TypeError, ValueError):
            parts.append(str(structured))
    text = "\n".join(p for p in parts if p).strip()
    return text or "(пустой ответ)"


def _json_type_to_python(json_type):
    """JSON-схема type -> python-тип для pydantic (упрощённо)."""
    from typing import Any as _Any
    mapping = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    return mapping.get(json_type, _Any)


def _build_args_schema(name: str, schema: dict):
    """Pydantic-модель аргументов из JSON-схемы MCP-инструмента (create_model)."""
    from pydantic import create_model, Field
    from typing import Optional as _Opt

    props = (schema or {}).get("properties", {}) or {}
    required = set((schema or {}).get("required", []) or [])
    fields = {}
    for prop_name, prop in props.items():
        py_type = _json_type_to_python(prop.get("type"))
        desc = prop.get("description", "")
        if prop_name in required:
            fields[prop_name] = (py_type, Field(default=..., description=desc))
        else:
            fields[prop_name] = (_Opt[py_type], Field(default=None, description=desc))
    if not fields:
        # Нет описанных свойств — args_schema=None, модель передаёт {} или что угодно.
        return None
    return create_model(f"{name}_args", **fields)


def _make_tool(server, mcp_tool) -> StructuredTool:
    """Обёртка одного MCP-инструмента в langchain StructuredTool (async)."""
    name = _tool_name(server.name, mcp_tool.name)
    description = mcp_tool.description or f"MCP-инструмент {mcp_tool.name} сервера {server.name}."
    schema = mcp_tool.inputSchema or {"type": "object", "properties": {}}

    async def _call(**kwargs: Any) -> str:
        try:
            session = await _get_session(server)
        except Exception as e:
            return f"❌ MCP {server.name}: не удалось подключиться: {type(e).__name__}: {e}"
        timeout = server.timeout or config.MCP_TIMEOUT
        try:
            result = await asyncio.wait_for(
                session.call_tool(mcp_tool.name, kwargs or None),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return f"❌ MCP {server.name}: таймаут {timeout}s при вызове {mcp_tool.name}."
        except Exception as e:
            # Сессия, вероятно, умерла — сбрасываем кэш, следующий вызов переподключится.
            _sessions.pop(server.name, None)
            return f"❌ MCP {server.name}: ошибка вызова {mcp_tool.name}: {type(e).__name__}: {e}"
        text = _extract_text(result)
        if getattr(result, "is_error", False):
            return f"❌ MCP {server.name}: {mcp_tool.name} вернул ошибку: {text}"
        return f"✅ {text}"

    _call.__name__ = name
    _call.__doc__ = description
    return StructuredTool.from_function(
        coroutine=_call,
        name=name,
        description=description,
        args_schema=_build_args_schema(name, schema),
    )


def load_mcp_tools() -> List[StructuredTool]:
    """
    Подключается ко всем серверам из config.MCP_SERVERS и возвращает их инструменты.

    Вызывается один раз при сборке графа (в agent.py). Если MCP_ENABLED=false или
    серверов нет — возвращает []. Ошибка подключения к одному серверу не роняет
    остальные: печатает предупреждение и пропускает сервер.
    """
    if not config.MCP_ENABLED:
        return []
    servers = config.MCP_SERVERS
    if not servers:
        return []

    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client, create_mcp_http_client

    tools: List[StructuredTool] = []
    for server in servers:
        try:
            timeout = server.timeout or config.MCP_TIMEOUT
            http_client = create_mcp_http_client(headers=server.headers or None, timeout=timeout)

            async def _fetch(srv=server, hc=http_client):
                async with streamable_http_client(srv.url, http_client=hc) as streams:
                    session = ClientSession(streams[0], streams[1])
                    await session.initialize()
                    res = await session.list_tools()
                    return res.tools

            mcp_tools = asyncio.run(_fetch())
            for mt in mcp_tools:
                tools.append(_make_tool(server, mt))
            say(f"[MCP] {server.name}: подключено, инструментов: {len(mcp_tools)}")
            logger.info(f"MCP {server.name}: {len(mcp_tools)} инструментов")
        except Exception as e:
            say(f"[MCP] {server.name}: не удалось подключиться: {type(e).__name__}: {e}")
            logger.warning(f"MCP {server.name} connect failed: {type(e).__name__}: {e}")
    return tools