"""
Подключение внешних MCP-серверов (Jira, Confluence, GitLab и т.п.).

Агент — только КЛИЕНТ: он подключается к внешним MCP-серверам по streamable HTTP
(config.MCP_SERVERS) и получает их инструменты. Своих серверов агент не запускает.

Каждый инструмент сервера оборачивается в langchain StructuredTool с async-корутиной
(ToolNode исполняет их через ainvoke, граф запускается через astream). Имена
префиксируются mcp_<server>_<tool>, чтобы не коллизировать с локальными инструментами
и чтобы детектор зацикливания (utils/loops.py) корректно их различал.

Сессия на сервер открывается лениво при первом вызове его инструментов и переиспользуется;
при транспортной ошибке (обрыв, мёртвая сессия, таймаут) кэш сбрасывается и вызов
повторяется ОДИН раз на новой сессии — рестарт MCP-сервера проходит для модели незаметно.
Если и повтор не удался, инструмент возвращает ❌ с пометкой «повтор не удался».

Важно: ClientSession и транспорт streamable_http_client — async-контексты. Войти в них
обязательно (иначе receive_loop не запускается и initialize() висит вечно), а закрывать
их можно только из той же задачи/цикла, где вошли. Поэтому обе — во владении
AsyncExitStack, который живёт в кэше вместе с сессией.
"""
import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool

from ..config import config
from ..utils.streams import say

logger = logging.getLogger(__name__)

# Кэш сессий: name -> (session, stack, url, headers, timeout). Ленивое открытие, переиспользование.
_sessions: Dict[str, tuple] = {}
# Замок на открытие, чтобы параллельные вызовы не создали две сессии на один сервер.
# Создаётся лениво: on-loop Lock привязывается к конкретному циклу, а импорт модуля
# может произойти до его появления (тогда замок «примёрз» бы к чужому циклу).
_lock: Optional[asyncio.Lock] = None
_lock_loop: Optional[asyncio.AbstractEventLoop] = None

# Признак «пользователь прервал ход» — регистрирует агент (set_cancel_probe).
# Нужен, чтобы отличить настоящую отмену от шума anyio: у обоих одна и та же
# природа (task.cancel), и по флагу задачи их не разделить (проверено: anyio
# доставляет отмену реальным task.cancel, поэтому cancelling() == 1 в обоих случаях).
_cancel_probe: Optional[Callable[[], bool]] = None

# Итог последней попытки по серверу: name -> "96 инструментов" / "ошибка: ...".
# Нужен команде CLI `mcp`: без него пользователь видит только ошибку на старте,
# а спросить «что сейчас с MCP» из сессии нечем.
_last_status: Dict[str, str] = {}


class MCPConnectionError(Exception):
    """
    Сбой подключения к MCP-серверу (недоступен, отказ, ошибка протокола).

    Нарочно обычный Exception, а не CancelledError: сбой одного сервера не должен
    вырываться из импорта агента и ронять запуск — MCP просто остаётся выключенным.
    """


def set_cancel_probe(probe: Optional[Callable[[], bool]]) -> None:
    """
    Регистрирует признак пользовательской отмены (флаги Ctrl+Break / Ctrl+C).

    None — снять регистрацию (закрытие сессии). Без зарегистрированного признака
    любая отмена внутри MCP-операции считается транспортным сбоем: MCP не имеет
    права ронять агент, а «тихая» отмена без флага прерывания — это шум anyio.
    """
    global _cancel_probe
    _cancel_probe = probe


def _get_lock() -> asyncio.Lock:
    """Замок для текущего event loop (пересоздаётся при смене цикла, например между тестами)."""
    global _lock, _lock_loop
    loop = asyncio.get_running_loop()
    if _lock is None or _lock_loop is not loop:
        _lock = asyncio.Lock()
        _lock_loop = loop
    return _lock


def _is_cancellation(exc: BaseException) -> bool:
    """
    Настоящая ли это отмена (пользователь прервал ход), а не «шумовая» от anyio.

    AnyIO при ошибке в TaskGroup рвёт scope и доставляет отмену реальным task.cancel(),
    поэтому флаг задачи (cancelling()) выставлен в ОБОИХ случаях и признаком служить
    не может. Точный признак — флаги прерывания агента: единственный task.cancel()
    в проекте (_abort_turn) выполняется уже после их установки.
    """
    if isinstance(exc, asyncio.CancelledError):
        return bool(_cancel_probe and _cancel_probe())
    return False


def _is_local(url: str) -> bool:
    """Локальный ли адрес: для него подсказка — «запустите сервер», а не «проверьте сеть»."""
    try:
        from urllib.parse import urlparse
        host = (urlparse(str(url)).hostname or "").lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def _hint(server, reason: str) -> str:
    """
    Что делать при сбое подключения.

    Разные причины требуют разных действий, и модель/пользователь не должны
    догадываться: для локального адреса почти всегда «сервер не запущен», для
    внешнего — сеть, прокси или токен.
    """
    if _is_local(getattr(server, "url", "")):
        return (f"Сервер не отвечает на {server.url}. Запустите его и выполните "
                f"`mcp retry` (или перезапустите агент).")
    return (f"Сервер {server.url} недоступен: проверьте сеть, прокси, URL и токен, "
            f"затем выполните `mcp retry`.")


def get_status() -> dict:
    """
    Снимок состояния MCP для команды CLI `mcp`.

    servers — по одному на сервер: имя, URL, итог последней попытки и признак живой
    сессии. Ошибка старта видна здесь, даже если инструментов в наборе нет.
    """
    servers = []
    for server in (config.MCP_SERVERS if config.MCP_ENABLED else []):
        cached = _sessions.get(server.name)
        servers.append({
            "name": server.name,
            "url": server.url,
            "status": _last_status.get(server.name, "подключение не выполнялось"),
            "session": "открыта" if cached is not None else "нет",
        })
    return {
        "enabled": bool(config.MCP_ENABLED),
        "servers": servers,
        "sessions": list(_sessions.keys()),
    }


def _collect_errors(err: BaseException, out: Optional[List[BaseException]] = None) -> List[BaseException]:
    """
    Разворачивает BaseExceptionGroup в плоский список причин.

    anyio/mcp складывают настоящую ошибку (ConnectError, HTTPStatusError) в группу,
    а наружу отдают отмену — без разворачивания причина сбоя терялась бы, и в отчёте
    оставалось бы бесполезное «CancelledError».
    """
    if out is None:
        out = []
    if isinstance(err, BaseExceptionGroup):
        for sub in err.exceptions:
            _collect_errors(sub, out)
    else:
        out.append(err)
    return out


def _error_reason(err: BaseException) -> str:
    """
    Человекочитаемая причина сбоя: первая содержательная ошибка из группы.

    Отмены и пустые сообщения пропускаются — интересен именно транспортный сбой.
    """
    leaves = _collect_errors(err)
    useful = [e for e in leaves
              if not isinstance(e, asyncio.CancelledError) and str(e).strip()]
    chosen = useful[0] if useful else (leaves[0] if leaves else err)
    text = str(chosen).strip().splitlines()
    detail = text[0][:200] if text else ""
    return f"{type(chosen).__name__}: {detail}" if detail else type(chosen).__name__


def _run_sync(coro_factory):
    """
    Выполняет async-корутину из синхронного кода, даже если цикл уже запущен.

    Обычный импорт агента (CLI) цикла не имеет — работает asyncio.run как раньше.
    Если модуль импортируется внутри живого цикла (asyncio.run() там запрещён),
    корутина уходит в отдельный поток со своим циклом: без этого загрузка
    инструментов молча падала с RuntimeError и MCP оставался выключенным.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()



async def _close_stack(stack: AsyncExitStack) -> List[BaseException]:
    """
    Закрывает стек сессии и ВОЗВРАЩАЕТ ошибки, возникшие при закрытии.

    Ошибки не глотаются: транспорт MCP при обрыве рвёт TaskGroup, и настоящая причина
    (ConnectError и т.п.) приходит именно отсюда — без неё в отчёте остаётся пустая
    отмена вместо «сервер недоступен».
    """
    try:
        await stack.aclose()
        return []
    except BaseException as e:  # noqa: BLE001 - нужен и BaseExceptionGroup
        reasons = _collect_errors(e)
        logger.debug("MCP: ошибки при закрытии сессии: %s",
                     ", ".join(_error_reason(r) for r in reasons))
        return reasons


async def _drop_session(name: str) -> None:
    """Убирает сессию из кэша и закрывает её стек (следующий вызов переподключится)."""
    cached = _sessions.pop(name, None)
    if cached is not None:
        await _close_stack(cached[1])


def _safe_name(value: str) -> str:
    """Имя сервера/инструмента в допустимом для tool-имени виде (без спецсимволов)."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", str(value or "")).strip("_") or "x"


def _tool_name(server: str, tool: str) -> str:
    """mcp_<server>_<tool> — анти-коллизия с локальными инструментами."""
    return f"mcp_{_safe_name(server)}_{_safe_name(tool)}"


async def _open_session(server):
    """Открывает MCP-сессию: входит в контексты транспорта и ClientSession, делает initialize.

    Возвращает (session, stack). Стек владеет и транспортом, и сессией: пока он открыт,
    сессия жива; закрывать нужно именно стек (и только из той же задачи/цикла).

    Сбой подключения приводится к MCPConnectionError (обычному Exception): SDK на обрыве
    рвёт TaskGroup, и наружу иначе выходит CancelledError, который не ловится `except
    Exception` и роняет импорт агента.
    """
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client, create_mcp_http_client

    timeout = server.timeout or config.MCP_TIMEOUT
    stack = AsyncExitStack()
    await stack.__aenter__()
    try:
        http_client = create_mcp_http_client(headers=server.headers or None, timeout=timeout)
        streams = await stack.enter_async_context(
            streamable_http_client(server.url, http_client=http_client)
        )
        session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
        await session.initialize()
    except BaseException as e:
        close_reasons = await _close_stack(stack)
        if _is_cancellation(e):
            raise
        # Настоящая причина чаще приходит при закрытии стека, а e — «голая» отмена anyio.
        reason = _error_reason(e)
        if reason.startswith("CancelledError") and close_reasons:
            reason = _error_reason(close_reasons[0])
        raise MCPConnectionError(reason) from None
    return session, stack


async def _get_session(server):
    """Возвращает живую сессию на сервер; при несовпадении конфига — переподключается."""
    async with _get_lock():
        timeout = server.timeout or config.MCP_TIMEOUT
        cached = _sessions.get(server.name)
        if cached is not None:
            session, stack, url, headers, cached_timeout = cached
            if (url == server.url
                    and headers == (server.headers or {})
                    and cached_timeout == timeout):
                return session
            # Конфигурация сервера изменилась — закрываем старую сессию.
            _sessions.pop(server.name, None)
            await _close_stack(stack)
        session, stack = await _open_session(server)
        _sessions[server.name] = (
            session, stack, server.url, server.headers or {}, timeout,
        )
        return session


async def close_sessions() -> None:
    """Закрывает все открытые MCP-сессии (вызывается при завершении работы агента)."""
    async with _get_lock():
        names = list(_sessions.keys())
        for name in names:
            await _drop_session(name)
    if names:
        logger.info(f"MCP: закрыто сессий: {len(names)}")


def _field(obj, *names, default=None):
    """Читает поле по первому найденному имени (совместимость camelCase/snake_case SDK)."""
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _extract_text(result) -> str:
    """Текст из CallToolResult: конкатенация TextContent + structured-ответа."""
    parts: List[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    structured = _field(result, "structuredContent", "structured_content")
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
        timeout = server.timeout or config.MCP_TIMEOUT

        async def _attempt():
            """
            Одна попытка вызова. Возвращает (результат, None) либо (None, причина).

            Транспортные сбои (обрыв соединения, мёртвая сессия, таймаут) считаются
            временными: сессия сбрасывается, чтобы повтор открыл новую.

            Ловим BaseException, а не Exception: при сбое anyio рвёт TaskGroup и наружу
            выходит CancelledError. Настоящую отмену (пользователь прервал ход, это
            определяет _is_cancellation по флагам агента) пробрасываем дальше.
            """
            try:
                session = await _get_session(server)
            except MCPConnectionError as e:
                return None, f"не удалось подключиться: {e}"
            except BaseException as e:
                if _is_cancellation(e):
                    raise
                return None, f"не удалось подключиться: {_error_reason(e)}"
            try:
                result = await asyncio.wait_for(
                    session.call_tool(mcp_tool.name, kwargs or None),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                # Сессия могла остаться в неопределённом состоянии — закрываем её.
                await _drop_session(server.name)
                return None, f"таймаут {timeout}s"
            except BaseException as e:
                if _is_cancellation(e):
                    raise
                # Сессия, вероятно, умерла — сбрасываем кэш, повтор переподключится.
                await _drop_session(server.name)
                return None, f"ошибка вызова: {type(e).__name__}: {e}"
            return result, None

        result, reason = await _attempt()
        if reason is not None:
            # Сервер мог просто перезапускаться: одна повторная попытка на новой сессии
            # делает рестарт MCP незаметным для модели вместо «❌ недоступно».
            logger.info(f"MCP {server.name}: {mcp_tool.name} — {reason}, повтор через "
                        f"{config.MCP_RETRY_DELAY}s")
            if config.MCP_RETRY_DELAY:
                await asyncio.sleep(config.MCP_RETRY_DELAY)
            result, reason = await _attempt()
            if reason is not None:
                return f"❌ MCP {server.name}: {mcp_tool.name} недоступен, повтор не удался: {reason}"

        text = _extract_text(result)
        if _field(result, "isError", "is_error", default=False):
            # Логическая ошибка сервера (неверный ключ, права) — повтор не поможет.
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
    остальные: печатает причину и пропускает сервер.

    Модуль импортируется на старте агента, поэтому ЛЮБОЙ сбой здесь не должен
    выбрасывать исключение наружу: иначе агент не запустится из-за MCP. Настоящая
    отмена (пользователь нажал Ctrl+Break/Ctrl+C) — единственное, что пробрасывается.

    asyncio.run() здесь не годится напрямую: модуль может импортироваться внутри
    уже запущенного цикла (тогда RuntimeError и MCP молча остаётся выключенным).
    _run_sync уводит загрузку в отдельный поток с собственным циклом.
    """
    if not config.MCP_ENABLED:
        return []
    servers = config.MCP_SERVERS
    if not servers:
        return []

    tools: List[StructuredTool] = []
    for server in servers:
        try:
            mcp_tools = _run_sync(lambda: _fetch_tools(server))
            for mt in mcp_tools:
                tools.append(_make_tool(server, mt))
            _last_status[server.name] = f"подключено, инструментов: {len(mcp_tools)}"
            say(f"[MCP] {server.name}: подключено, инструментов: {len(mcp_tools)}")
            logger.info(f"MCP {server.name}: {len(mcp_tools)} инструментов")
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:
            # ИМЕННО BaseException: на недоступном сервере SDK рвёт TaskGroup и наружу
            # выходит CancelledError (наследник BaseException), который `except Exception`
            # не ловит — модуль импортируется в agent.py, и агент не стартовал вовсе.
            if _is_cancellation(e):
                raise
            reason = _error_reason(e)
            _last_status[server.name] = f"ошибка: {reason}"
            say(f"[MCP] {server.name}: не удалось подключиться: {reason}")
            say(f"      {_hint(server, reason)}")
            logger.warning(f"MCP {server.name} connect failed: {reason}")
    return tools


async def _fetch_tools(server):
    """Разовое подключение: initialize + list_tools, сессия закрывается на выходе.

    Сессия здесь одноразовая — список инструментов получаем и сразу закрываем стек,
    чтобы не занимать HTTP-соединение. Постоянная сессия для вызовов откроется
    лениво в _get_session внутри event loop агента.
    """
    session, stack = await _open_session(server)
    try:
        result = await session.list_tools()
        return result.tools
    finally:
        await _close_stack(stack)