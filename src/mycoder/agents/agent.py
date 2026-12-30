"""
AI АГЕНТ С RAG-ПАМЯТЬЮ
Единое ChromaDB для кода и истории
"""
import os
import sys
import asyncio
import random
import time
import json
import signal
import threading
from pathlib import Path
from collections import deque
from typing import Annotated, List, TypedDict, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages, RemoveMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode
from langgraph.errors import GraphRecursionError
from langchain_core.tools import tool

from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
)

import aiosqlite
import httpx

from ..config import config
from ..stores.rag_store import get_rag_store

rag = get_rag_store()

from ..utils.metrics import metrics
from ..utils import context as ctx
from ..utils import loops as loopdet
from ..utils import sandbox
from ..utils.streams import ensure_utf8_streams, say
# Разбор команды reset — модуль только про файлы/БД, агент не импортирует (нет цикла).
from ..utils.reset import parse_reset_command as reset_parse

# Вывод содержит псевдографику и эмодзи: без UTF-8 print() бросает UnicodeEncodeError,
# а ход ради служебной строки прерывать нельзя. cli.py делает то же самое, но агент
# импортируется и напрямую (`python -m mycoder.agents.agent`), и в тестах.
ensure_utf8_streams()

from ..tools.file_tools import (
    list_dir, read_file, write_file, create_dir,
    file_exists, dir_exists, delete_dir, delete_file, pwd,
    edit_file, append_file, reset_read_cache
)
from ..tools.build_tools import npm_install, npm_build, run_command
from ..tools import processes
from ..tools.state_tools import (
    init_project_state, read_project_state, get_roadmap_item,
    update_state_section, set_item_status, start_item, complete_plan_step, close_item,
)
from ..tools.context_tools import drop_context
from ..tools.repo_map_tools import repo_map
from ..tools.mcp_tools import load_mcp_tools, set_cancel_probe
from ..utils.project_state import ProjectState, load_plan, plan_to_context_block

import logging
config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Настройка логирования: уровень и формат из конфига.
# Формат text: %(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s
# Формат json: структурированный JSON для анализа в ИИ.
_log_level = getattr(logging, config.LOG_LEVEL, logging.INFO)
_log_format = ('%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
               if config.LOG_FORMAT == "text" else
               '{"timestamp": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", '
               '"file": "%(filename)s:%(lineno)d", "message": "%(message)s"}')
logging.basicConfig(
    level=_log_level,
    format=_log_format,
    handlers=[logging.FileHandler(str(config.LOGS_DIR / f"agent_{datetime.now():%Y%m%d}.log"), encoding='utf-8')]
)
for lib in ["httpx", "httpcore", "langchain", "langgraph"]:
    logging.getLogger(lib).setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

# ===== ИНСТРУМЕНТЫ ДЛЯ RAG-ПАМЯТИ =====
@tool
def search_memory(query: str) -> str:
    """Поиск по истории диалога. Что обсуждали, какие решения приняли."""
    return rag.search_memory(query)

@tool
def get_decisions() -> str:
    """ПОЛУЧИТЬ ЧТО УЖЕ СДЕЛАНО. Вызывай В НАЧАЛЕ работы чтобы не повторяться."""
    return rag.get_decisions()

@tool
def search_codebase(query: str) -> str:
    """Поиск по кодовой базе проекта: функции, классы, модули, конфиги, запросы."""
    return rag.search_code(query)

# ===== ВСЕ ИНСТРУМЕНТЫ =====
# BASE_TOOLS — локальный набор без MCP. Хранится отдельно, чтобы переподключение MCP
# (команда `mcp retry`) собирало набор заново от базы, а не накапливало инструменты.
BASE_TOOLS = [
    # Файлы
    list_dir, read_file, write_file, edit_file, append_file, create_dir,
    file_exists, dir_exists, delete_dir, delete_file,
    # Сборка и команды
    npm_install, npm_build, run_command,
    # Навигация
    pwd,
    # Состояние проекта и план задачи (контекст-ядро)
    init_project_state, read_project_state, get_roadmap_item,
    update_state_section, set_item_status,
    start_item, complete_plan_step, close_item,
]

if config.RAG_ENABLED:
    # Семантический поиск и память по диалогу — только по явномму включению:
    # их схемы уходят в каждый запрос модели, а хранилище тянет Chroma и эмбеддинги.
    BASE_TOOLS += [search_memory, get_decisions, search_codebase]

if config.REPO_MAP_ENABLED:
    # Карта репозитория — не завязана на RAG: это альтернативная навигация
    # (структура/символы/вызовы) на tree-sitter, без Chroma и эмбеддингов.
    BASE_TOOLS += [repo_map]

if config.MODEL_CONTEXT_CONTROL:
    # Модель сама управляет контекстом: явно удаляет выводы, которые уже использовала.
    BASE_TOOLS += [drop_context]

tools = list(BASE_TOOLS)

def _user_interrupted() -> bool:
    """
    Признак пользовательской отмены для mcp_tools: флаги Ctrl+Break / Ctrl+C.

    Читается через globals(), а не замыканием: `interrupt` создаётся НИЖЕ по модулю
    (после классов), а проба вызывается уже во время загрузки MCP-инструментов на
    импорте — прямой захват имени дал бы NameError и «MCP не подключён».
    """
    ctrl = globals().get("interrupt")
    return bool(ctrl is not None and (ctrl.break_requested or ctrl.quit_requested))


if config.MCP_ENABLED:
    # Внешние MCP-серверы (Jira, Confluence, GitLab и т.п.): агент подключается к ним
    # по URL и получает их инструменты (mcp_<server>_<tool>). Ошибка подключения к
    # одному серверу не роняет остальные — печатает предупреждение и пропускает.
    #
    # Признак пользовательской отмены отдаём в mcp_tools ДО загрузки: anyio доставляет
    # отмену реальным task.cancel(), поэтому по флагу задачи настоящую отмену от шума
    # при обрыве соединения не отличить.
    set_cancel_probe(_user_interrupted)
    tools += load_mcp_tools()


def _repo_map_available() -> bool:
    """Установлен ли пакет грамматик для карты кода (независимо от флага)."""
    try:
        import tree_sitter_language_pack  # noqa: F401
        return True
    except Exception:
        return False


def get_system_prompt():
    """Возвращает системный prompt с подстановкой путей из config."""
    template = config.load_prompt("system.txt")
    values = {
        "WORK_DIR": config.WORK_DIR,
        "DATA_DIR": config.DATA_DIR,
        "SOURCE_DIR": config.SOURCE_DIR_NAME,
        "TARGET_DIR": config.TARGET_DIR_NAME,
        "PROJECT_STATE": config.PROJECT_STATE_FILE,
    }
    # Подсказки про поиск и память зависят от RAG: при выключенном RAG в промпте
    # не должно быть ссылок на инструменты, которых модель не получит
    if config.RAG_ENABLED:
        values["CONTEXT_HINT"] = (
            "Контекст ищи через search_codebase(query), затем читай нужные файлы. "
            "read_file(path) без границ отдаёт файл целиком, если он не больше 400 строк; "
            "дроби только большие файлы: read_file(path, start_line, end_line)."
        )
        values["MEMORY_HINT"] = ("Помни предыдущие просьбы пользователя; при необходимости "
                                 "используй search_memory(query).")
    else:
        values["CONTEXT_HINT"] = (
            "Контекст ищи через list_dir и read_file, по содержимому — команды поиска "
            "(findstr/grep). read_file(path) без границ отдаёт файл целиком, если он не "
            "больше 400 строк; дроби только большие файлы: read_file(path, start_line, end_line)."
        )
        values["MEMORY_HINT"] = (
            f"Памяти диалога нет: опорные факты и решения записывай в "
            f"{config.PROJECT_STATE_FILE} через update_state_section."
        )
    # Карта репозитория: при включённом RAG это второй, «структурный» канал поиска
    # (RAG — что написано, карта — где объявлено и кто вызывает); без RAG — основной.
    if config.REPO_MAP_ENABLED:
        if config.RAG_ENABLED:
            values["CONTEXT_HINT"] += (
                " Где объявлено и кто вызывает — repo_map(query), где написан смысл — "
                "search_codebase(query)."
            )
        else:
            values["CONTEXT_HINT"] = (
                "Структуру проекта и место объявления ищи через repo_map(path, query) — "
                "это карта классов/функций с сигнатурами и вызовами; затем читай файлы "
                "read_file. read_file(path) без границ отдаёт файл целиком, если он не "
                "больше 400 строк; дроби только большие файлы: read_file(path, start_line, end_line)."
            )
    elif _repo_map_available():
        # Карта есть в установленном пакете, но выключена флагом. Без этой строки
        # модель на вопрос «есть ли RepoMap?» отвечает «нет», хотя дело в настройке.
        values["CONTEXT_HINT"] += (
            f" Инструмент карты кода (repo_map) есть, но выключен: включи "
            f"REPO_MAP_ENABLED=true в {config.DATA_DIR / '.env'} и перезапусти агент."
        )
    # Границы доступа: модели нужно знать не «старайся не выходить», а что именно
    # закрыто и как это легально расширить — иначе она ищет обход через run_command.
    if sandbox.enabled():
        rw, ro = sandbox.roots()
        extra = [f"{p} (запись)" for p in rw[1:]] + [f"{p} (только чтение)" for p in ro]
        values["SANDBOX_HINT"] = (
            f"Чтение и запись разрешены только внутри: {rw[0]}"
            + (f"; дополнительно: {'; '.join(extra)}" if extra else "")
            + ". Всё остальное закрыто на уровне инструментов, включая пути внутри команд "
              "(run_command проверяет текст команды). Если нужен файл снаружи — не пытайся "
              "обойти запрет, а назови пользователю каталог и попроси добавить его в "
              f"ALLOWED_DIRS ({config.DATA_DIR / '.env'})."
        )
    else:
        values["SANDBOX_HINT"] = ("Песочница отключена (SANDBOX_MODE=off): файлы и команды "
                                  "доступны без ограничений — работай аккуратно.")
    # Простая замена, чтобы произвольные фигурные скобки в тексте не ломали шаблон
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def _env_summary() -> str:
    """Откуда взялись настройки: проектный .env, пакетный или только окружение."""
    files = list(config.ENV_FILES)
    if not files:
        return "применены только переменные окружения"
    project = [p for p in files if p.parent == config.DATA_DIR]
    if project:
        return str(project[0])
    return (f"{files[-1]} (проектный .env отсутствует — перенесите настройки в "
            f"{config.DATA_DIR / '.env'})")


def _build_system_context() -> str:
    """Фиксированный порядок блоков контекста: система → состояние (целиком) → план → (окно добавляется отдельно)."""
    blocks = [get_system_prompt()]

    # Уровень 1: состояние проекта — всегда сверху и всегда целиком.
    if ProjectState.exists():
        blocks.append("=== СОСТОЯНИЕ ПРОЕКТА (PROJECT_STATE.md) ===\n"
                      + ProjectState.load().to_context_block())
    else:
        blocks.append("=== СОСТОЯНИЕ ПРОЕКТА ОТСУТСТВУЕТ ===\n"
                      "При первой возможности вызови init_project_state (цели, структура, дорожная карта).")

    # Уровень 3 (структура кода): карта репозитория. По умолчанию НЕ вставляется —
    # модель вызывает инструмент repo_map с фильтром, чтобы не съедать окно.
    # Если REPO_MAP_IN_PROMPT=true, сжатый срез идёт после состояния, до плана,
    # и, как состояние, не вытесняется (он небольшой — ограничен REPO_MAP_BUDGET).
    if config.REPO_MAP_ENABLED and config.REPO_MAP_IN_PROMPT:
        try:
            from ..utils import repo_map as repomap
            data = repomap.build(max_files=config.REPO_MAP_MAX_FILES, with_calls=False)
            blocks.append("=== КАРТА РЕПОЗИТОРИЯ (структура кода) ===\n"
                          + repomap.render(data, max_chars=config.REPO_MAP_BUDGET))
        except Exception as exc:
            blocks.append(f"=== КАРТА РЕПОЗИТОРИЯ: недоступна ({exc}) ===")

    # Уровень 2: план текущей задачи — только пока есть активная задача.
    plan_block = plan_to_context_block()
    if plan_block:
        blocks.append("=== " + plan_block + " ===\n"
                      "Отмечай шаги complete_plan_step; когда план пуст — закрой пункт close_item.")

    return "\n\n".join(blocks)

# ===== МОДЕЛЬ =====
def _bind_model(tool_list):
    """
    Создаёт модель с привязанными инструментами.

    Отдельная функция, потому что набор инструментов может измениться после
    переподключения MCP (`mcp retry`): _invoke_model читает глобальный model,
    и его надо пересоздать с новым bind_tools.
    """
    return init_chat_model(
        model=config.MODEL_NAME,
        base_url=config.MODEL_URL,
        api_key=config.API_KEY or "not-needed",
        model_provider='openai',
        temperature=config.TEMPERATURE,
        timeout=config.TIMEOUT,
        max_tokens=config.MAX_TOKENS,
    ).bind_tools(tool_list)


model = _bind_model(tools)


def refresh_mcp_tools() -> str:
    """
    Переподключает MCP и пересобирает набор инструментов и модель.

    Возвращает отчёт по серверам. Набор всегда собирается от BASE_TOOLS, поэтому
    повторные вызовы не накапливают инструменты. Граф пересобирает вызывающий код
    (ModernAgent.reconnect_mcp): ToolNode(tools) фиксирует список на момент сборки.
    """
    global tools, model
    if config.MCP_ENABLED:
        set_cancel_probe(_user_interrupted)
        mcp_list = load_mcp_tools()
    else:
        mcp_list = []
    tools = list(BASE_TOOLS) + mcp_list
    model = _bind_model(tools)

    from ..tools.mcp_tools import get_status
    status = get_status()
    lines = [f"в наборе инструментов mcp_*: {len(mcp_list)}"]
    for srv in status["servers"]:
        lines.append(f"  {srv['name']}  {srv['url']}  — {srv['status']}")
    if not config.MCP_ENABLED:
        lines.insert(0, "MCP выключен (MCP_ENABLED=false)")
    return "\n".join(lines)

# ===== ThreadPool =====
executor = ThreadPoolExecutor(max_workers=2)

# Маркер замены списка сообщений в состоянии (а не дописывания). fit_window
# сжимает окно диалога, но это сжатие должно попадать в чекпоинт, иначе
# state.messages копит всю историю и checkpoint.sqlite растёт неограниченно.
# add_messages только дописывает, поэтому замена идёт через маркер, который
# перехватывает редьюсер ниже (строка — сериализуется безопасно).
_MSG_REPLACE = "__mycoder_replace_messages__"

def _messages_reducer(current, update):
    """Редьюсер messages: маркер _MSG_REPLACE заменяет список (компакт окна),
    остальное — стандартное дописывание add_messages (в т.ч. RemoveMessage)."""
    if update and isinstance(update[0], str) and update[0] == _MSG_REPLACE:
        return list(update[1:])
    return add_messages(current, update)


# ===== СОСТОЯНИЕ =====
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], _messages_reducer]
    continues: int  # сколько авто-продолжений сделано в текущем ходе
    loop_nudged: int  # сколько подталкиваний против зацикливания сделано в текущем ходе
    loop_asked: int   # 0 = не спрашивали, 1 = ждём ответ на LOOP-вопрос, 2 = вопрос исчерпан
    loop_overrides: int  # сколько раз модель отклонила остановку (LOOP=NO) в текущем ходе
    loop_key: str     # ключ зациклившегося вызова (для стоп-сообщения после ответа)

# ===== УЗЛЫ ГРАФА =====

def _is_ok(content) -> bool:
    """Признак успешного результата: инструменты помечают его символом ✅"""
    return '✅' in str(content)


def _tool_status(content) -> str:
    """
    Статус результата инструмента для лога и учёта хода: "OK" | "WARN" | "ERROR".

    Успех не всегда помечен ✅: read_file возвращает «Файл '...': всего N строк»,
    list_dir — «Содержимое '...':», search_codebase — «[FILE] ...». Поэтому статус
    определяется по началу текста: ❌ = ошибка, ⚠️/⏸️ = предупреждение (не-ноль exit,
    за концом файла, требуется подтверждение), остальное — успех.
    """
    text = str(content).strip()
    head = text[:8]
    if text.startswith("❌") or "❌" in head:
        return "ERROR"
    if text.startswith("⚠️") or text.startswith("⏸️") or "⚠️" in head:
        return "WARN"
    return "OK"


def _result_preview(content, limit: int) -> str:
    """Однострочное превью результата: переводы строк/отступы схлопываются, хвост обрезается."""
    text = " ".join(str(content).split())
    return text if len(text) <= limit else text[:limit] + f"… (+{len(text) - limit} симв.)"

def _get_importance(msg: BaseMessage) -> float:
    """Важность сообщения для сохранения в RAG"""
    content = msg.content if hasattr(msg, 'content') else str(msg)
    
    if isinstance(msg, HumanMessage):
        if any(w in content.lower() for w in ['создай', 'напиши', 'сделай', 'progress']):
            return 0.9
        return 0.5
    
    if isinstance(msg, AIMessage):
        if '```' in content and len(content) > 300:
            return 0.9
        if _is_ok(content):
            return 0.8
        return 0.4
    
    if isinstance(msg, ToolMessage):
        if _is_ok(content):
            return 0.7
        return 0.3
    
    return 0.3

# Статистика последнего собранного окна (для печати в CLI)
CTX_INFO: dict = {}
# Калибровка бюджета: коэффициент, на который пересчитывается бюджет диалога
# после того, как фактический input_tokens из usage_metadata оказался заметно
# крупнее/мельче нашей оценки. 1.0 — оценка точна, коэффициент не применяется.
# Ограничен [0.5, 1.5], чтобы одна нетипичная итерация не сбила окно.
BUDGET_FACTOR: float = 1.0


def _calibrate_budget(system_tokens: int, real_input: int,
                      system_and_window_estimate: int) -> None:
    """
    Уточняет BUDGET_FACTOR по фактическому размеру запроса.

    real_input — фактические input_tokens из ответа API (система + окно + схемы).
    system_and_window_estimate — наша оценка того же (система + окно + схемы).
    ratio = real/estimate. Бюджет — физический потолок в РЕАЛЬНЫХ токенах; нужен множитель 1/ratio.
    При завышенной оценке (ratio<1) реальных меньше — бюджет можно поднять; при заниженной (ratio>1) — снизить, чтобы не упереться в окно.
    Раньше множитель домножался на ratio в обе стороны — бюджет уползал к 0.5 (вытеснение на ~40% окна).
    """
    global BUDGET_FACTOR
    if not config.CALIBRATE_BUDGET:
        return
    if real_input <= 0 or system_and_window_estimate <= 0:
        return
    ratio = real_input / system_and_window_estimate
    # Санитарная проверка: некоторые провайдеры (GigaChat) возвращают в
    # usage_metadata.input_tokens НЕ полный промпт, а малую часть (реальный
    # случай: 352 токена при оценке 209k). Такое число не годится для
    # калибровки ВВЕРХ: 1/ratio улетает в сотни, фактор прибивается к
    # потолку 1.5, бюджет вытеснения раздувается и компакт перестаёт
    # срабатывать (окно растёт неограниченно). Вниз калибровать можно —
    # заниженная оценка реально опасна (упор в окно провайдера).
    if ratio < 0.5:
        logger.warning(f"Calibration skipped: input_tokens={real_input} — это "
                       f"{ratio:.1%} оценки ({system_and_window_estimate:,}); "
                       f"провайдер вернул не полный размер промпта")
        return
    # Сдвигаем только при расхождении больше 15%: меньшее — в пределах шума
    if 0.85 <= ratio <= 1.15:
        # оценка точна, плавный возврат к 1.0
        BUDGET_FACTOR = BUDGET_FACTOR * 0.5 + 0.5
    else:
        # сдвиг к 1/ratio
        target = 1.0 / ratio
        BUDGET_FACTOR = BUDGET_FACTOR * 0.5 + target * 0.5
    # Раньше коэффициент ограничивался сверху 1.0 (min(1.0, BUDGET_FACTOR) при
    # применении): при завышенной оценке (ratio<1) бюджет можно было только
    # снижать, но никогда — вернуть обратно, и он хронически сползал к 0.5,
    # вызывая постоянное вытеснение. Теперь допуск симметричен: [0.5, 1.5],
    # а физический потолок держит _turn_budget: бюджет вытеснения не превышает
    # ёмкость диалога даже при факторе 1.5.
    BUDGET_FACTOR = max(0.5, min(1.5, BUDGET_FACTOR))


def _turn_budget(system_tokens: int) -> int:
    """
    Бюджет вытеснения для текущего хода: budget_for * BUDGET_FACTOR, но НЕ БОЛЬШЕ
    ёмкости диалога (capacity_for). Без потолка раздутый фактор (например,
    прибитый к 1.5 мусорным input_tokens от провайдера) поднимал бюджет выше
    ёмкости — ступени вытеснения в fit_window не срабатывали вовсе, и окно
    росло неограниченно (реальный инцидент: 209k токенов при ёмкости 200k,
    окно 829/829, ни одного вытеснения).
    """
    return min(int(ctx.budget_for(system_tokens) * BUDGET_FACTOR),
               ctx.capacity_for(system_tokens))


def _compose_window(messages: list, system_msg: SystemMessage, budget: int,
                    system_tokens: int = 0, capacity: int = 0) -> list:
    """
    Собирает запрос модели: системный блок + окно диалога, вписанное в budget токенов.
    Структура диалога сохраняется: окно не начинается с ToolMessage без своей пары,
    последний запрос пользователя остаётся в контексте всегда.

    budget — жёсткий потолок вытеснения; capacity — ёмкость диалога для порога
    COMPACT_START_PERCENT (если 0, берётся равной budget — прежнее поведение).
    """
    window, stats = ctx.fit_window(messages, budget, config._keep_last_messages, tools,
                                   capacity or None)
    stats["budget"] = budget
    stats["system"] = system_tokens
    stats["limit"] = config.MAX_CONTEXT
    if capacity:
        stats["capacity"] = capacity
    # Номер композиции: по нему вывод отличает свежую статистику от прошлого хода
    seq = CTX_INFO.get("seq", 0) + 1
    CTX_INFO.clear()
    CTX_INFO.update(stats)
    CTX_INFO["seq"] = seq
    return [system_msg] + window


def _turn_tool_calls(messages: list) -> list:
    """
    Все tool_calls из истории (в хронологическом порядке) для детектора зацикливания.
    Возвращает список {"name": str, "args": dict}.
    """
    calls = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            if isinstance(tc, dict):
                calls.append({"name": tc.get("name", ""), "args": tc.get("args", {})})
    return calls


def _loop_count(calls: list, key: str) -> int:
    """Сколько раз ключ вызова встречается в истории (для сообщения)."""
    return sum(1 for c in calls if loopdet.call_key(c.get("name", ""), c.get("args", {})) == key)


def _reread_count(calls: list, key: str) -> int:
    """Сколько раз файл из ключа `reread:<path>` читался (для сообщения)."""
    path = str(key or "").split(":", 1)[-1]
    count = 0
    for c in calls:
        if loopdet.is_mutating(c.get("name", "")):
            count = 0          # файл правили — счёт с нуля
        elif str(c.get("name", "")).strip().lower() == "read_file" and loopdet._call_path(c) == path:
            count += 1
    return count


def _loop_guard(state: AgentState, response: AIMessage, calls: list, key: str):
    """
    Единая обработка зацикливания: подталкивание → вопрос LOOP=YES/NO → graceful stop.

    Используется двумя сигналами: `detect_loop` (повтор точного вызова/карусель) и
    `detect_reread` (повторное чтение одного файла со сдвигом диапазона). Возвращает
    dict-обновление состояния, если ход надо скорректировать, иначе None.
    """
    is_reread = str(key or "").startswith("reread:")
    count = _reread_count(calls, key) if is_reread else _loop_count(calls, key)
    nudged = state.get("loop_nudged", 0) or 0
    # response — AIMessage с незакрытыми tool_calls (зацикленный вызов мы НЕ исполняем).
    # Оставляем их висящими — следующий ход получит 422, поэтому закрываем заглушками
    # сразу; healed_response = [response, ...stub ToolMessage].
    healed_response, _ = ctx.repair_missing_tool_results([response])
    if nudged == 0:
        logger.warning(f"Loop detected (#{count}x): {key} — подталкивание")
        text = (loopdet.reread_nudge(key, count) if is_reread
                else loopdet.loop_nudge(key, count))
        return {"messages": healed_response + [HumanMessage(content=text)], "loop_nudged": 1}
    # Повторное зацикливание: сначала спрашиваем модель (LOOP=YES/NO),
    # ответ решает — стоп или продолжение; вопроса не больше одного за ход
    # и не больше LOOP_MAX_OVERRIDES отклонений. Затем — graceful stop.
    asked = state.get("loop_asked", 0) or 0
    overrides = state.get("loop_overrides", 0) or 0
    if (config.LOOP_ASK and asked == 0
            and overrides < config.LOOP_MAX_OVERRIDES):
        logger.warning(f"Loop persists (#{count}x): {key} — спрашиваю модель")
        say(f"   ⚠️ Зацикливание ({count}x): `{key[:80]}` — спрашиваю модель (LOOP=YES/NO)...")
        ask = HumanMessage(content=loopdet.loop_ask_note(key, count))
        return {"messages": healed_response + [ask], "loop_asked": 1, "loop_key": key}
    # Graceful stop: вопрос выключен/исчерпан или отклонения исчерпаны
    logger.warning(f"Loop persists (#{count}x): {key} — graceful stop")
    what = (f"файл `{str(key).split(':', 1)[-1]}` перечитывался {count} раз без правок"
            if is_reread else f"вызов `{key}` повторился {count} раз")
    stop_msg = AIMessage(content=(
        f"⏹ Остановился: зацикливание — {what}. "
        f"Не буду повторять. Сделанное в этом ходе сохранено. "
        f"Продолжи с другого подхода или уточни задачу."
    ))
    return {"messages": healed_response + [stop_msg]}


async def call_model(state: AgentState) -> dict:
    """Вызов модели: системный блок + окно диалога, вписанное в бюджет контекста"""
    messages = list(state["messages"])
    # Смежность результатов ДО сборки окна: результат каждого tool_call должен
    # стоять НЕПОСРЕДСТВЕННО после вызова — GigaChat отвечает 422 и тогда, когда
    # результат есть, но стоит позже (после реплик пользователя; так оставляют
    # прерванные ходы и заглушки, дописанные в конец состояния). Проверки «результат
    # где-то после» этот случай не видят, поэтому нужен именно перенос. Заглушки
    # для вовсе незакрытых вызовов в состояние НЕ дописываются (прежде это само
    # порождало разрыв смежности): их смежно закрывают _normalize_history_once
    # в начале хода и _close_orphan_calls при graceful stop.
    messages, _ = ctx.group_tool_results(messages)

    system_msg = SystemMessage(content=_build_system_context())
    system_tokens = ctx.count_tokens([system_msg])
    # Ёмкость диалога — база порога COMPACT_START_PERCENT (без резерва под ответ
    # и без BUDGET_FACTOR). Бюджет — жёсткий потолок вытеснения (с ними обоими).
    capacity = ctx.capacity_for(system_tokens)
    budget = _turn_budget(system_tokens)
    minimal = _compose_window(messages, system_msg, budget, system_tokens, capacity)

    logger.info(f"Context: {len(messages)}->{CTX_INFO['kept']} messages, "
                f"{CTX_INFO['tokens']:,}/{budget:,} tokens (system {system_tokens:,}), "
                f"compacted {CTX_INFO.get('compacted', 0)}")
    
    # Сохраняем ВАЖНЫЕ сообщения в RAG (решения, код)
    recent = messages[-5:] if config.RAG_ENABLED else []
    for msg in recent:
        imp = _get_importance(msg)
        if imp > 0.6:
            rag.add_message(msg, imp)
        
        # Решения сохраняем отдельно
        content = msg.content if hasattr(msg, 'content') else ''
        if isinstance(msg, AIMessage) and _is_ok(content):
            rag.add_decision(content[:500])
        elif isinstance(msg, ToolMessage) and _is_ok(msg.content):
            rag.add_decision(str(msg.content)[:500])
    
    # Вызов модели. При переполнении окна — уточнить лимит из ошибки и пересобрать окно
    response = None
    last_error = None
    for factor in (1.0, 0.6, 0.35):
        if factor != 1.0:
            minimal = _compose_window(messages, system_msg, int(budget * factor),
                                      system_tokens, capacity)
        try:
            response = await _invoke_model(minimal)
            break
        except Exception as e:
            last_error = e
            if not ctx.is_context_error(e):
                break
            limit = ctx.parse_context_limit(e)
            if limit and limit < config.MAX_CONTEXT:
                config.MAX_CONTEXT = limit
                capacity = ctx.capacity_for(system_tokens)
                budget = _turn_budget(system_tokens)
            logger.warning(f"Context overflow (factor {factor}): {type(e).__name__}: {str(e)[:200]}")
    if response is None:
        logger.error(f"Model call failed: {type(last_error).__name__}: {last_error}", exc_info=True)
        return {"messages": [AIMessage(content=f"ERROR: {type(last_error).__name__}: {str(last_error)[:300]}")]}

    # Фактический размер запроса из ответа API точнее нашей оценки — дальше показываем его
    usage = getattr(response, "usage_metadata", None) or {}
    if usage.get("input_tokens"):
        CTX_INFO["real"] = int(usage["input_tokens"])
        logger.info(f"Context fill: {ctx.describe_fill(CTX_INFO)}")
        # Калибровка: если фактический запрос заметно отличается от оценки,
        # следующий шаг пересоберёт окно с уточнённым бюджетом.
        # Оценка = система + окно; схемы уже входят в CTX_INFO["tokens"],
        # поэтому повторно их НЕ прибавляем (иначе ratio ложно занижается
        # и BUDGET_FACTOR сползает вниз, вызывая постоянное вытеснение).
        _calibrate_budget(system_tokens, int(usage["input_tokens"]),
                          system_tokens + CTX_INFO.get("tokens", 0))

    # Авто-продолжение: если ответ оборвался по лимиту токенов или пустой
    # и при этом нет вызовов инструментов — подталкиваем модель дописать, а не молча завершаем ход.
    if config.AUTO_CONTINUE:
        finish = (getattr(response, "response_metadata", {}) or {}).get("finish_reason")
        has_tools = bool(getattr(response, "tool_calls", None))
        empty = not str(getattr(response, "content", "") or "").strip()
        cont = state.get("continues", 0) or 0
        if not has_tools and (finish == "length" or empty) and cont < config.MAX_CONTINUES:
            logger.warning(f"Auto-continue #{cont+1}: finish_reason={finish}, empty={empty}")
            nudge = HumanMessage(content=(
                "Твой ответ оборвался или оказался пустым. Продолжай ровно с того места, "
                "где остановился: допиши файл/действие до конца. Не повторяй уже сделанное "
                "и не начинай заново. Если файл большой — дописывай его частями (append_file)."
            ))
            return {"messages": [response, nudge], "continues": cont + 1}

    # Ответ на LOOP-вопрос (внедряется ниже, при повторном зацикливании): модель
    # отвечает в том же ходе — LOOP=YES (застряла) / LOOP=NO (осознанно продолжает).
    # По ответу решаем, останавливать ход или дать продолжить.
    if state.get("loop_asked", 0) == 1:
        asked_key = state.get("loop_key", "") or ""
        answer = str(getattr(response, "content", "") or "").strip()
        verdict = loopdet.parse_loop_answer(answer)
        has_tools = bool(getattr(response, "tool_calls", None))
        overrides = state.get("loop_overrides", 0) or 0
        if verdict == "no" or (verdict is None and has_tools):
            # LOOP=NO — или модель молча продолжила действиями (игнорируя формат):
            # ход продолжается. Повтор того же вызова поймает детектор ниже, а раз
            # вопрос уже исчерпан (loop_asked=2) — сразу graceful stop.
            logger.warning(f"Loop ask: {verdict or 'нет маркера, модель продолжает'} — "
                           f"продолжаем ход (override #{overrides + 1})")
            if has_tools:
                return {"messages": [response], "loop_asked": 2,
                        "loop_overrides": overrides + 1}
            go_on = HumanMessage(content=(
                "Продолжай по твоему плану, но не повторяй тот же вызов без изменений. "
                "Если план не сработает — остановись и объясни, что не получается."
            ))
            return {"messages": [response, go_on], "loop_asked": 2,
                    "loop_overrides": overrides + 1}
        # LOOP=YES или ответ без маркера — консервативно останавливаем ход.
        # Пояснение модели попадает в стоп-сообщение: следующий ход продолжит осмысленно.
        note = f" Пояснение модели: {answer[:300]}" if answer else ""
        logger.warning(f"Loop ask: {verdict or 'нет маркера'} — graceful stop")
        stop_msg = AIMessage(content=(
            f"⏹ Остановился: зацикливание — вызов `{asked_key}` повторялся, "
            f"модель это подтвердила.{note} Сделанное в этом ходе сохранено. "
            f"Продолжи с другого подхода или уточни задачу."
        ))
        return {"messages": [response, stop_msg], "loop_asked": 2}

    # Защита от зацикливания: если модель повторяет один и тот же вызов инструментов
    # LOOP_THRESHOLD раз в последних LOOP_WINDOW вызовах — подталкивание; при повторном
    # зацикливании — graceful stop (резюме без tool_calls, should_continue вернёт END).
    # Отдельный сигнал detect_reread ловит «карусель» со сдвигом диапазона:
    # один и тот же файл читается повторно (40–77 → 40–78 → 39–78 …) без правок.
    if config.LOOP_DETECT:
        new_calls = getattr(response, "tool_calls", None) or []
        if new_calls:
            history = _turn_tool_calls(messages)
            history.extend({"name": tc.get("name", ""), "args": tc.get("args", {})} for tc in new_calls)
            logger.info(f"Loop check: {len(history)} calls in history, threshold={config.LOOP_THRESHOLD}, window={config.LOOP_WINDOW}")
            # Сводка хвоста (только name + короткий аргумент): по ней в логе видна
            # «карусель», даже если детектор по каким-то причинам промолчал.
            logger.debug(f"Loop tail ({min(12, len(history))}): {loopdet.describe_tail(history, 12)}")
            loop_key = loopdet.detect_loop(history, config.LOOP_THRESHOLD, config.LOOP_WINDOW)
            # Повторное чтение того же файла со сдвигом диапазона — второй сигнал,
            # не зависящий от точных start_line/end_line (см. loops.detect_reread).
            if not loop_key and getattr(config, "READ_PATH_BLOCK", 0):
                loop_key = loopdet.detect_reread(
                    history, config.READ_PATH_BLOCK,
                    config.READ_PATH_OVERLAP_PERCENT, config.LOOP_WINDOW,
                    no_bounds_max=config.MAX_READ_LINES)
                if loop_key:
                    logger.warning(f"Re-read detected: {loop_key}")
            if loop_key:
                guard = _loop_guard(state, response, history, loop_key)
                if guard is not None:
                    return guard

    return {"messages": [response]}

# ===== ПОВТОРНЫЕ ПОПЫТКИ ВЫЗОВА МОДЕЛИ =====
# 429 (rate limit) и 5xx — временные сбои провайдера: повторять.
# 400/401/403/404/413 и ошибки контекста — повторение не поможет: не ретраим.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 520, 522, 524}
# Формулировки rate limit у провайдеров, которые не ставят status_code в исключение
_RATE_LIMIT_MARKERS = (
    "rate limit", "rate_limit", "ratelimit", "too many requests",
    "quota", "limit exceeded", "requests per second", "requests per minute",
    "try again", "please retry",
)


class RetryableModelError(Exception):
    """Временная ошибка вызова модели (429/5xx/сеть): подлежит повтору."""

    def __init__(self, exc: BaseException, status: Optional[int] = None):
        self.exc = exc
        self.status = status
        super().__init__(f"{type(exc).__name__}: {exc}")


class _ActionBudgetExceeded(Exception):
    """Исчерпан бюджет вызовов инструментов за ход (MAX_ACTIONS_PER_TURN)."""

    def __init__(self, count: int):
        self.count = count
        super().__init__(f"MAX_ACTIONS_PER_TURN={count}")


def _http_status(exc: BaseException) -> Optional[int]:
    """HTTP-статус из исключения: у openai/langchain он в разных местах."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        # httpx.HTTPStatusError: .response.status_code; некоторые обёртки — .status
        status = getattr(getattr(exc, "response", None), "status", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _is_retryable(exc: BaseException) -> bool:
    """Временная ли ошибка: 429/5xx/сеть — да; 4xx (кроме 408) и контекст — нет."""
    if ctx.is_context_error(exc):
        return False
    status = _http_status(exc)
    if status is not None:
        return status in _RETRYABLE_STATUS
    # Сетевые ошибки без статуса: таймауты, обрыв соединения, DNS
    if isinstance(exc, (httpx.TransportError, asyncio.TimeoutError, ConnectionError, TimeoutError)):
        return True
    # Провайдер не поставил статус: ищем формулировки rate limit в тексте
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _RATE_LIMIT_MARKERS)


def _retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Заголовок Retry-After из ответа, если провайдер его прислал (секунды)."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        # Некоторые обёртки кладут заголовки прямо в исключение
        headers = getattr(exc, "headers", None)
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _retry_delay(attempt: int, exc: BaseException) -> float:
    """
    Задержка перед попыткой N (1-based): экспонента + jitter, но не меньше Retry-After.
    attempt=1 (первый ретрай после первого сбоя) — базовая задержка.
    """
    base = config.RETRY_BASE_DELAY * (config.RETRY_MULTIPLIER ** max(0, attempt - 1))
    delay = min(config.RETRY_MAX_DELAY, base) + random.uniform(0, 1.0)
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        delay = max(delay, min(retry_after, config.RETRY_MAX_DELAY * 2))
    return delay


async def _interruptible_sleep(seconds: float) -> None:
    """Сон, который просыпается от Ctrl+Break / «stop»: прерывание не ждёт паузу."""
    if interrupt.break_requested or interrupt.quit_requested:
        raise asyncio.CancelledError("прерывание во время ожидания ретрая")
    try:
        await asyncio.wait_for(asyncio.sleep(seconds), timeout=seconds)
    except asyncio.TimeoutError:
        pass


def _is_result_pairing_error(e: BaseException) -> bool:
    """422 GigaChat «every assistant function call must have a result in history»."""
    text = f"{type(e).__name__}: {e}".lower()
    if "must have a result" in text or "function call must have" in text:
        return True
    status = getattr(e, "status_code", None) or getattr(e, "code", None)
    return status == 422 and "invalid_params" in text


async def _invoke_model(messages: list):
    """
    Вызов модели с повторными попытками на временные ошибки (429, 5xx, сеть).

    Задержка растёт экспоненциально (RETRY_BASE_DELAY * RETRY_MULTIPLIER^n)
    с потолком RETRY_MAX_DELAY и случайным jitter; если провайдер прислал
    Retry-After — ждём не меньше него. На каждом ретрае печатается строка
    [RETRY], чтобы ожидание не выглядело зависанием. Ctrl+Break/«stop»
    прерывает ожидание сразу.

    Отдельно обрабатывается 422 про спаривание tool-вызовов: история чинится
    заглушками результатов и запрос повторяется один раз (самовосстановление
    отравленного треда без сброса).
    """
    state = {"stage": 0, "messages": list(messages)}

    async def _call():
        while True:
            try:
                return await model.ainvoke(state["messages"])
            except Exception as e:
                if not _is_result_pairing_error(e):
                    raise
                if state["stage"] == 0:
                    state["stage"] = 1
                    fixed, fixed_count = ctx.group_tool_results(state["messages"])
                    print(f"[REPAIR] 422: восстановлена смежность результатов "
                          f"(перенесено/закрыто: {fixed_count})", flush=True)
                    logger.warning(f"422 pairing: adjacency repaired ({fixed_count})")
                    state["messages"] = fixed
                    continue
                if state["stage"] == 1:
                    state["stage"] = 2
                    state["messages"] = ctx.strip_all_tool_calls(state["messages"])
                    print("[REPAIR] 422: сняты ВСЕ tool_calls из истории "
                          "(жёсткое восстановление треда)", flush=True)
                    logger.warning("422 pairing: stripped all tool_calls (hard recovery)")
                    continue
                raise

    if config.MAX_RETRIES <= 0:
        return await _call()

    last_exc: Optional[BaseException] = None
    attempt_no = 0
    while True:
        attempt_no += 1
        try:
            return await _call()
        except Exception as e:
            if not _is_retryable(e) or attempt_no > config.MAX_RETRIES:
                raise
            last_exc = e
            status = _http_status(e)
            delay = _retry_delay(attempt_no, e)
            label = f"HTTP {status}" if status else type(e).__name__
            print(f"[RETRY] {label}: попытка {attempt_no}/{config.MAX_RETRIES}, "
                  f"жду {delay:.0f}с", flush=True)
            logger.warning(f"Model call retry {attempt_no}/{config.MAX_RETRIES} "
                           f"after {label}: {str(e)[:200]}")
            await _interruptible_sleep(delay)

def should_continue(state: AgentState) -> str:
    last = state["messages"][-1] if state["messages"] else None
    if last is None:
        return END
    # Только что добавили подталкивающее сообщение — продолжаем в том же ходе
    if isinstance(last, HumanMessage):
        return "agent"
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END

# ===== ГРАФ =====
def build_graph():
    workflow = StateGraph(AgentState)
    tool_node = ToolNode(tools)
    
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "agent": "agent", END: END})
    workflow.add_edge("tools", "agent")
    
    return workflow.compile()

# ===== ХОД: УЧЁТ СДЕЛАННОГО (для резюме после прерывания) =====
class TurnLog:
    """
    Журнал одного хода: какие инструменты вызывались, чем закончились, что сказала модель.

    Нужен дважды: после прерывания по нему печатается резюме для пользователя, и тем же
    текстом пополняется тред, чтобы следующий ход модели продолжал работу, а не начинал
    её заново.
    """
    # Аргумент, по которому вызов узнаётся в резюме (в порядке предпочтения)
    ARG_KEYS = ("command", "path", "query", "item_id", "id", "name", "content")

    def __init__(self, started: float):
        self.started = started
        self.steps = 0        # ходов модели
        self.actions = []     # dict: name, arg, status, note
        self.pending = {}     # tool_call_id -> индекс незакрытого вызова в actions
        self.tools_used = []
        self.full = ""        # весь текст модели за ход
        self.reason = ""      # чем прерван: Ctrl+Break | stop | Ctrl+C
        self.elapsed = 0.0
        self.killed = 0       # сколько дочерних процессов пришлось убить
        self._call_counts = {}  # call_key -> сколько раз вызывался (для маркировки повторов)

    def step(self) -> None:
        self.steps += 1

    def add_text(self, text: str) -> None:
        self.full += text

    @classmethod
    def _arg(cls, args: dict) -> str:
        # Для read_file показываем диапазон (start_line–end_line), чтобы повторы были видны
        if args.get("start_line") or args.get("end_line"):
            s = args.get("start_line") or 1
            e = args.get("end_line") or "…"
            return f"{args.get('path', '')} ({s}–{e})"
        for key in cls.ARG_KEYS:
            value = args.get(key)
            if value:
                return " ".join(str(value).split())[:60]
        return ""

    def call(self, tc: dict) -> None:
        """Зафиксировать вызов инструмента (результата на этот момент ещё нет)."""
        name = tc.get("name") or "?"
        args = tc.get("args") or {}
        note = ""
        body = args.get("content") or args.get("new_text")
        if name in ("write_file", "append_file", "edit_file") and body:
            note = f"{len(str(body))} симв."
        # Считаем повторы: если тот же вызов (name + args) уже был — маркируем
        from ..utils import loops as loopdet
        call_key = loopdet.call_key(name, args)
        count = self._call_counts.get(call_key, 0) + 1
        self._call_counts[call_key] = count
        if count > 1:
            note = f"{note} · {count}-й раз".strip(" ·")
        self.actions.append({"name": name, "arg": self._arg(args), "status": "⏳", "note": note})
        self.tools_used.append(name)
        if tc.get("id"):
            self.pending[tc["id"]] = len(self.actions) - 1

    def close(self, msg: ToolMessage) -> None:
        """Закрыть вызов результатом: ⏳ больше не висит, статус = успех/ошибка."""
        idx = self.pending.pop(getattr(msg, "tool_call_id", None), None)
        if idx is None or idx >= len(self.actions):
            return
        status = _tool_status(msg.content)
        self.actions[idx]["status"] = "❌" if status == "ERROR" else "✅"

    @property
    def unfinished(self) -> list:
        return [a for a in self.actions if a["status"] == "⏳"]

    def summary(self, limit: int) -> list:
        """Строки резюме для консоли."""
        lines = [f"[INTERRUPT] Ход прерван ({self.reason}) на {self.elapsed:.1f}s"]
        if self.killed:
            lines.append(f"   ⛔ остановлено дочерних процессов: {self.killed}")
        lines.append(f"   Шагов модели: {self.steps} · вызовов инструментов: {len(self.actions)}")
        for a in self.actions:
            tail = f" ({a['note']})" if a["note"] else ""
            mark = "   ← здесь остановились" if a["status"] == "⏳" else ""
            lines.append(f"   {a['status']} {a['name']} {a['arg']}{tail}{mark}".rstrip())
        text = " ".join(self.full.split())
        if text:
            if len(text) > limit:
                text = "…" + text[-limit:]
            lines.append(f"   Текст модели (финальный фрагмент): {text}")
        if self.unfinished:
            lines.append("   Не доделано: " + ", ".join(
                f"{a['name']} {a['arg']}".strip() for a in self.unfinished))
        else:
            lines.append("   Все вызовы инструментов закрыты результатами.")
        lines.append("   Продолжайте: «продолжай» или уточните задачу — сделанное не повторяется.")
        return lines

    def note(self) -> str:
        """Пометка в тред: модель обязана увидеть, что ход оборван и почему."""
        done = "; ".join(
            f"{a['name']} {a['arg']}".strip() for a in self.actions[-8:] if a["status"] != "⏳"
        ) or "инструменты не отработали"
        left = ", ".join(f"{a['name']} {a['arg']}".strip() for a in self.unfinished) or "нет"
        return (f"[СИСТЕМА] Ход прерван пользователем ({self.reason}) на {self.elapsed:.0f}s. "
                f"Уже сделано: {done}. Незакрытый вызов: {left}. "
                f"Не начинай работу заново и не повторяй выполненные шаги: дождись указания "
                f"пользователя и продолжай с незавершённого места.")


# ===== ПРЕРЫВАНИЕ =====
class InterruptController:
    """
    Флаги прерывания: Ctrl+Break снимает текущий ход и возвращает в диалог,
    Ctrl+C (и SIGTERM) завершают сессию.

    Обработчик сигнала только выставляет флаги — на Windows он выполняется в отдельном
    потоке консоли, и трогать отсюда event loop нельзя. Реагирует watchdog внутри хода
    (опрос флагов раз в INTERRUPT_POLL): loop.add_signal_handler на Windows не поддерживается.
    """

    def __init__(self):
        self.break_requested = False
        self.quit_requested = False
        self.phase = "startup"   # startup | input | turn | cleanup | done
        self.hits = 0

    def on_break(self, sig=None, frame=None) -> None:
        self.break_requested = True
        self.hits += 1

    def on_quit(self, sig=None, frame=None) -> None:
        self.quit_requested = True
        self.hits += 1

    def begin_turn(self) -> None:
        self.break_requested = False
        self.quit_requested = False
        self.phase = "turn"

    def begin_input(self) -> None:
        self.phase = "input"

    def finish(self) -> None:
        self.phase = "done"


# ===== ВВОД ПОЛЬЗОВАТЕЛЯ =====
class StdinReader:
    """
    Чтение stdin в демон-потоке с передачей строк в event loop.

    Обычный run_in_executor(None, input) не годится: поток, зависший в input(), asyncio
    не убивает, и при завершении интерпретатор ждёт его до конца — то самое зависание после
    Ctrl+C. Демон-поток завершение не блокирует, а строки, набранные во время хода, не
    теряются: INTERRUPT_COMMAND прерывает ход там, где терминал не передаёт Ctrl+Break.
    """

    STOP_WORDS = {config.INTERRUPT_COMMAND, "стоп", "прерви", "interrupt", "abort"}

    def __init__(self, loop):
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.pending: deque = deque()   # набранное впрок, но не команда прерывания
        self.eof = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="stdin-reader")
        self.thread.start()

    def _run(self) -> None:
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                self.loop.call_soon_threadsafe(self._set_eof)
                return
            self.loop.call_soon_threadsafe(self.queue.put_nowait, line)

    def _set_eof(self) -> None:
        self.eof = True
        self.queue.put_nowait(None)

    def poll(self) -> list:
        """Строки, накопленные, пока агент работал (ничего не блокирует)."""
        out = []
        while True:
            try:
                out.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                return out

    def stop_word(self) -> bool:
        """
        Проверить набранное во время хода: команда прерывания → True.
        Прочее возвращается в очередь и будет прочитано как обычный ввод.
        """
        for line in self.poll():
            if line is None:
                continue
            if line.strip().lower() in self.STOP_WORDS:
                return True
            self.pending.append(line)
        return False

    async def readline(self) -> Optional[str]:
        """Следующая реплика пользователя; None — выход (Ctrl+C или EOF)."""
        interrupt.begin_input()
        while True:
            if self.pending:
                return self.pending.popleft().strip()
            try:
                line = await asyncio.wait_for(self.queue.get(), timeout=config.INTERRUPT_POLL)
            except asyncio.TimeoutError:
                if interrupt.quit_requested:
                    return None
                if interrupt.break_requested:
                    # Прерывать нечего: Break на пустом промпте игнорируется
                    interrupt.break_requested = False
                continue
            if line is None:
                return None
            return line.strip()


# ===== АГЕНТ =====
class ModernAgent:
    def __init__(self):
        self.graph = None
        self.checkpointer = None
        self.db = None
        self.thread_id = "main"
        self.total_requests = 0
        self._prune_count = 0   # сколько раз чистили чекпоинты (для периодичности VACUUM)
        self.start_time = datetime.now()
        self.reader = None      # StdinReader: нужен, чтобы ловить «stop» внутри хода
    
    async def initialize(self):
        path = config.CHECKPOINT_DIR / "checkpoint.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        
        self.db = await aiosqlite.connect(str(path))
        self.checkpointer = AsyncSqliteSaver(self.db)
        await self.checkpointer.setup()
        # Сжать чекпоинты сразу: убирает раздувшийся checkpoint.sqlite (VACUUM).
        await self._prune_checkpoints(force_vacuum=True)
        
        self.graph = build_graph()
        self.graph.checkpointer = self.checkpointer
        
        # CHECK: есть ли уже файлы из папки исходников в RAG
        if not config.RAG_ENABLED:
            print("[RAG] Отключён (RAG_ENABLED=true — включить)")
            return True

        src = config.SOURCE_DIR
        if src.exists():
            stats = rag.get_stats()
            
            if stats['code_docs'] > 0:
                print(f"Indexing not required")
            else:
                print(f"[RAG] Empty. Indexing {config.SOURCE_DIR_NAME}/...")
                rag.index_directory(src, config.RAG_FILE_EXTENSIONS)
        else:
            print(f"[WARN] Directory {config.SOURCE_DIR_NAME}/ not found")
        
        return True
    
    async def process(self, user_input: str, reader: Optional["StdinReader"] = None) -> Optional[str]:
        """
        Один ход: стрим графа живёт в отдельной задаче, поэтому снимается в любой момент.

        Прерывание (Ctrl+Break, «stop»+Enter или Ctrl+C) убивает дочерние процессы, отменяет
        задачу, закрывает висящие tool_calls, печатает резюме и возвращает в диалог —
        сессия продолжается, а не завершается.
        """
        self.total_requests += 1
        start = time.time()

        # Тред = активный пункт (внутренний граф задачи). Смена/закрытие пункта → смена треда.
        before_item = (load_plan().get("item_id") or "")
        self.thread_id = f"item-{before_item}" if before_item else "main"
        cfg = {
            "configurable": {"thread_id": self.thread_id},
            "recursion_limit": config.RECURSION_LIMIT
        }

        logger.info(f"Turn started: thread_id={self.thread_id}, user_input={user_input[:100]!r}")
        log = TurnLog(start)
        interrupt.begin_turn()
        # Кэш повторов read_file живёт «за текущий ход» (см. file_tools._read_coverage):
        # без сброса на старте хода новый запрос наследует покрытие предыдущего,
        # и read_file ложно отказывает в чтении («уже прочитано») даже после правок файла.
        try:
            reset_read_cache()
        except Exception:
            pass
        task = asyncio.create_task(self._stream_turn(user_input, cfg, log))
        reason = await self._watch_turn(task, reader)

        result = None
        try:
            if reason:
                await self._abort_turn(task, cfg, log, reason)
            elif task.cancelled():
                await self._abort_turn(task, cfg, log, "отмена задачи")
            else:
                result = task.result()
        except Exception as e:
            print(f"\n[ERROR] {str(e)[:200]}", flush=True)
        finally:
            await self._retire_thread(before_item)
            interrupt.finish()
        return result

    async def _watch_turn(self, task, reader: Optional["StdinReader"]) -> str:
        """Ждёт хода и следит за прерыванием. Пустая строка — граф завершился сам."""
        while True:
            done, _ = await asyncio.wait({task}, timeout=config.INTERRUPT_POLL)
            if done:
                return ""
            if interrupt.quit_requested:
                return "Ctrl+C"
            if interrupt.break_requested:
                return "Ctrl+Break"
            if reader is not None and reader.stop_word():
                return config.INTERRUPT_COMMAND

    async def _abort_turn(self, task, cfg: dict, log: TurnLog, reason: str) -> None:
        """
        Снимает ход: процессы → задача → тред → резюме.

        Порядок важен: сначала kill_all(), чтобы поток исполнителя, зависший в
        communicate(), освободился ДО отмены задачи. Иначе отменённый ход оставляет живые
        npm/pytest, которые никто не дождётся — это и есть «агент подвисает на run_command».
        """
        interrupt.phase = "cleanup"
        log.reason = reason
        log.elapsed = time.time() - log.started
        try:
            # taskkill может тянуться секунды — не блокируем event loop
            log.killed = await asyncio.to_thread(processes.kill_all, f"ход прерван ({reason})")
        except Exception:
            pass
        if not task.done():
            task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        await self._repair_thread(cfg, log)
        say("\n" + "\n".join(log.summary(config.INTERRUPT_SUMMARY_CHARS)))
        metrics.record(False, CTX_INFO.get("tokens", 0), log.elapsed, log.tools_used,
                       ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT) if CTX_INFO else 0,
                       interrupted=True)
        logger.warning(f"Turn interrupted ({reason}) after {log.elapsed:.1f}s: "
                       f"actions={len(log.actions)}, killed={log.killed}")
        self._write_transcript(log, "interrupted")

    async def _repair_thread(self, cfg: dict, log: TurnLog) -> None:
        """
        Возвращает тред в валидное состояние после обрыва.

        Отмена приходит посреди узла tools: в чекпоинте уже лежит AIMessage с tool_calls,
        а результатов нет. Такой тред следующий запрос к OpenAI-совместимому API отбивает
        (на каждый tool_call обязан быть ответ), поэтому сироты получают отметку о
        прерывании, а следом — служебную реплику с резюме сделанного.
        """
        try:
            await self._close_orphan_calls(
                cfg,
                f"⚠️ Прервано пользователем ({log.reason}): результат не получен",
                HumanMessage(content=log.note()))
        except Exception as e:
            logger.warning(f"Thread repair after interrupt failed: {type(e).__name__}: {e}")

    async def _close_orphan_calls(self, cfg: dict, stub_text: str, note: HumanMessage) -> None:
        """Закрывает незавершённые assistant tool_calls и перезаписывает историю.

        Заглушки вставляются НЕПОСРЕДСТВЕННО после своего вызова
        (ctx.group_tool_results), а вся история пишется через маркер _MSG_REPLACE
        (замена списка, а не дописывание). Прежняя версия дописывала заглушки в
        КОНЕЦ состояния: формально «результат есть», но GigaChat требует смежности —
        разорванная смежность давала 422 на каждом следующем ходу, а реактивный
        ремонт видел «результат есть» и молчал.
        """
        try:
            if not hasattr(self.graph, "aupdate_state"):
                return
            state = await self.graph.aget_state(cfg)
            msgs = list((state.values or {}).get("messages", [])) if state else []
            fixed, changed = ctx.group_tool_results(msgs, stub_text=stub_text)
            if fixed == msgs and not note:
                return
            await self.graph.aupdate_state(
                cfg, {"messages": [_MSG_REPLACE, *fixed, note]},
                as_node="tools" if changed else "agent")
        except Exception as e:
            logger.warning(f"Orphan tool_calls close failed: {type(e).__name__}: {e}")

    async def _note_recursion_stop(self, cfg: dict) -> None:
        """
        Пометка в тред после graceful stop по RECURSION_LIMIT.

        Ход может оборваться на AIMessage с tool_calls до выполнения tools —
        незакрытый вызов потом даёт 422 от API, поэтому сироты закрываются
        заглушками, и следом кладётся служебная реплика с инструкцией продолжить.
        """
        try:
            await self._close_orphan_calls(
                cfg,
                f"⚠️ Ход остановлен (лимит шагов RECURSION_LIMIT={config.RECURSION_LIMIT}): "
                f"результат не получен",
                HumanMessage(content=(
                    f"[СИСТЕМА] Ход остановлен: достигнут лимит шагов "
                    f"(RECURSION_LIMIT={config.RECURSION_LIMIT}). "
                    f"Сделанное сохранено. Продолжай с незавершённого места, "
                    f"не повторяя выполненные шаги. Если задача большая — разбей её "
                    f"на меньшие части или увеличь RECURSION_LIMIT."
                )))
        except Exception as e:
            logger.warning(f"Recursion stop note failed: {type(e).__name__}: {e}")

    def _write_transcript(self, log: TurnLog, status: str) -> None:
        """
        Записать транскрипт хода в .mycoder/transcripts/<turn_id>.jsonl.

        Формат: JSONL (по одной JSON-строке на событие):
        - {"type": "human", "content": "..."}
        - {"type": "ai", "content": "...", "tool_calls": [...]}
        - {"type": "tool", "name": "...", "args": {...}, "result": "...", "duration_ms": 123}
        - {"type": "summary", "status": "completed|interrupted|stopped", "duration_s": 123.4}
        """
        if not config.TRANSCRIPT_ENABLED:
            return
        try:
            from datetime import datetime
            # config.DATA_DIR = env MYCODER_DIR или <рабочая>/.mycoder (см. config.py);
            # атрибута config.MYCODER_DIR не существует — прежний Path(config.MYCODER_DIR)
            # бросал AttributeError, и транскрипты молча не писались никогда.
            transcript_dir = config.DATA_DIR / "transcripts"
            transcript_dir.mkdir(parents=True, exist_ok=True)
            turn_id = f"{self.thread_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            transcript_path = transcript_dir / f"{turn_id}.jsonl"
            with open(transcript_path, "w", encoding="utf-8") as f:
                # Записываем действия (tool_calls и результаты)
                for action in log.actions:
                    f.write(json.dumps({
                        "type": "tool",
                        "name": action["name"],
                        "args": action["arg"],
                        "status": action["status"],
                        "note": action["note"],
                    }, ensure_ascii=False) + "\n")
                # Записываем итог
                f.write(json.dumps({
                    "type": "summary",
                    "status": status,
                    "duration_s": log.elapsed,
                    "steps": log.steps,
                    "tools": len(log.actions),
                    "killed": log.killed,
                }, ensure_ascii=False) + "\n")
            logger.debug(f"Transcript written: {transcript_path}")
        except Exception as e:
            logger.warning(f"Transcript write failed: {type(e).__name__}: {e}")

    async def _retire_thread(self, before_item: str) -> None:
        """Если пункт закрыт/сменён за этот ход — тред задачи удаляется вместе с историей."""
        try:
            after_item = (load_plan().get("item_id") or "")
            if before_item and before_item != after_item:
                await self._delete_thread(f"item-{before_item}")
        except Exception:
            pass

    async def _note_budget_stop(self, cfg: dict) -> None:
        """
        Пометка в тред после graceful stop по MAX_ACTIONS_PER_TURN.

        В отличие от RECURSION_LIMIT срабатывает по числу ВЫЗОВОВ инструментов,
        а не шагов графа: даже при большом/отключённом RECURSION_LIMIT ход не
        может длиться бесконечно (реальный инцидент: 541 вызов за 61 минуту).
        """
        try:
            await self._close_orphan_calls(
                cfg,
                f"⚠️ Ход остановлен (бюджет действий "
                f"MAX_ACTIONS_PER_TURN={config.MAX_ACTIONS_PER_TURN}): результат не получен",
                HumanMessage(content=(
                    f"[СИСТЕМА] Ход остановлен: достигнут бюджет действий "
                    f"(MAX_ACTIONS_PER_TURN={config.MAX_ACTIONS_PER_TURN} вызовов инструментов). "
                    f"Сделанное сохранено. Продолжай с незавершённого места, не повторяя "
                    f"выполненные шаги. Если задача большая — разбей её на меньшие части "
                    f"(пункт плана на 5–10 вызовов) или увеличь MAX_ACTIONS_PER_TURN."
                )))
        except Exception as e:
            logger.warning(f"Budget stop note failed: {type(e).__name__}: {e}")

    async def _stream_turn(self, user_input: str, cfg: dict, log: TurnLog) -> Optional[str]:
        """Стрим графа с печатью: [AI], [TOOL], индикатор окна. Прерывается отменой задачи."""
        full = ""
        shown_ids = set()  # уже напечатанные AIMessage (по id), чтобы не дублировать и не резать
        seen_calls = set()  # уже учтённые tool_call id (тот же вызов не должен попасть дважды)
        last_pct = None    # последний напечатанный процент заполнения окна
        turn_seq = CTX_INFO.get("seq", 0)  # статистика старше этой композиции — не из текущего хода
        emitted = False    # в этом ходе уже что-то выведено

        def _emit(text: str, blank: bool = True) -> None:
            """Печать блока: перед первым выводом хода пустая строка, blank добавляет её и далее."""
            nonlocal emitted
            lead = "\n" if not emitted else ("\n\n" if blank else "\n")
            print(lead + text, end="", flush=True)
            emitted = True

        def _show_fill(final: bool = False) -> None:
            """Служебная строка индикатора: свежий запрос и изменившийся процент."""
            nonlocal last_pct
            mode = config.CTX_INDICATOR
            if mode == "off" or (mode != "step" and not final):
                return
            if not CTX_INFO or CTX_INFO.get("seq", 0) <= turn_seq:
                return
            pct = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT)
            if pct == last_pct:
                return
            last_pct = pct
            _emit(f"   {ctx.describe_fill(CTX_INFO)}", blank=False)
        
        # Однократная починка истории треда: смежность tool-результатов.
        # Идемпотентно — после первого запуска ничего не меняет и не пишет.
        await self._normalize_history_once(cfg)

        try:
            async for chunk in self.graph.astream(
                {"messages": [HumanMessage(content=user_input)], "continues": 0, "loop_nudged": 0,
                 "loop_asked": 0, "loop_overrides": 0, "loop_key": ""},
                cfg, stream_mode="values"
            ):
                if "messages" not in chunk:
                    continue

                msg = chunk["messages"][-1]

                if isinstance(msg, AIMessage):
                    mid = getattr(msg, "id", None) or id(msg)
                    if mid not in shown_ids:
                        shown_ids.add(mid)
                        log.step()  # каждый новый ответ модели = 1 шаг (даже если только tool_calls)
                        logger.info(f"Step {log.steps}: model called, finish_reason={getattr(msg, 'response_metadata', {}).get('finish_reason', 'unknown')}, tool_calls={len(getattr(msg, 'tool_calls', []) or [])}")
                        if str(msg.content or "").strip():
                            _emit("[AI] " if not full else "", blank=True)
                            print(str(msg.content), end="", flush=True)
                            full += str(msg.content)
                            log.add_text(str(msg.content))
                            _show_fill()

                # Отдельно от текста: модель вполне может вернуть и пояснение, и вызовы
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    # Бюджет действий на ход: по числу вызовов, а не шагов графа.
                    # Проверяем ДО фиксации вызова и учитываем весь батч сразу —
                    # иначе пачка из нескольких tool_calls перескакивает лимит.
                    # Потолок = меньший из MAX_ACTIONS_PER_TURN и ACTIONS_HARD_LIMIT:
                    # жёсткий предел действует даже при отключённом/задранном в .env
                    # бюджете (реальный инцидент: 541 вызов за час).
                    limits = [n for n in (config.MAX_ACTIONS_PER_TURN,
                                          config.ACTIONS_HARD_LIMIT) if n]
                    action_limit = min(limits) if limits else 0
                    for tc in msg.tool_calls:
                        name = tc.get('name', '')
                        if not name or tc.get('id') in seen_calls:
                            continue
                        seen_calls.add(tc.get('id'))
                        if action_limit and len(log.actions) >= action_limit:
                            raise _ActionBudgetExceeded(len(log.actions))
                        log.call(tc)
                        logger.info(f"Tool call: {name} {tc.get('args', {})}")
                        _emit(f"[TOOL] {name}...", blank=False)
                        # Индикатор не вклинивается между вызовом и его результатом

                if isinstance(msg, ToolMessage):
                    log.close(msg)
                    status = _tool_status(msg.content)
                    name = getattr(msg, 'name', 'unknown')
                    size = len(str(msg.content))
                    if status == "ERROR":
                        # Для ошибки — сам текст причины (sandbox-отказ, права, «не найден»),
                        # иначе в логе видно только длину и непонятно, что не так.
                        logger.info(f"Tool result: {name} -> ERROR ({size} chars): "
                                    f"{_result_preview(msg.content, 500)}")
                    else:
                        logger.info(f"Tool result: {name} -> {status} ({size} chars): "
                                    f"{_result_preview(msg.content, 120)}")
                    print(" [OK]" if status != "ERROR" else " [V]", end="", flush=True)
                    _show_fill()
            
            if full:
                _emit(f"   [TIME] {time.time()-log.started:.1f}s", blank=False)
            else:
                # Не молчим: ход завершился без текста (обрыв/пустой ответ после лимита продолжений)
                _emit("[WARN] Модель не вернула текстовый результат. "
                      "Уточните запрос или разбейте задачу на части.", blank=False)

            fill = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT) if CTX_INFO else 0
            _show_fill(final=True)
            metrics.record(bool(full), CTX_INFO.get("tokens", 0), time.time()-log.started,
                           log.tools_used, fill)
            log.elapsed = time.time() - log.started
            logger.info(f"Turn completed: steps={log.steps}, tools={len(log.actions)}, duration={log.elapsed:.1f}s, tokens={CTX_INFO.get('tokens', 0):,}")
            self._write_transcript(log, "completed")
            await self._compact_state_messages(cfg)
            await self._prune_checkpoints()
            return full

        except GraphRecursionError:
            # Достигнут RECURSION_LIMIT: graceful stop — резюме + пометка в тред,
            # а не [ERROR]. Модель не получила объяснения, почему остановилась,
            # поэтому пишем в тред инструкцию продолжить с незавершённого места.
            log.reason = f"лимит шагов (RECURSION_LIMIT={config.RECURSION_LIMIT})"
            log.elapsed = time.time() - log.started
            _emit("\n" + "\n".join(log.summary(config.INTERRUPT_SUMMARY_CHARS)), blank=True)
            await self._compact_state_messages(cfg)
            await self._note_recursion_stop(cfg)
            fill = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT) if CTX_INFO else 0
            _show_fill(final=True)
            metrics.record(False, CTX_INFO.get("tokens", 0), log.elapsed,
                           log.tools_used, fill, interrupted=True)
            logger.warning(f"Turn stopped by recursion limit after {log.elapsed:.1f}s: "
                           f"actions={len(log.actions)}")
            self._write_transcript(log, "stopped")
            return None

        except _ActionBudgetExceeded as exc:
            # Бюджет действий хода исчерпан: graceful stop с резюме и пометкой в тред.
            log.reason = f"бюджет действий (MAX_ACTIONS_PER_TURN={config.MAX_ACTIONS_PER_TURN})"
            log.elapsed = time.time() - log.started
            _emit("\n" + "\n".join(log.summary(config.INTERRUPT_SUMMARY_CHARS)), blank=True)
            await self._compact_state_messages(cfg)
            await self._note_budget_stop(cfg)
            fill = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT) if CTX_INFO else 0
            _show_fill(final=True)
            metrics.record(False, CTX_INFO.get("tokens", 0), log.elapsed,
                           log.tools_used, fill, interrupted=True)
            logger.warning(f"Turn stopped by action budget after {log.elapsed:.1f}s: "
                           f"actions={exc.count}, limit={config.MAX_ACTIONS_PER_TURN}")
            self._write_transcript(log, "stopped")
            return None

        except Exception as e:
            if ctx.is_context_error(e):
                print("\n[WARN] Контекст переполнен — сжимаю окно текущего треда...")
                await self._clean()
            else:
                print(f"\n[ERROR] {str(e)[:200]}")
            return None

    async def _delete_thread(self, thread_id: str):
        """Удаляет чекпоинты треда (историю внутреннего графа закрытого пункта)."""
        if not self.db:
            return
        for table in ("writes", "checkpoints"):
            try:
                await self.db.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
            except Exception:
                pass
        try:
            await self.db.commit()
        except Exception:
            pass

    async def _prune_checkpoints(self, force_vacuum: bool = False) -> None:
        """Удаляет старые чекпоинты тредов (оставляет последние CHECKPOINT_KEEP на
        тред) и при force_vacuum / раз в CHECKPOINT_VACUUM_EVERY чисток делает
        VACUUM, чтобы checkpoint.sqlite физически уменьшался, а не копил удалённые
        строки. Никогда не роняет ход: любая ошибка схемы/БД молча пропускается."""
        if not self.db:
            return
        try:
            keep = max(1, int(config.CHECKPOINT_KEEP))
            cur = await self.db.execute("SELECT DISTINCT thread_id FROM checkpoints")
            threads = await cur.fetchall()
            for (thread_id,) in threads:
                cur = await self.db.execute(
                    "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY created_at DESC LIMIT ?",
                    (thread_id, keep))
                keep_rows = await cur.fetchall()
                keep_ids = [r[0] for r in keep_rows]
                if not keep_ids:
                    continue
                ph = ",".join("?" for _ in keep_ids)
                await self.db.execute(
                    f"DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_id NOT IN ({ph})",
                    (thread_id, *keep_ids))
                await self.db.execute(
                    f"DELETE FROM writes WHERE thread_id = ? AND checkpoint_id NOT IN ({ph})",
                    (thread_id, *keep_ids))
            await self.db.commit()
        except Exception:
            try:
                await self.db.commit()
            except Exception:
                pass
            return
        self._prune_count += 1
        do_vacuum = force_vacuum or (int(config.CHECKPOINT_VACUUM_EVERY) > 0
                                 and self._prune_count % int(config.CHECKPOINT_VACUUM_EVERY) == 0)
        if do_vacuum:
            try:
                await self.db.execute("VACUUM")
            except Exception:
                pass

    async def reconnect_mcp(self) -> str:
        """
        Переподключает MCP и пересобирает граф без потери треда (команда `mcp retry`).

        Набор инструментов фиксируется дважды: в ToolNode при сборке графа и в
        bind_tools модели. Поэтому после переподключения нужны и новый `model`
        (его делает refresh_mcp_tools), и новый граф. Чекпоинты и thread_id не
        трогаются — история диалога сохраняется.

        Вызывать только МЕЖДУ ходами: пересборка графа во время выполнения
        сломала бы текущий прогон.
        """
        from ..tools.mcp_tools import close_sessions
        try:
            await close_sessions()
        except Exception as e:
            logger.warning(f"MCP reconnect: ошибка закрытия сессий: {type(e).__name__}: {e}")
        report = refresh_mcp_tools()
        self.graph = build_graph()
        self.graph.checkpointer = self.checkpointer
        logger.info("MCP reconnect: " + report.replace("\n", "; "))
        return report

    async def _drop_all_threads(self) -> int:
        """Удаляет историю диалога ВСЕХ тредов (main и item-*) и возвращает число чекпоинтов."""
        if not self.db:
            return 0
        deleted = 0
        for table in ("writes", "checkpoints"):
            try:
                cursor = await self.db.execute(f"DELETE FROM {table}")
                if table == "checkpoints" and cursor.rowcount and cursor.rowcount > 0:
                    deleted = cursor.rowcount
            except Exception:
                pass
        try:
            await self.db.commit()
        except Exception:
            pass
        return deleted

    async def reset_all(self) -> str:
        """
        Полная очистка состояния агента (команда CLI `reset`).

        Чистит ВСЕ слои, которые влияют на следующий ход: историю диалога всех
        тредов, RAG-память и индекс кода, файлы состояния/плана, кэши процесса,
        логи, транскрипты и кэши песочницы. .env и prompts/ не трогает никогда.

        Возвращает человекочитаемый отчёт: что удалено, что пропущено и почему
        (пропуск активного лога — норма: его держит открытым FileHandler).
        """
        from ..tools import file_tools
        from ..utils import reset as reset_utils

        report: List[str] = []

        # 1. История диалога. Тред вычисляется от плана, поэтому сносим все:
        #    иначе после очистки остались бы «висящие» item-* с прежним контекстом.
        try:
            removed = await self._drop_all_threads()
            report.append(f"чекпоинты: удалено {removed} (все треды)")
        except Exception as e:
            report.append(f"чекпоинты: ошибка {type(e).__name__}")

        # 2. RAG: память диалога и индекс кода — через API Chroma, если база открыта,
        #    иначе удалением каталога (процесс его не держит).
        try:
            mem = rag.clear_memory()
            report.append("RAG-память: " + ("каталог удалён" if mem < 0 else f"очищено {mem} записей"))
        except Exception as e:
            report.append(f"RAG-память: ошибка {type(e).__name__}")
        try:
            code = rag.clear_code()
            report.append("индекс кода: " + ("каталог удалён" if code < 0 else f"очищено {code} чанков"))
        except Exception as e:
            report.append(f"индекс кода: ошибка {type(e).__name__}")

        # 3. Кэши процесса: статистика окна, калибровка бюджета, кэш повторных чтений.
        CTX_INFO.clear()
        global BUDGET_FACTOR
        BUDGET_FACTOR = 1.0
        try:
            file_tools.reset_read_cache()
            report.append("кэши процесса: сброшены")
        except Exception:
            report.append("кэши процесса: ошибка")

        # 4. Состояние проекта и план — они подставляются в каждый запрос.
        try:
            files = reset_utils.reset_project_state()
            report.append("состояние/план: удалено " + (", ".join(files) if files else "—"))
        except Exception as e:
            report.append(f"состояние/план: ошибка {type(e).__name__}")

        # 5. Логи. Активный файл агента сегодняшней даты занят FileHandler —
        #    на Windows его не удалить, поэтому пропускаем осознанно.
        try:
            live_log = f"agent_{datetime.now():%Y%m%d}.log"
            gone = reset_utils.clear_dir(config.LOGS_DIR, keep=[live_log])
            report.append(f"логи: удалено {len(gone)}, активный {live_log} оставлен")
        except Exception as e:
            report.append(f"логи: ошибка {type(e).__name__}")

        # 6. Транскрипты ходов.
        try:
            gone = reset_utils.clear_dir(reset_utils.transcripts_dir())
            report.append(f"транскрипты: удалено {len(gone)}")
        except Exception as e:
            report.append(f"транскрипты: ошибка {type(e).__name__}")

        # 7. Кэши и tmp дочерних процессов (pip/npm/xdg/home).
        try:
            gone = sum(len(reset_utils.clear_dir(d)) for d in reset_utils.sandbox_dirs())
            report.append(f"песочница: очищено {gone} записей")
        except Exception as e:
            report.append(f"песочница: ошибка {type(e).__name__}")

        logger.info("Reset: " + "; ".join(report))
        return "\n".join("  " + line for line in report)

    async def _normalize_history_once(self, cfg: dict) -> None:
        """Однократная починка истории треда: смежность tool-результатов.

        GigaChat требует, чтобы результат стоял НЕПОСРЕДСТВЕННО после своего
        вызова; прерванные ходы и заглушки, дописанные в конец состояния,
        оставляли «ответ» через десятки сообщений после вызова — API отвечал
        422 на каждом ходу, а реактивный ремонт видел «результат есть» и молчал.
        Здесь история перестраивается (ctx.group_tool_results) и пишется через
        _MSG_REPLACE; дальше функция — no-op (идемпотентно): уже смежная история
        не меняется, записи в чекпоинт не происходит.
        """
        try:
            if not hasattr(self.graph, "aupdate_state"):
                return
            state = await self.graph.aget_state(cfg)
            msgs = list((state.values or {}).get("messages", [])) if state else []
            if not msgs:
                return
            fixed, changed = ctx.group_tool_results(msgs)
            if fixed == msgs:
                return
            await self.graph.aupdate_state(cfg, {"messages": [_MSG_REPLACE, *fixed]})
            logger.info(f"History normalized: смежность восстановлена "
                        f"({changed} tool-результат(ов) перенесено/закрыто/убрано)")
        except Exception as e:
            logger.warning(f"History normalization failed: {type(e).__name__}: {e}")

    async def _compact_state_messages(self, cfg: dict) -> None:
        """Сжимает state.messages треда до fit_window и пишет обратно через
        маркер _MSG_REPLACE (замена списка, а не дописывание), чтобы чекпоинт
        не копил всю историю. Молча пропускает при любой ошибке/фейковом графе
        и при выключенном PERSIST_COMPACTED_WINDOW."""
        if not config.PERSIST_COMPACTED_WINDOW:
            return
        try:
            if not hasattr(self.graph, "aupdate_state"):
                return
            state = await self.graph.aget_state(cfg)
            if not (state and state.values):
                return
            msgs = list(state.values.get("messages", []))
            if not msgs:
                return
            # Ниже порога COMPACT_START_PERCENT состояние НЕ трогаем: иначе
            # модель теряет прочитанное и перечитывает те же файлы (окно скачет
            # 0–3%). Компактим персистед-состояние только когда окно упёрлось в
            # порог от ёмкости — той же ступенью, что живое окно в call_model.
            # max_count = config._keep_last_messages (как у живого окна), а не 6:
            # жёсткий срез до 6 сообщений на каждом ходе голодал контекст.
            capacity = ctx.capacity_for(0)
            calibrated = ctx.count_tokens(msgs)
            if calibrated <= capacity * max(0.0, min(1.0, config.COMPACT_START_PERCENT / 100.0)):
                return
            kept, _ = ctx.fit_window(msgs, ctx.budget_for(0), config._keep_last_messages,
                                     capacity=capacity)
            if kept == msgs:
                return
            await self.graph.aupdate_state(cfg, {"messages": [_MSG_REPLACE, *kept]})
        except Exception as e:
            logger.warning(f"Context compact failed: {type(e).__name__}: {e}")

    async def _clean(self):
        """Сжимает окно текущего треда (state.messages) и чистит старые чекпоинты."""
        try:
            cfg = {"configurable": {"thread_id": self.thread_id}}
            await self._compact_state_messages(cfg)
            await self._prune_checkpoints()
        except Exception as e:
            logger.warning(f"Context clean failed: {type(e).__name__}: {e}")
    
    def get_stats(self):
        s = metrics.stats()
        r = rag.get_stats()
        return {**s, "uptime": str(datetime.now() - self.start_time), **r}
    
    async def close(self):
        """Сначала снимаем дочерние процессы: иначе сироты переживают выход из сессии."""
        try:
            await asyncio.to_thread(processes.kill_all, "завершение сессии")
        except Exception:
            pass
        # MCP-сессии живут в этом же event loop — закрываем их до его остановки.
        try:
            from ..tools.mcp_tools import close_sessions, set_cancel_probe
            await close_sessions()
            # Модуль не должен держать ссылку на контроллер прерываний после закрытия.
            set_cancel_probe(None)
        except Exception:
            pass
        metrics.save()
        await self._prune_checkpoints(force_vacuum=True)
        if self.db:
            try:
                await self.db.close()
            except Exception:
                pass
        executor.shutdown(wait=False, cancel_futures=True)

# ===== СИГНАЛЫ =====
interrupt = InterruptController()


def _install_signal_handlers() -> None:
    """
    Ctrl+Break — прервать текущий ход, Ctrl+C (SIGTERM) — выйти из сессии.

    Обработчик только ставит флаги: на Windows он выполняется в отдельном потоке консоли,
    и обращаться отсюда к event loop нельзя — watchdog внутри хода заметит флаг за
    INTERRUPT_POLL секунд. SIGBREAK есть только на Windows; там, где терминал не передаёт
    Ctrl+Break, резервный способ — набрать INTERRUPT_COMMAND и Enter прямо во время хода.
    """
    handlers = {signal.SIGINT: interrupt.on_quit, signal.SIGTERM: interrupt.on_quit}
    break_sig = getattr(signal, "SIGBREAK", None)
    if break_sig is not None:
        handlers[break_sig] = interrupt.on_break
    for sig, fn in handlers.items():
        try:
            signal.signal(sig, fn)
        except (ValueError, OSError, RuntimeError) as e:
            logger.warning(f"Signal handler {sig} not installed: {e}")

def _prompt_text() -> str:
    """Промпт ввода: пустая строка отделяет [YOU] от вывода агента."""
    if config.CTX_INDICATOR != "off" and CTX_INFO:
        pct = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT)
        return "\n\n[YOU {}%] ".format(pct)
    return "\n\n[YOU] "


# ===== ЗАПУСК =====
async def main():
    _install_signal_handlers()

    print("Starting agent...")

    os.system('clear' if os.name != 'nt' else 'cls')
    print("=" * 60)
    print("[AI] AI AGENT WITH RAG MEMORY" if config.RAG_ENABLED else "[AI] AI AGENT")
    print("=" * 60)
    if config.RAG_ENABLED:
        stats = rag.get_stats()
        print(f"[DOC] Code: {stats['code_docs']} docs | [HIST] History: {stats['memory_docs']} entries")
    print(f"[MODEL] {config.MODEL_NAME}")
    print(f"[CFG] .env: {_env_summary()} | rag={'on' if config.RAG_ENABLED else 'off'}"
          f" | repo_map={'on' if config.REPO_MAP_ENABLED else 'off'}"
          f" | tools={len(tools)}")
    print(f"[SANDBOX] {sandbox.startup_notice()}")
    broad = sandbox.too_broad()
    if broad and config.SANDBOX_MODE != "off" and not config.ALLOW_BROAD_WORK_DIR:
        print("=" * 60)
        print(f"[STOP] {broad}: в такой папке песочница ничего не ограничивает.")
        print("       Запусти агента из папки проекта или согласуй явно:")
        print("       ALLOW_BROAD_WORK_DIR=true (или SANDBOX_MODE=off).")
        return 1
    print("=" * 60)

    agent = ModernAgent()

    if not await agent.initialize():
        return 1

    reader = StdinReader(asyncio.get_running_loop())
    agent.reader = reader

    print("[READY] Commands: exit | stats | reindex | mcp | reset | help")
    print("        Ctrl+Break — прервать ход: процессы убиты, резюме, возврат в диалог")
    print("        Ctrl+C — выход из сессии")
    print(f"        Если Break не доходит: наберите «{config.INTERRUPT_COMMAND}» и Enter во время хода")
    print("-" * 60)

    while True:
        print(_prompt_text(), end="", flush=True)
        try:
            user_input = await reader.readline()
        except (KeyboardInterrupt, EOFError):
            user_input = None

        if user_input is None:
            # Ctrl+C или закрытие stdin: выхода сам по себе не было — выходим корректно
            print("\n[EXIT] Выход", flush=True)
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ["exit", "quit"]:
            break
        elif cmd == "stats":
            s = agent.get_stats()
            rag_note = (f"[DOC] Code: {s['code_docs']} | [HIST] Hist: {s['memory_docs']}"
                        if config.RAG_ENABLED else "RAG: выкл")
            print(f"\n[STATS] Requests: {s['requests']} (прервано: {s['interrupted']}) | "
                  f"{rag_note} | окно: пик {s['max_fill']}")
            continue
        elif cmd == "reindex":
            if not config.RAG_ENABLED:
                print("\n[RAG] Отключён (RAG_ENABLED=true — включить)")
            else:
                print("\n[RAG] Переиндексация...")
                rag.index_directory(config.SOURCE_DIR, config.RAG_FILE_EXTENSIONS, force=True)
            continue
        elif cmd == "mcp" or cmd.startswith("mcp "):
            from ..tools import mcp_tools as mcp_mod
            arg = cmd[3:].strip()
            if arg in ("retry", "reconnect", "reload"):
                print("\n[MCP] Переподключение и пересборка графа (тред сохраняется)...")
                report = await agent.reconnect_mcp()
                print(report)
                live = sum(1 for t in tools if str(getattr(t, "name", "")).startswith("mcp_"))
                print(f"[MCP] Готово, инструментов в наборе: {live}")
                if live == 0:
                    print("[MCP] Ни один сервер не подключён — команды `mcp` покажет причину")
                continue
            if arg:
                print("\n[MCP] Неизвестный аргумент. Используйте: mcp | mcp retry")
                continue
            status = mcp_mod.get_status()
            if not status["enabled"]:
                print("\n[MCP] Выключен (MCP_ENABLED=false в .env) — инструментов mcp_* нет")
                continue
            live = sum(1 for t in tools if str(getattr(t, "name", "")).startswith("mcp_"))
            print(f"\n[MCP] Включён, серверов: {len(status['servers'])} | "
                  f"инструментов mcp_* в наборе: {live}")
            for srv in status["servers"]:
                print(f"      {srv['name']}  {srv['url']}")
                print(f"        статус: {srv['status']} | сессия: {srv['session']}")
            if live == 0:
                print("      Переподключить: mcp retry")
            continue
        elif (reset_cmd := reset_parse(user_input))[0]:
            if not reset_cmd[1]:
                # Очистка необратима: сначала показываем, что именно пропадёт.
                print("\n[RESET] Будет удалено:")
                print("        - история диалога (все треды в checkpoints)")
                print("        - RAG-память диалога и индекс кода (chroma_db/*)")
                print("        - PROJECT_STATE.md и active_plan.json")
                print("        - логи (кроме активного), транскрипты, кэши песочницы")
                print("        Сохраняются: .env и prompts/")
                print("        Подтвердить: reset yes")
                continue
            print("\n[RESET] Очистка...")
            report = await agent.reset_all()
            print(report)
            print("[RESET] Готово — следующий ход начнётся с чистого контекста")
            continue
        elif cmd == "help":
            print("\n[HELP] exit | stats | reindex | mcp | reset | help")
            print("       mcp — состояние MCP-серверов и число инструментов mcp_* в наборе")
            print("       mcp retry — переподключить MCP и пересобрать граф (диалог сохраняется)")
            print("       reset — полная очистка: история диалога, RAG-память и индекс,")
            print("               PROJECT_STATE.md, план, логи, транскрипты, кэши песочницы.")
            print("               Требует подтверждения «reset yes»; .env и prompts/ не трогает.")
            print("       Ctrl+Break — прервать ход (резюме и возврат в диалог), Ctrl+C — выход")
            print(f"       Во время хода можно напечатать «{config.INTERRUPT_COMMAND}» + Enter — то же прерывание")
            print(f"       Песочница: {sandbox.startup_notice()}")
            if not config.RAG_ENABLED:
                print("       RAG выключен: поиск по коду и истории недоступен (RAG_ENABLED=true)")
            continue

        await agent.process(user_input, reader)

        if interrupt.quit_requested:
            print("\n[EXIT] Выход", flush=True)
            break

    interrupt.finish()
    await agent.close()
    print("\n[DONE] Completed", flush=True)

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
