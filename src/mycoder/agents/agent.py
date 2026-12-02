"""
AI АГЕНТ С RAG-ПАМЯТЬЮ
Единое ChromaDB для кода и истории
"""
import os
import sys
import asyncio
import time
import signal
from typing import Annotated, List, TypedDict, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages, RemoveMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode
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

from ..tools.file_tools import (
    list_dir, read_file, write_file, create_dir,
    file_exists, dir_exists, delete_dir, delete_file, pwd,
    edit_file, append_file
)
from ..tools.build_tools import npm_install, npm_build, run_command
from ..tools.state_tools import (
    init_project_state, read_project_state, get_roadmap_item,
    update_state_section, set_item_status, start_item, complete_plan_step, close_item,
)
from ..utils.project_state import ProjectState, load_plan, plan_to_context_block

import logging
config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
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
tools = [
    # Файлы
    list_dir, read_file, write_file, edit_file, append_file, create_dir,
    file_exists, dir_exists, delete_dir, delete_file,
    # Сборка и команды
    npm_install, npm_build, run_command,
    # Навигация
    pwd,
    # RAG-память
    search_memory,
    get_decisions,
    search_codebase,
    # Состояние проекта и план задачи (контекст-ядро)
    init_project_state, read_project_state, get_roadmap_item,
    update_state_section, set_item_status,
    start_item, complete_plan_step, close_item,
]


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

    # Уровень 2: план текущей задачи — только пока есть активная задача.
    plan_block = plan_to_context_block()
    if plan_block:
        blocks.append("=== " + plan_block + " ===\n"
                      "Отмечай шаги complete_plan_step; когда план пуст — закрой пункт close_item.")

    return "\n\n".join(blocks)

# ===== МОДЕЛЬ =====
model = init_chat_model(
    model=config.MODEL_NAME,
    base_url=config.MODEL_URL,
    api_key=config.API_KEY or "not-needed",
    model_provider='openai',
    temperature=config.TEMPERATURE,
    timeout=config.TIMEOUT,
    max_tokens=config.MAX_TOKENS,
).bind_tools(tools)

# ===== ThreadPool =====
executor = ThreadPoolExecutor(max_workers=2)

# ===== СОСТОЯНИЕ =====
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    continues: int  # сколько авто-продолжений сделано в текущем ходе

# ===== УЗЛЫ ГРАФА =====

def _is_ok(content) -> bool:
    """Признак успешного результата: инструменты помечают его символом ✅"""
    return '✅' in str(content)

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


def _compose_window(messages: list, system_msg: SystemMessage, budget: int,
                    system_tokens: int = 0) -> list:
    """
    Собирает запрос модели: системный блок + окно диалога, вписанное в budget токенов.
    Структура диалога сохраняется: окно не начинается с ToolMessage без своей пары,
    последний запрос пользователя остаётся в контексте всегда.
    """
    window, stats = ctx.fit_window(messages, budget, config.KEEP_LAST_MESSAGES, tools)
    stats["budget"] = budget
    stats["system"] = system_tokens
    stats["limit"] = config.MAX_CONTEXT
    # Номер композиции: по нему вывод отличает свежую статистику от прошлого хода
    seq = CTX_INFO.get("seq", 0) + 1
    CTX_INFO.clear()
    CTX_INFO.update(stats)
    CTX_INFO["seq"] = seq
    return [system_msg] + window

async def call_model(state: AgentState) -> dict:
    """Вызов модели: системный блок + окно диалога, вписанное в бюджет контекста"""
    messages = list(state["messages"])

    system_msg = SystemMessage(content=_build_system_context())
    system_tokens = ctx.count_tokens([system_msg])
    budget = ctx.budget_for(system_tokens)
    minimal = _compose_window(messages, system_msg, budget, system_tokens)

    logger.info(f"Context: {len(messages)}->{CTX_INFO['kept']} messages, "
                f"{CTX_INFO['tokens']:,}/{budget:,} tokens (system {system_tokens:,}), "
                f"compacted {CTX_INFO.get('compacted', 0)}")
    
    # Сохраняем ВАЖНЫЕ сообщения в RAG (решения, код)
    for msg in messages[-5:]:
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
            minimal = _compose_window(messages, system_msg, int(budget * factor), system_tokens)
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
                budget = ctx.budget_for(system_tokens)
            logger.warning(f"Context overflow (factor {factor}): {type(e).__name__}: {str(e)[:200]}")
    if response is None:
        logger.error(f"Model call failed: {type(last_error).__name__}: {last_error}", exc_info=True)
        return {"messages": [AIMessage(content=f"ERROR: {type(last_error).__name__}: {str(last_error)[:300]}")]}

    # Фактический размер запроса из ответа API точнее нашей оценки — дальше показываем его
    usage = getattr(response, "usage_metadata", None) or {}
    if usage.get("input_tokens"):
        CTX_INFO["real"] = int(usage["input_tokens"])
        logger.info(f"Context fill: {ctx.describe_fill(CTX_INFO)}")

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

    return {"messages": [response]}

async def _invoke_model(messages: list):
    """Повторные попытки"""
    for attempt in range(3):
        try:
            return await model.ainvoke(messages)
        except (httpx.RemoteProtocolError, ConnectionError, asyncio.TimeoutError) as e:
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)
            else:
                raise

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

# ===== АГЕНТ =====
class ModernAgent:
    def __init__(self):
        self.graph = None
        self.checkpointer = None
        self.db = None
        self.thread_id = "main"
        self.total_requests = 0
        self.start_time = datetime.now()
        self._shutting_down = False
    
    async def initialize(self):
        path = config.CHECKPOINT_DIR / "checkpoint.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        
        self.db = await aiosqlite.connect(str(path))
        self.checkpointer = AsyncSqliteSaver(self.db)
        await self.checkpointer.setup()
        
        self.graph = build_graph()
        self.graph.checkpointer = self.checkpointer
        
        # CHECK: есть ли уже файлы из папки исходников в RAG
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
    
    async def process(self, user_input: str) -> Optional[str]:
        if self._shutting_down:
            return None
        
        self.total_requests += 1
        start = time.time()

        # Тред = активный пункт (внутренний граф задачи). Смена/закрытие пункта → смена треда.
        before_item = (load_plan().get("item_id") or "")
        self.thread_id = f"item-{before_item}" if before_item else "main"

        cfg = {
            "configurable": {"thread_id": self.thread_id},
            "recursion_limit": config.RECURSION_LIMIT
        }
        
        full = ""
        tools_used = []
        shown_ids = set()  # уже напечатанные AIMessage (по id), чтобы не дублировать и не резать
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
        
        try:
            async for chunk in self.graph.astream(
                {"messages": [HumanMessage(content=user_input)], "continues": 0},
                cfg, stream_mode="values"
            ):
                if self._shutting_down:
                    break
                
                if "messages" not in chunk:
                    continue
                
                msg = chunk["messages"][-1]
                

                if isinstance(msg, AIMessage) and str(msg.content or "").strip():
                    mid = getattr(msg, "id", None) or id(msg)
                    if mid not in shown_ids:
                        shown_ids.add(mid)
                        _emit("[AI] " if not full else "", blank=True)
                        print(str(msg.content), end="", flush=True)
                        full += str(msg.content)
                        _show_fill()
                
                elif hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tc in msg.tool_calls:
                        name = tc.get('name', '')
                        if name:
                            tools_used.append(name)
                            _emit(f"[TOOL] {name}...", blank=False)
                        # Индикатор не вклинивается между вызовом и его результатом
                
                elif isinstance(msg, ToolMessage):
                    c = str(msg.content)[:50]
                    print(" [OK]" if _is_ok(c) else " [V]", end="", flush=True)
                    _show_fill()
            
            if full:
                _emit(f"   [TIME] {time.time()-start:.1f}s", blank=False)
            else:
                # Не молчим: ход завершился без текста (обрыв/пустой ответ после лимита продолжений)
                _emit("[WARN] Модель не вернула текстовый результат. "
                      "Уточните запрос или разбейте задачу на части.", blank=False)
            
            fill = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT) if CTX_INFO else 0
            _show_fill(final=True)
            metrics.record(bool(full), CTX_INFO.get("tokens", 0), time.time()-start, tools_used, fill)
            return full
            
        except Exception as e:
            if ctx.is_context_error(e):
                print("\n[WARN] Контекст переполнен — сжимаю окно текущего треда...")
                await self._clean()
            else:
                print(f"\n[ERROR] {str(e)[:200]}")
            return None
        finally:
            # Ребро возврата: если пункт закрыт/сменён за этот ход — удаляем тред задачи целиком
            # (вместе с историей). Состояние и план не затрагиваются (план чистит close_item).
            try:
                after_item = (load_plan().get("item_id") or "")
                if before_item and before_item != after_item:
                    await self._delete_thread(f"item-{before_item}")
            except Exception:
                pass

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

    async def _clean(self):
        """Сжимает только окно текущего треда; состояние проекта и план не трогает."""
        try:
            cfg = {"configurable": {"thread_id": self.thread_id}}
            state = await self.graph.aget_state(cfg)
            if not (state and state.values):
                return
            msgs = state.values.get("messages", [])
            keep, _ = ctx.fit_window(msgs, ctx.budget_for(0), 6)
            keep_ids = {getattr(m, "id", None) for m in keep}
            to_remove = [RemoveMessage(id=m.id) for m in msgs
                         if getattr(m, "id", None) and m.id not in keep_ids]
            if to_remove:
                await self.graph.aupdate_state(cfg, {"messages": to_remove})
        except Exception as e:
            logger.warning(f"Context clean failed: {type(e).__name__}: {e}")
    
    def get_stats(self):
        s = metrics.stats()
        r = rag.get_stats()
        return {**s, "uptime": str(datetime.now() - self.start_time), **r}
    
    async def close(self):
        metrics.save()
        if self.db:
            await self.db.close()
        executor.shutdown(wait=True)

# ===== СИГНАЛЫ =====
_shutdown = False
_agent = None

def handler(sig, frame):
    global _shutdown
    _shutdown = True
    if _agent:
        _agent._shutting_down = True

signal.signal(signal.SIGINT, handler)
signal.signal(signal.SIGTERM, handler)

# ===== ЗАПУСК =====
async def main():
    global _agent, _shutdown

    print("Starting agent...")

    os.system('clear' if os.name != 'nt' else 'cls')
    stats = rag.get_stats()
    print("=" * 60)
    print("[AI] AI AGENT WITH RAG MEMORY")
    print("=" * 60)
    print(f"[DOC] Code: {stats['code_docs']} docs | [HIST] History: {stats['memory_docs']} entries")
    print(f"[MODEL] {config.MODEL_NAME}")
    print(f"[CFG] .env: {_env_summary()}")
    print("=" * 60)
    
    agent = ModernAgent()
    _agent = agent
    
    if not await agent.initialize():
        return 1
    
    print("[READY] Ready. Commands: exit | stats | reindex | help")
    print("-" * 60)
    
    while not _shutdown:
        try:
            prompt = "\n[YOU] "
            if config.CTX_INDICATOR != "off" and CTX_INFO:
                pct = ctx.fill_percent(ctx.request_tokens(CTX_INFO), config.MAX_CONTEXT)
                prompt = f"\n[YOU {pct}%] "
            user_input = await asyncio.get_event_loop().run_in_executor(
                None, lambda: input(prompt).strip()
            )
            
            if not user_input:
                continue
            
            cmd = user_input.lower()
            
            if cmd in ["exit", "quit"]:
                break
            elif cmd == "stats":
                s = agent.get_stats()
                print(f"\n[STATS] Requests: {s['requests']} | [DOC] Code: {s['code_docs']} | [HIST] Hist: {s['memory_docs']} | окно: пик {s['max_fill']}")
                continue
            elif cmd == "reindex":
                print("\n[RAG] Переиндексация...")
                rag.index_directory(config.SOURCE_DIR, config.RAG_FILE_EXTENSIONS, force=True)
                continue
            elif cmd == "help":
                print("\n[HELP] exit | stats | reindex | help")
                continue
            
            await agent.process(user_input)
            
        except KeyboardInterrupt:
            break
        except EOFError:
            break
    
    await agent.close()
    print("[DONE] Completed")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
