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
from langchain_core.messages.utils import count_tokens_approximately

import aiosqlite
import httpx

from ..config import config
from ..stores.rag_store import get_rag_store

rag = get_rag_store()

from ..utils.metrics import metrics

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

def _select_context(messages: list, keep: int) -> list:
    """
    Берёт последние `keep` сообщений, сохраняя корректную структуру диалога:
    - не начинает с ToolMessage без предшествующего AIMessage с tool_calls
      (иначе API вернёт ошибку 400);
    - всегда включает последний запрос пользователя, даже если он вышел за окно.
    """
    if len(messages) <= keep:
        return messages
    
    tail = messages[-keep:]
    
    # Убираем "осиротевшие" результаты инструментов в начале окна
    while tail and isinstance(tail[0], ToolMessage):
        tail = tail[1:]
    
    # Последний запрос пользователя должен остаться в контексте
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    if last_human is not None and not any(m is last_human for m in tail):
        tail = [last_human] + tail
    
    return tail

async def call_model(state: AgentState) -> dict:
    """Вызов модели: системный промпт + последние KEEP_LAST_MESSAGES сообщений"""
    messages = list(state["messages"])
    
    # Подсчёт токенов для лога
    total_tokens = sum(count_tokens_approximately(m.content) for m in messages if hasattr(m, 'content'))
    
    minimal = [SystemMessage(content=_build_system_context())]
    minimal.extend(_select_context(messages, config.KEEP_LAST_MESSAGES))
    
    context_tokens = sum(count_tokens_approximately(m.content) for m in minimal if hasattr(m, 'content'))
    logger.info(f"Context: {len(messages)}->{len(minimal)} messages, {total_tokens:,}->{context_tokens:,} tokens")
    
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
    
    # Вызов модели
    try:
        response = await _invoke_model(minimal)
    except Exception as e:
        logger.error(f"Model call failed: {type(e).__name__}: {e}", exc_info=True)
        return {"messages": [AIMessage(content=f"ERROR: {type(e).__name__}: {str(e)[:300]}")]}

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
        
        print()
        full = ""
        tools_used = []
        shown_ids = set()  # уже напечатанные AIMessage (по id), чтобы не дублировать и не резать
        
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
                        if full:
                            print("\n", end="", flush=True)
                        else:
                            print("[AI] ", end="", flush=True)
                        print(str(msg.content), end="", flush=True)
                        full += str(msg.content)
                
                elif hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tc in msg.tool_calls:
                        name = tc.get('name', '')
                        if name:
                            tools_used.append(name)
                            print(f"\n[TOOL] {name}...", end="", flush=True)
                
                elif isinstance(msg, ToolMessage):
                    c = str(msg.content)[:50]
                    print(" [OK]" if _is_ok(c) else " [V]", end="", flush=True)
            
            if full:
                print(f"\n   [TIME] {time.time()-start:.1f}s")
            else:
                # Не молчим: ход завершился без текста (обрыв/пустой ответ после лимита продолжений)
                print("\n[WARN] Модель не вернула текстовый результат. "
                      "Уточните запрос или разбейте задачу на части.")
            
            metrics.record(bool(full), len(full.split()) if full else 0, time.time()-start, tools_used)
            return full
            
        except Exception as e:
            if "maximum context length" in str(e):
                print("\n[WARN] Context! Cleaning...")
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
            keep = _select_context(msgs, 6)
            keep_ids = {getattr(m, "id", None) for m in keep}
            to_remove = [RemoveMessage(id=m.id) for m in msgs
                         if getattr(m, "id", None) and m.id not in keep_ids]
            if to_remove:
                await self.graph.aupdate_state(cfg, {"messages": to_remove})
        except Exception:
            pass
    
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
    print("=" * 60)
    
    agent = ModernAgent()
    _agent = agent
    
    if not await agent.initialize():
        return 1
    
    print("[READY] Ready. Commands: exit | stats | reindex | help")
    print("-" * 60)
    
    while not _shutdown:
        try:
            user_input = await asyncio.get_event_loop().run_in_executor(
                None, lambda: input("\n[YOU] ").strip()
            )
            
            if not user_input:
                continue
            
            cmd = user_input.lower()
            
            if cmd in ["exit", "quit"]:
                break
            elif cmd == "stats":
                s = agent.get_stats()
                print(f"\n[STATS] Requests: {s['requests']} | [DOC] Code: {s['code_docs']} | [HIST] Hist: {s['memory_docs']}")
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
