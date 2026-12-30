# -*- coding: utf-8 -*-
import asyncio
import aiosqlite
import pytest
from typing import Annotated, List, TypedDict
from langchain_core.messages import HumanMessage, AIMessage, RemoveMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from mycoder.agents import agent as agent_mod
from mycoder.config import config
from mycoder.agents.agent import _MSG_REPLACE, _messages_reducer


# ---------------------------------------------------------------------------
# Редьюсер: замена списка по маркеру (компакт окна попадает в чекпоинт)
# ---------------------------------------------------------------------------
def test_messages_reducer_replaces_on_sentinel():
    old = [HumanMessage(content="старая история")]
    new = [HumanMessage(content="сжатое окно")]
    out = _messages_reducer(old, [_MSG_REPLACE, *new])
    assert out == new, "маркер должен ЗАМЕНЯТЬ список, а не дописывать"
    assert len(out) == 1


def test_messages_reducer_appends_otherwise():
    a = HumanMessage(content="a")
    b = HumanMessage(content="b")
    out = _messages_reducer([a], [b])
    assert out == [a, b], "без маркера — стандартное дописывание"


def test_messages_reducer_remove_message_passthrough():
    a = HumanMessage(content="a")
    a.id = "aid"
    out = _messages_reducer([a], [RemoveMessage(id="aid")])
    assert out == [], "RemoveMessage должен срабатывать как раньше"


def _make_graph():
    class S(TypedDict):
        messages: Annotated[List[BaseMessage], _messages_reducer]

    def node(state: S):
        return {"messages": [HumanMessage(content="keep me")]}

    g = StateGraph(S)
    g.add_node("n", node)
    g.set_entry_point("n")
    g.add_edge("n", END)
    return g.compile(checkpointer=MemorySaver())


def test_messages_reducer_replace_works_through_langgraph():
    """Продакшен-сценарий: update_state с маркером через реальный граф должен
    ЗАМЕНИТЬ state.messages (а не дописать). Проверяет, что LangGraph применяет
    наш редьюсер на update_state."""
    compiled = _make_graph()
    old = HumanMessage(content="старая история")
    cfg = {"configurable": {"thread_id": "t1"}}
    compiled.invoke({"messages": [old]}, cfg)
    state = compiled.get_state(cfg)
    assert [m.content for m in state.values["messages"]] == ["старая история", "keep me"], state.values["messages"]

    new = HumanMessage(content="сжатое окно")
    compiled.update_state(cfg, {"messages": [_MSG_REPLACE, new]})
    state = compiled.get_state(cfg)
    assert [m.content for m in state.values["messages"]] == ["сжатое окно"], state.values["messages"]


def test_messages_reducer_append_works_through_langgraph():
    """Узел возвращает {messages:[resp]} — дописывается (стандартное поведение)."""
    compiled = _make_graph()
    cfg = {"configurable": {"thread_id": "t2"}}
    compiled.invoke({"messages": [HumanMessage(content="hi")]}, cfg)
    state = compiled.get_state(cfg)
    assert [m.content for m in state.values["messages"]] == ["hi", "keep me"], state.values["messages"]


# ---------------------------------------------------------------------------
# Чистка чекпоинтов: оставить последние K на тред + VACUUM не роняет
# ---------------------------------------------------------------------------
def _make_fake_agent(db):
    agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    agent.db = db
    agent._prune_count = 0
    agent.graph = None
    return agent


async def _setup_db(rows_main=6, rows_item=2):
    db = await aiosqlite.connect(":memory:")
    await db.execute("CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT DEFAULT '', checkpoint_id TEXT, parent_checkpoint_id TEXT, type TEXT, checkpoint BLOB, created_at REAL)")
    await db.execute("CREATE TABLE writes (thread_id TEXT, checkpoint_ns TEXT DEFAULT '', checkpoint_id TEXT, task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)")
    for i in range(1, rows_main + 1):
        await db.execute("INSERT INTO checkpoints VALUES ('main', '', 'c%d', NULL, 's', '{}', ?)" % i, (float(i),))
        await db.execute("INSERT INTO writes VALUES ('main', '', 'c%d', 't', 0, 'm', 's', '{}')" % i)
    for i in range(1, rows_item + 1):
        await db.execute("INSERT INTO checkpoints VALUES ('item-1', '', 'd%d', NULL, 's', '{}', ?)" % i, (float(i),))
        await db.execute("INSERT INTO writes VALUES ('item-1', '', 'd%d', 't', 0, 'm', 's', '{}')" % i)
    await db.commit()
    return db


async def _counts(db):
    cur = await db.execute("SELECT thread_id, checkpoint_id FROM checkpoints ORDER BY thread_id, created_at")
    cp = await cur.fetchall()
    cur = await db.execute("SELECT thread_id, checkpoint_id FROM writes ORDER BY thread_id, checkpoint_id")
    wr = await cur.fetchall()
    return cp, wr


def test_prune_checkpoints_keeps_latest_k(monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINT_KEEP", 5)
    monkeypatch.setattr(config, "CHECKPOINT_VACUUM_EVERY", 0)

    async def run():
        db = await _setup_db()
        agent = _make_fake_agent(db)
        await agent._prune_checkpoints()
        cp, wr = await _counts(db)
        main_cp = [c for c in cp if c[0] == "main"]
        assert [c[1] for c in main_cp] == ["c2", "c3", "c4", "c5", "c6"], main_cp
        main_wr = [w for w in wr if w[0] == "main"]
        assert [w[1] for w in main_wr] == ["c2", "c3", "c4", "c5", "c6"], main_wr
        item_cp = [c for c in cp if c[0] == "item-1"]
        assert [c[1] for c in item_cp] == ["d1", "d2"], item_cp
        await db.close()

    asyncio.run(run())


def test_prune_checkpoints_keeps_only_one_when_keep_is_1(monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINT_KEEP", 1)
    monkeypatch.setattr(config, "CHECKPOINT_VACUUM_EVERY", 0)

    async def run():
        db = await _setup_db(rows_main=4)
        agent = _make_fake_agent(db)
        await agent._prune_checkpoints()
        cp, _ = await _counts(db)
        main_cp = [c for c in cp if c[0] == "main"]
        assert [c[1] for c in main_cp] == ["c4"], main_cp
        await db.close()

    asyncio.run(run())


def test_prune_checkpoints_force_vacuum_no_crash(monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINT_KEEP", 5)
    monkeypatch.setattr(config, "CHECKPOINT_VACUUM_EVERY", 0)

    async def run():
        db = await _setup_db()
        agent = _make_fake_agent(db)
        await agent._prune_checkpoints(force_vacuum=True)
        await db.close()

    asyncio.run(run())


def test_prune_checkpoints_db_none_no_crash():
    agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    agent.db = None
    agent._prune_count = 0

    async def run():
        await agent._prune_checkpoints()

    asyncio.run(run())


def test_prune_checkpoints_bad_schema_no_crash(monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINT_KEEP", 5)
    monkeypatch.setattr(config, "CHECKPOINT_VACUUM_EVERY", 0)

    async def run():
        db = await aiosqlite.connect(":memory:")
        await db.execute("CREATE TABLE checkpoints (thread_id TEXT)")
        await db.commit()
        agent = _make_fake_agent(db)
        await agent._prune_checkpoints()
        await db.close()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Компакция персистед-состояния: только при превышении COMPACT_START_PERCENT
# и без среза до 6 (иначе модель голодает и перечитывает те же файлы).
# ---------------------------------------------------------------------------
class _FakeState:
    def __init__(self, messages):
        self.values = {"messages": messages}


class _FakeGraph:
    def __init__(self, messages):
        self._messages = messages
        self.updates = []

    async def aget_state(self, cfg):
        return _FakeState(self._messages)

    async def aupdate_state(self, cfg, values, **kw):
        self.updates.append(values)


def _fake_agent_with_graph(graph):
    a = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    a.graph = graph
    a.db = None
    a._prune_count = 0
    a.thread_id = "main"
    return a


def _big_tool_pairs(n, chars):
    from langchain_core.messages import ToolMessage
    msgs = [HumanMessage(content="задача")]
    for i in range(n):
        msgs.append(AIMessage(content="", tool_calls=[
            {"id": f"c{i}", "name": "read_file",
             "args": {"path": f"f{i}.py"}, "type": "tool_call"}]))
        msgs.append(ToolMessage(content="x" * chars, tool_call_id=f"c{i}", name="read_file"))
    return msgs


def test_compact_state_messages_skips_below_threshold(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT", 100000, raising=False)
    monkeypatch.setattr(config, "MAX_TOKENS", 4096, raising=False)
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 90, raising=False)
    monkeypatch.setattr(config, "PERSIST_COMPACTED_WINDOW", True, raising=False)
    msgs = [HumanMessage(content="задача")] + _big_tool_pairs(2, 200)  # крошечное окно
    graph = _FakeGraph(msgs)
    agent = _fake_agent_with_graph(graph)
    asyncio.run(agent._compact_state_messages({"configurable": {"thread_id": "main"}}))
    assert graph.updates == [], "ниже порога 90% состояние трогать нельзя — иначе перечитывания"


def test_compact_state_messages_not_starved_above_threshold(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT", 100000, raising=False)
    monkeypatch.setattr(config, "MAX_TOKENS", 4096, raising=False)
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 90, raising=False)
    monkeypatch.setattr(config, "PERSIST_COMPACTED_WINDOW", True, raising=False)
    msgs = _big_tool_pairs(40, 6000)  # окно >90% ёмкости
    graph = _FakeGraph(msgs)
    agent = _fake_agent_with_graph(graph)
    asyncio.run(agent._compact_state_messages({"configurable": {"thread_id": "main"}}))
    assert graph.updates, "выше порога компакция должна сработать"
    written = graph.updates[0]["messages"]
    assert written[0] == _MSG_REPLACE, "запись идёт маркером замены, а не дописыванием"
    kept = written[1:]
    # НЕ срезано до 6: компакт сворачивает тело старых выводов, но оставляет
    # структуру диалога — сообщений больше, чем было бы при max_count=6.
    assert len(kept) > 6, f"контекст не должен голодать: ожидали >6, получили {len(kept)}"


def test_compact_state_messages_respects_persist_flag(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT", 100000, raising=False)
    monkeypatch.setattr(config, "MAX_TOKENS", 4096, raising=False)
    monkeypatch.setattr(config, "COMPACT_START_PERCENT", 90, raising=False)
    monkeypatch.setattr(config, "PERSIST_COMPACTED_WINDOW", False, raising=False)
    msgs = _big_tool_pairs(40, 6000)
    graph = _FakeGraph(msgs)
    agent = _fake_agent_with_graph(graph)
    asyncio.run(agent._compact_state_messages({"configurable": {"thread_id": "main"}}))
    assert graph.updates == [], "при выключенном флаге компакция состояния не пишется"
