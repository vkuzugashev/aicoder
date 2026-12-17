"""
Тесты полной очистки состояния (команда CLI `reset`).

Проверяем разбор команды, безопасность удаления файлов (в т.ч. на Windows,
где открытый файл не удаляется), очистку чекпоинтов и порядок шагов агента.

Запуск:  py -m pytest tests/test_reset.py -v
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.utils import reset as reset_utils
from mycoder.agents import agent as agent_mod


# ===== РАЗБОР КОМАНДЫ =====

@pytest.mark.parametrize("text,expected", [
    ("reset", (True, False)),
    ("  RESET  ", (True, False)),
    ("reset yes", (True, True)),
    ("reset --yes", (True, True)),
    ("reset y", (True, True)),
    ("reset no", (True, False)),
    ("exit", (False, False)),
    ("", (False, False)),
    (None, (False, False)),
    ("resetx", (False, False)),
])
def test_parse_reset_command(text, expected):
    """Выполнение требует явного подтверждения: голый «reset» только спрашивает."""
    assert reset_utils.parse_reset_command(text) == expected


# ===== УДАЛЕНИЕ ФАЙЛОВ =====

def test_remove_tree_removes_nested(tmp_path):
    """Вложенный каталог удаляется целиком."""
    target = tmp_path / "sandbox"
    (target / "tmp" / "deep").mkdir(parents=True)
    (target / "tmp" / "deep" / "f.bin").write_bytes(b"x")
    assert reset_utils.remove_tree(target) is True
    assert not target.exists()


def test_remove_tree_missing_is_success(tmp_path):
    """Идемпотентность: отсутствующий путь — не ошибка."""
    assert reset_utils.remove_tree(tmp_path / "nope") is True


def test_clear_dir_keeps_protected(tmp_path):
    """
    keep защищает активный лог: на Windows его держит FileHandler, и попытка
    удаления только добавила бы шум в лог.
    """
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "agent_20260101.log").write_text("old", encoding="utf-8")
    (logs / "metrics_1.json").write_text("{}", encoding="utf-8")
    (logs / "denied.log").write_text("no", encoding="utf-8")

    removed = reset_utils.clear_dir(logs, keep=["agent_20260101.log"])

    assert sorted(removed) == ["denied.log", "metrics_1.json"]
    assert (logs / "agent_20260101.log").exists()
    assert logs.is_dir()  # сам каталог не удаляется


def test_clear_dir_missing_dir(tmp_path):
    """Отсутствующий каталог — пустой результат, без исключения."""
    assert reset_utils.clear_dir(tmp_path / "missing") == []


def test_reset_project_state_removes_files(tmp_path, monkeypatch):
    """Сбрасываются оба файла, внедряемых в каждый запрос."""
    state = tmp_path / "PROJECT_STATE.md"
    plan = tmp_path / "active_plan.json"
    state.write_text("# PROJECT STATE", encoding="utf-8")
    plan.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "PROJECT_STATE_FILE", state)
    monkeypatch.setattr(config, "PLAN_FILE", plan)

    removed = reset_utils.reset_project_state()

    assert sorted(removed) == ["PROJECT_STATE.md", "active_plan.json"]
    assert not state.exists() and not plan.exists()


def test_reset_project_state_without_files(tmp_path, monkeypatch):
    """Нет файлов — отчёт пуст, ошибки нет."""
    monkeypatch.setattr(config, "PROJECT_STATE_FILE", tmp_path / "PROJECT_STATE.md")
    monkeypatch.setattr(config, "PLAN_FILE", tmp_path / "active_plan.json")
    assert reset_utils.reset_project_state() == []


def test_sandbox_dirs_point_inside_data_dir():
    """Пути песочницы берутся из DATA_DIR, а не хардкодятся."""
    dirs = reset_utils.sandbox_dirs()
    assert dirs
    for d in dirs:
        assert config.DATA_DIR in d.parents



# ===== ЧЕКПОИНТЫ =====

def test_drop_all_threads_clears_every_thread(tmp_path):
    """
    Удаляется история ВСЕХ тредов (main и item-*): тред считается от плана,
    и оставшийся item-* вернул бы прежний контекст после очистки.
    """
    import sqlite3

    db_path = tmp_path / "checkpoint.sqlite"
    conn = sqlite3.connect(db_path)
    for table in ("writes", "checkpoints"):
        conn.execute(f"CREATE TABLE {table} (thread_id TEXT, payload TEXT)")
    for tid in ("main", "item-1", "item-2"):
        conn.execute("INSERT INTO checkpoints VALUES (?, ?)", (tid, "{}"))
        conn.execute("INSERT INTO writes VALUES (?, ?)", (tid, "{}"))
    conn.commit()

    class _AsyncAdapter:
        """aiosqlite-подобный адаптер над обычным соединением."""

        def __init__(self, real):
            self._real = real

        async def execute(self, sql, params=()):
            cursor = self._real.execute(sql, params)
            self._real.commit()
            return cursor

        async def commit(self):
            self._real.commit()

    fake_agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    fake_agent.db = _AsyncAdapter(conn)

    removed = asyncio.run(fake_agent._drop_all_threads())

    assert removed == 3
    assert conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM writes").fetchone()[0] == 0
    conn.close()


def test_drop_all_threads_without_db():
    """Без открытой базы очистка не падает и возвращает 0."""
    fake_agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    fake_agent.db = None
    assert asyncio.run(fake_agent._drop_all_threads()) == 0


# ===== ПОЛНЫЙ СБРОС АГЕНТА =====

class _FakeRag:
    """Фиксирует вызовы очистки: порядок и факт обращения."""

    def __init__(self):
        self.calls = []

    def clear_memory(self):
        self.calls.append("memory")
        return 7

    def clear_code(self):
        self.calls.append("code")
        return 42


def _prepare_reset(tmp_path, monkeypatch, db):
    """Общая подготовка: подменяем пути состояния, RAG и кэши процесса."""
    state = tmp_path / "PROJECT_STATE.md"
    plan = tmp_path / "active_plan.json"
    logs = tmp_path / "logs"
    transcripts = tmp_path / "transcripts"
    sandbox = tmp_path / "sandbox"
    for d in (logs, transcripts, sandbox / "tmp", sandbox / "pip-cache"):
        d.mkdir(parents=True)
    state.write_text("# PROJECT STATE", encoding="utf-8")
    plan.write_text("{}", encoding="utf-8")
    (logs / "metrics_1.json").write_text("{}", encoding="utf-8")
    (transcripts / "t1.jsonl").write_text("{}", encoding="utf-8")
    (sandbox / "tmp" / "junk.tmp").write_text("x", encoding="utf-8")

    monkeypatch.setattr(config, "PROJECT_STATE_FILE", state)
    monkeypatch.setattr(config, "PLAN_FILE", plan)
    monkeypatch.setattr(config, "LOGS_DIR", logs)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(reset_utils, "transcripts_dir", lambda: transcripts)
    monkeypatch.setattr(reset_utils, "sandbox_dirs",
                        lambda: [sandbox / "tmp", sandbox / "pip-cache"])

    fake_rag = _FakeRag()
    monkeypatch.setattr(agent_mod, "rag", fake_rag)

    from mycoder.tools import file_tools
    monkeypatch.setattr(file_tools, "reset_read_cache", lambda: None)

    fake_agent = agent_mod.ModernAgent.__new__(agent_mod.ModernAgent)
    fake_agent.db = db
    fake_agent.thread_id = "main"
    return fake_agent, fake_rag, state, plan


def test_reset_all_clears_everything(tmp_path, monkeypatch):
    """reset_all чистит все слои и возвращает отчёт по каждому шагу."""
    agent_mod.CTX_INFO.update({"kept": 5, "tokens": 123})
    agent_mod.BUDGET_FACTOR = 1.3

    fake_agent, fake_rag, state, plan = _prepare_reset(tmp_path, monkeypatch, db=None)

    report = asyncio.run(fake_agent.reset_all())

    assert fake_rag.calls == ["memory", "code"]
    assert not state.exists() and not plan.exists()
    assert not (tmp_path / "transcripts" / "t1.jsonl").exists()
    assert not (tmp_path / "sandbox" / "tmp" / "junk.tmp").exists()
    assert not (tmp_path / "logs" / "metrics_1.json").exists()
    assert "RAG-память: очищено 7" in report
    assert "индекс кода: очищено 42" in report
    assert agent_mod.CTX_INFO == {}
    assert agent_mod.BUDGET_FACTOR == 1.0


def test_reset_all_keeps_env_and_prompts(tmp_path, monkeypatch):
    """Секреты и правки промптов неприкосновенны — это главный риск команды."""
    fake_agent, _, _, _ = _prepare_reset(tmp_path, monkeypatch, db=None)

    env_file = config.DATA_DIR / ".env"
    prompts = config.DATA_DIR / "prompts"
    prompts.mkdir(exist_ok=True)
    (prompts / "system.txt").write_text("мой промпт", encoding="utf-8")
    env_file.write_text("API_KEY=secret", encoding="utf-8")

    asyncio.run(fake_agent.reset_all())

    assert env_file.read_text(encoding="utf-8") == "API_KEY=secret"
    assert (prompts / "system.txt").read_text(encoding="utf-8") == "мой промпт"


def test_reset_all_survives_broken_rag(tmp_path, monkeypatch):
    """Падение RAG не отменяет остальные шаги: состояние всё равно чистится."""
    fake_agent, _, state, plan = _prepare_reset(tmp_path, monkeypatch, db=None)

    class _BrokenRag:
        def clear_memory(self):
            raise RuntimeError("chroma gone")

        def clear_code(self):
            raise RuntimeError("chroma gone")

    monkeypatch.setattr(agent_mod, "rag", _BrokenRag())

    report = asyncio.run(fake_agent.reset_all())

    assert "RAG-память: ошибка RuntimeError" in report
    assert not state.exists() and not plan.exists()



# ===== RAG: ОЧИСТКА НЕОТКРЫТОЙ БАЗЫ =====

def test_clear_memory_removes_unopened_store(tmp_path, monkeypatch):
    """
    Chroma ещё не открыта в процессе — каталог не занят, значит его надо удалить.

    Иначе ленивая инициализация оставила бы на диске старую память: RAG пишется
    только при первом обращении, и такой «сброс» ничего бы не сбросил.
    """
    from mycoder.stores import rag_store

    store_dir = tmp_path / "chroma_db"
    (store_dir / "memory").mkdir(parents=True)
    (store_dir / "memory" / "chroma.sqlite3").write_bytes(b"old")
    monkeypatch.setattr(config, "CHROMA_DIR", store_dir)

    store = rag_store.RAGStore()  # без _init_stores: база не открыта

    assert store.clear_memory() == -1
    assert not (store_dir / "memory").exists()


def test_clear_code_removes_unopened_store(tmp_path, monkeypatch):
    """То же для индекса кода."""
    from mycoder.stores import rag_store

    store_dir = tmp_path / "chroma_db"
    (store_dir / "code").mkdir(parents=True)
    (store_dir / "code" / "chroma.sqlite3").write_bytes(b"old")
    monkeypatch.setattr(config, "CHROMA_DIR", store_dir)

    store = rag_store.RAGStore()

    assert store.clear_code() == -1
    assert not (store_dir / "code").exists()


def test_clear_memory_without_store_dir(tmp_path, monkeypatch):
    """Каталога нет — 0, без исключения."""
    from mycoder.stores import rag_store

    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma_db")
    assert rag_store.RAGStore().clear_memory() == 0
