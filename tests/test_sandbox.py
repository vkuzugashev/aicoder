"""
Тесты песочницы (utils/sandbox.py): границы доступа и защита служебной папки.

Главный регресс: `resolve_write` пропускал сам корень DATA_DIR (условие
«target != data_dir»), из-за чего `delete_dir(".mycoder")` уходил в shutil.rmtree
по .env, чекпоинтам LangGraph, базе знаний и PROJECT_STATE.md.

Запуск:  py -m pytest tests/test_sandbox.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.tools.file_tools import delete_dir
from mycoder.utils import sandbox


@pytest.fixture(autouse=True)
def _strict_sandbox(monkeypatch):
    """Стабильные границы: без ambient-override из .env."""
    monkeypatch.setattr(config, "SANDBOX_MODE", "strict", raising=False)
    monkeypatch.setattr(config, "ALLOWED_DIRS", "", raising=False)
    monkeypatch.setattr(config, "READ_ONLY_DIRS", "", raising=False)
    sandbox.reset_cache()
    yield
    sandbox.reset_cache()


# ===== Служебная папка =====

def test_service_dir_itself_is_not_writable():
    """Корень DATA_DIR закрыт на запись, а не только файлы внутри него."""
    with pytest.raises(sandbox.SandboxError):
        sandbox.resolve_write(str(config.DATA_DIR), tool="delete_dir")
    with pytest.raises(sandbox.SandboxError):
        sandbox.resolve_write(".mycoder", tool="write_file")
    with pytest.raises(sandbox.SandboxError):
        sandbox.resolve_write(".mycoder/", tool="create_dir")


def test_service_dir_children_are_not_writable():
    for rel in (".mycoder/PROJECT_STATE.md", ".mycoder/repo_map.json",
                ".mycoder/checkpoints/x"):
        with pytest.raises(sandbox.SandboxError):
            sandbox.resolve_write(rel, tool="write_file")


def test_is_service_dir_detects_service_and_normal_paths():
    assert sandbox.is_service_dir(config.DATA_DIR)
    assert sandbox.is_service_dir(Path(config.DATA_DIR) / "logs")
    assert not sandbox.is_service_dir(config.WORK_DIR)
    assert not sandbox.is_service_dir(config.WORK_DIR / "src")


def test_delete_dir_refuses_service_folder(tmp_path, monkeypatch):
    """Инструмент delete_dir не удаляет служебную папку (и при sandbox=off)."""
    marker = Path(config.DATA_DIR) / "_must_survive.txt"
    marker.write_text("x", encoding="utf-8")
    try:
        out = delete_dir.invoke({"path": str(config.DATA_DIR)})
        # Отказ даёт песочница (resolve_write) — главное, что папка цела
        assert "лужебная папка" in out and "нельзя" in out.lower(), out
        assert marker.exists(), "служебная папка осталась на месте"

        # даже с выключенной песочницей отказ остаётся (проверка в самом инструменте)
        monkeypatch.setattr(config, "SANDBOX_MODE", "off", raising=False)
        out_off = delete_dir.invoke({"path": str(config.DATA_DIR)})
        assert "Нельзя удалить служебную папку" in out_off, out_off
        assert marker.exists()
    finally:
        marker.unlink(missing_ok=True)


# ===== Обычные границы не сломаны =====

def test_work_dir_writes_still_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / ".mycoder", raising=False)
    sandbox.reset_cache()
    out = sandbox.resolve_write(str(tmp_path / "sub" / "a.py"), tool="write_file")
    assert out == (tmp_path / "sub" / "a.py").resolve()


def test_delete_dir_allows_normal_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / ".mycoder", raising=False)
    sandbox.reset_cache()
    victim = tmp_path / "build"
    victim.mkdir()
    (victim / "f.txt").write_text("x", encoding="utf-8")
    out = delete_dir.invoke({"path": str(victim)})
    assert "успешно удалена" in out, out
    assert not victim.exists()


def test_delete_dir_refuses_work_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path.parent / "other-data", raising=False)
    sandbox.reset_cache()
    out = delete_dir.invoke({"path": str(tmp_path)})
    assert "Нельзя удалить рабочую директорию" in out, out
