"""
Тесты подтверждения опасных операций (APPROVE_FILES / APPROVE_COMMANDS).

Главный регресс: флаг возвращал «⏸️ Требуется подтверждение … повтори вызов с теми
же аргументами», но повтор давал ровно тот же текст — подтверждение было
невыполнимым, а write_file к моменту отказа уже успевал создать директорию.
Теперь подтверждение явное (confirm=True, как в close_item) и стоит до побочных
эффектов.

Запуск:  py -m pytest tests/test_approvals.py -v
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.tools import build_tools
from mycoder.tools.build_tools import run_command
from mycoder.tools.file_tools import append_file, edit_file, write_file
from mycoder.utils import sandbox


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Реальный рабочий каталог во временной папке, песочница включена."""
    work = tmp_path / "proj"
    work.mkdir()
    monkeypatch.setattr(config, "WORK_DIR", work, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "other-data", raising=False)
    monkeypatch.setattr(config, "SANDBOX_MODE", "strict", raising=False)
    monkeypatch.setattr(config, "ALLOWED_DIRS", "", raising=False)
    monkeypatch.setattr(config, "READ_ONLY_DIRS", "", raising=False)
    monkeypatch.setattr(config, "APPROVE_FILES", True, raising=False)
    monkeypatch.setattr(config, "APPROVE_COMMANDS", True, raising=False)
    monkeypatch.setattr(config, "ALLOW_SHELL", True, raising=False)
    sandbox.reset_cache()
    yield work
    sandbox.reset_cache()


# ===== Файловые инструменты =====

def test_write_file_asks_then_writes_after_confirm(project):
    out = write_file.invoke({"path": "a.py", "content": "print(1)\n"})
    assert out.startswith("⏸️"), out
    assert not (project / "a.py").exists(), "без подтверждения файл не записан"

    out2 = write_file.invoke({"path": "a.py", "content": "print(1)\n", "confirm": True})
    assert "✅" in out2, out2
    assert (project / "a.py").read_text(encoding="utf-8") == "print(1)\n"


def test_refused_write_creates_no_directories(project):
    """Отказ не оставляет мусора: mkdir перенесён за проверки."""
    out = write_file.invoke({"path": "sub/deep/b.py", "content": "x\n"})
    assert out.startswith("⏸️"), out
    assert not (project / "sub").exists(), "директория создана до подтверждения"


def test_write_file_existing_file_error_precedes_approval(project):
    """Существующий файл без overwrite — ошибка, а не запрос подтверждения."""
    (project / "c.py").write_text("old", encoding="utf-8")
    out = write_file.invoke({"path": "c.py", "content": "new"})
    assert out.startswith("❌") and "уже существует" in out, out


def test_edit_file_asks_then_applies_after_confirm(project):
    (project / "d.py").write_text("A = 1\n", encoding="utf-8")
    out = edit_file.invoke({"path": "d.py", "old_text": "A = 1", "new_text": "A = 2"})
    assert out.startswith("⏸️"), out
    assert (project / "d.py").read_text(encoding="utf-8") == "A = 1\n"

    out2 = edit_file.invoke({"path": "d.py", "old_text": "A = 1", "new_text": "A = 2",
                             "confirm": True})
    assert "✅" in out2, out2
    assert (project / "d.py").read_text(encoding="utf-8") == "A = 2\n"


def test_append_file_asks_then_appends_after_confirm(project):
    (project / "e.md").write_text("one\n", encoding="utf-8")
    out = append_file.invoke({"path": "e.md", "content": "two\n"})
    assert out.startswith("⏸️"), out
    assert (project / "e.md").read_text(encoding="utf-8") == "one\n"

    out2 = append_file.invoke({"path": "e.md", "content": "two\n", "confirm": True})
    assert "✅" in out2, out2
    assert (project / "e.md").read_text(encoding="utf-8") == "one\ntwo\n"


def test_no_approval_flag_writes_immediately(project, monkeypatch):
    """APPROVE_FILES=false — поведение как раньше, без лишних шагов."""
    monkeypatch.setattr(config, "APPROVE_FILES", False, raising=False)
    out = write_file.invoke({"path": "f.py", "content": "x\n"})
    assert "✅" in out, out
    assert (project / "f.py").exists()


# ===== Команды =====

class _Spy:
    def __init__(self):
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        return SimpleNamespace(stdout="ok", stderr="", returncode=0,
                               timed_out=False, elapsed=0.1, note="",
                               interrupted=False, command=command)


@pytest.fixture
def spy_shell(monkeypatch):
    spy = _Spy()
    monkeypatch.setattr(build_tools.processes, "run_shell", spy)
    return spy


def test_run_command_asks_then_runs_after_confirm(project, spy_shell):
    out = run_command.invoke({"command": "python --version"})
    assert out.startswith("⏸️"), out
    assert spy_shell.calls == [], "команда запущена без подтверждения"

    out2 = run_command.invoke({"command": "python --version", "confirm": True})
    assert "exit 0" in out2, out2
    assert spy_shell.calls == ["python --version"]


def test_refused_command_prints_no_launch_line(project, spy_shell, capsys):
    """Отказ не выводит строку «🖥️ run_command: …» — команда не запускалась."""
    out = run_command.invoke({"command": "python -c \"print(1)\""})
    assert out.startswith("⏸️"), out
    assert "🖥️" not in capsys.readouterr().out
