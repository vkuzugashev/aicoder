"""
Тесты классификации результата инструмента (_tool_status) и превью для лога.

Запуск:  py -m pytest tests/test_tool_status.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mycoder.agents import agent as agent_mod
from langchain_core.messages import ToolMessage


# ===== _tool_status =====

def test_status_read_file_success_is_ok():
    """read_file при успехе не помечен ✅ — статус всё равно OK."""
    content = "Файл 'src/x.go': всего 42 строки, показано 1–42\n1: package main"
    assert agent_mod._tool_status(content) == "OK"


def test_status_list_dir_success_is_ok():
    """list_dir при успехе не помечен ✅ — статус OK."""
    assert agent_mod._tool_status("Содержимое '.':\n📄 main.py\n📁 src") == "OK"


def test_status_search_success_is_ok():
    """search_codebase при успехе возвращает [FILE] ... — статус OK."""
    assert agent_mod._tool_status("[FILE] a.go:\nfunc main()") == "OK"


def test_status_write_success_is_ok():
    """write_file помечает успех ✅ — статус OK."""
    assert agent_mod._tool_status("✅ Файл успешно записан") == "OK"


def test_status_explicit_error_is_error():
    """Результат с ❌ в начале — ошибка."""
    assert agent_mod._tool_status("❌ Файл не найден: 'x.go'") == "ERROR"


def test_status_sandbox_error_is_error():
    """Сообщение песочницы (❌ + текст) — ошибка."""
    content = ("❌ Доступ вне рабочей папки запрещён (чтение): 'pkg/x.go' → "
               "U:\\workspace\\agent\\pkg\\x.go. Разрешённые корни: ...")
    assert agent_mod._tool_status(content) == "ERROR"


def test_status_run_command_nonzero_is_warn():
    """run_command с ненулевым exit возвращает ⚠️ — предупреждение."""
    assert agent_mod._tool_status("⚠️ exit 1\n$ go build\n...") == "WARN"


def test_status_approval_is_warn():
    """Пометка ожидания подтверждения — предупреждение."""
    assert agent_mod._tool_status("⏸️ Требуется подтверждение. Запись файла: x.go") == "WARN"


def test_status_run_command_ok_is_ok():
    """run_command с exit 0 — успех."""
    assert agent_mod._tool_status("✅ exit 0\n$ go version\ngo version go1.22") == "OK"


def test_status_empty_is_ok():
    """Пустой результат трактуется как успех (не ошибка)."""
    assert agent_mod._tool_status("") == "OK"


# ===== _result_preview =====

def test_preview_collapses_newlines():
    """Превью схлопывает переводы строк и отступы в один пробел."""
    assert agent_mod._result_preview("a\n\n  b\tc", 100) == "a b c"


def test_preview_truncates_long():
    """Длинный текст обрезается с пометкой об остатке."""
    out = agent_mod._result_preview("x" * 50, 10)
    assert out.startswith("x" * 10)
    assert "симв." in out


def test_preview_short_unchanged():
    """Короткий текст возвращается без обрезки."""
    assert agent_mod._result_preview("ok", 100) == "ok"


# ===== TurnLog.close учитывает реальный успех =====

def test_turnlog_close_marks_read_success():
    """read_file-успех в резюме хода помечается ✅, а не ❌."""
    log = agent_mod.TurnLog(started=0.0)
    log.call({"name": "read_file", "args": {"path": "x.go"}, "id": "1"})
    msg = ToolMessage(content="Файл 'x.go': всего 3 строки\n1: a",
                      name="read_file", tool_call_id="1")
    log.close(msg)
    assert log.actions[0]["status"] == "✅"


def test_turnlog_close_marks_error():
    """Ошибочный результат помечается ❌."""
    log = agent_mod.TurnLog(started=0.0)
    log.call({"name": "read_file", "args": {"path": "x.go"}, "id": "2"})
    msg = ToolMessage(content="❌ Файл не найден: 'x.go'",
                      name="read_file", tool_call_id="2")
    log.close(msg)
    assert log.actions[0]["status"] == "❌"
