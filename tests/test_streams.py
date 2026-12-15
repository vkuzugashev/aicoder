"""
Тесты перерисовки строки прогресса (utils/streams.py) и вывода прогресса run_shell.

Строка «⏳ выполняется Ns» должна обновляться на месте (\\r), а не печататься новой
строкой каждый шаг. На не-tty (лог/пайп) сохраняется обычная печать построчно.

Запуск:  py -m pytest tests/test_streams.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mycoder.utils import streams


class _FakeStdout:
    """Замена sys.stdout: собирает всё, что в него пишут, и умеет притвориться tty."""

    def __init__(self, tty=True):
        self.tty = tty
        self.chunks = []

    def write(self, text):
        self.chunks.append(text)
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return self.tty

    @property
    def text(self):
        return "".join(self.chunks)


def _setup(monkeypatch, tty=True):
    """Подменяет stdout и сбрасывает состояние строки прогресса между тестами."""
    fake = _FakeStdout(tty=tty)
    monkeypatch.setattr(streams.sys, "stdout", fake)
    monkeypatch.setattr(streams, "_PROGRESS", {"len": 0, "active": False})
    return fake


# ===== say_progress на tty =====

def test_say_progress_uses_carriage_return(monkeypatch):
    """На tty строка обновляется через \\r и без перевода строки."""
    fake = _setup(monkeypatch)
    streams.say_progress("⏳ выполняется 10s")
    assert fake.text.startswith("\r")
    assert "\n" not in fake.text


def test_say_progress_rewrites_same_line(monkeypatch):
    """Два обновления подряд не плодят новые строки: каждая порция начинается с \\r."""
    fake = _setup(monkeypatch)
    streams.say_progress("⏳ выполняется 10s")
    streams.say_progress("⏳ выполняется 20s")
    assert fake.text.count("\r") == 2
    assert "\n" not in fake.text


def test_say_progress_pads_shorter_text(monkeypatch):
    """Укороченный текст дополняется пробелами, иначе виден хвост прошлой строки."""
    fake = _setup(monkeypatch)
    streams.say_progress("⏳ выполняется 100s")
    fake.chunks.clear()
    streams.say_progress("⏳ выполняется 9s")
    tail = fake.text
    assert "⏳ выполняется 9s " in tail
    assert len(tail) > len("\r" + "⏳ выполняется 9s")


def test_say_progress_clips_to_terminal_width(monkeypatch):
    """Длинная строка режется по ширине терминала: \\r иначе не перерисует её."""
    fake = _setup(monkeypatch)
    monkeypatch.setattr(streams, "_columns", lambda: 40)
    streams.say_progress("x" * 200)
    body = fake.text[1:].rstrip()
    assert len(body) <= 40
    assert body.endswith("…")


# ===== закрытие строки =====

def test_end_progress_writes_newline(monkeypatch):
    """end_progress закрывает открытую строку прогресса переводом строки."""
    fake = _setup(monkeypatch)
    streams.say_progress("⏳ выполняется 10s")
    fake.chunks.clear()
    streams.end_progress()
    assert fake.text == "\n"


def test_end_progress_noop_when_idle(monkeypatch):
    """Если прогресс не печатался, end_progress ничего не пишет."""
    fake = _setup(monkeypatch)
    streams.end_progress()
    assert fake.text == ""


def test_say_closes_progress_before_text(monkeypatch, capsys):
    """say() сначала закрывает строку прогресса, поэтому «✔ exit 0» не приклеивается."""
    fake = _setup(monkeypatch)
    streams.say_progress("⏳ выполняется 10s")
    fake.chunks.clear()
    # print() пишет через подменённый stdout — проверяем порядок в общем потоке
    streams.say("   ✔ exit 0")
    assert fake.text.startswith("\n")
    assert "✔ exit 0" in fake.text


# ===== не-tty: обычная построчная печать =====

def test_say_progress_falls_back_to_lines_on_pipe(monkeypatch):
    """На пайпе/редиректе перерисовка бессмысленна — печатаются обычные строки."""
    fake = _setup(monkeypatch, tty=False)
    streams.say_progress("⏳ выполняется 10s")
    streams.say_progress("⏳ выполняется 20s")
    assert "\r" not in fake.text
    # две независимые строки, у каждой свой перевод
    assert len([ln for ln in fake.text.splitlines() if ln]) == 2


def test_run_shell_progress_rewritten_in_place(monkeypatch):
    """run_shell печатает прогресс перерисовкой одной строки и закрывает её в конце."""
    fake = _setup(monkeypatch)
    from mycoder.tools import processes

    monkeypatch.setattr(processes.config, "CMD_PROGRESS_INTERVAL", 1)
    res = processes.run_shell(
        f'"{sys.executable}" -c "import time; time.sleep(2.5)"',
        timeout=30,
        progress=True,
        label="sleep",
    )
    assert res.ok
    lines = fake.text
    # Обновления прогресса идут через \r и не размножаются переводами строк
    assert "\r" in lines
    assert "⏳ выполняется" in lines
    # 2.5s ожидания при шаге 1s — минимум два обновления, но не по строке каждое
    assert lines.count("⏳ выполняется") >= 2
    assert lines.count("\n") <= lines.count("⏳ выполняется")
    # строка прогресса закрыта: следующий say() начнётся с новой строки
    assert lines.endswith("\n")


def test_run_shell_quiet_prints_no_progress(monkeypatch):
    """quiet=True отключает строку прогресса целиком."""
    fake = _setup(monkeypatch)
    from mycoder.tools import processes

    monkeypatch.setattr(processes.config, "CMD_PROGRESS_INTERVAL", 1)
    res = processes.run_shell(
        f'"{sys.executable}" -c "import time; time.sleep(1.5)"',
        timeout=30,
        progress=False,
        label="sleep",
    )
    assert res.ok
    assert "⏳" not in fake.text


# ===== ensure_utf8_streams не трогает уже-UTF-8 поток =====

class _FakeBufferStream:
    """Поток с .buffer и заданной кодировкой — проверяем, пересобирается ли он."""

    def __init__(self, encoding):
        # Настоящий BytesIO: ensure_utf8_streams оборачивает .buffer в TextIOWrapper.
        import io as _io
        self.buffer = _io.BytesIO()
        self.encoding = encoding


def test_ensure_utf8_skips_already_utf8(monkeypatch):
    """Уже UTF-8 поток не пересобирается: иначе закрывался бы capture-файл pytest."""
    stream = _FakeBufferStream("utf-8")
    monkeypatch.setattr(streams.sys, "stdout", stream)
    monkeypatch.setattr(streams.sys, "stderr", _FakeBufferStream("utf-8"))
    streams.ensure_utf8_streams()
    assert streams.sys.stdout is stream
    assert streams.sys.stderr.buffer is not None


def test_ensure_utf8_rebuilds_cp1251(monkeypatch):
    """Не-UTF-8 поток пересобирается в UTF-8 (ради эмодзи ⏳/✅ на консоли Windows)."""
    legacy = _FakeBufferStream("cp1251")
    monkeypatch.setattr(streams.sys, "stdout", legacy)
    monkeypatch.setattr(streams.sys, "stderr", _FakeBufferStream("utf-8"))
    streams.ensure_utf8_streams()
    assert streams.sys.stdout is not legacy
    assert str(streams.sys.stdout.encoding).lower().replace("-", "") == "utf8"
