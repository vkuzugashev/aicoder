"""Потоки вывода: кодировка и безопасная печать.

Агент печатает символы, которых нет в консоли Windows (cp866/cp1251): полосы индикатора
контекста, ⏳/⛔/✅/⚠️ в выводе инструментов и резюме прерывания. Без UTF-8 такой print()
бросает UnicodeEncodeError — и в худшем случае рвёт ход ради служебной строки. Отсюда два
правила: потоки принудительно пересобираются в UTF-8 при импорте агента (cli.py делает это
сам, но `python -m mycoder.agents.agent` и тесты проходят мимо него), а служебная печать
идёт через say(), который на ошибке кодировки теряет символ, а не ход.

Прогресс длинной команды печатается через say_progress(): это ОДНА строка, которую
перерисовывают на месте (\\r), а не поток «⏳ выполняется Ns» — по строке на каждые N
секунд. Строку закрывает end_progress(), его вызывает say() и run_shell по завершении
команды. Если stdout не терминал (вывод в файл/пайп, как `... | Select-String`), перезапись
бессмысленна — say_progress() печатает обычной строкой, чтобы в логе была история.
"""
import io
import shutil
import sys


def ensure_utf8_streams() -> None:
    """UTF-8 + построчный flush для stdout/stderr; молча пропускает непересобираемое.

    Поток, который уже пишет в UTF-8, НЕ пересобирается: иначе закрывается исходный
    объект (например, capture-файл pytest) и всё, кто держит на него ссылку, падают на
    teardown с «I/O operation on closed file».
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        buffer = getattr(stream, "buffer", None)
        if buffer is None:
            continue
        if str(getattr(stream, "encoding", "") or "").lower().replace("-", "") == "utf8":
            continue
        try:
            setattr(sys, name, io.TextIOWrapper(buffer, encoding="utf-8",
                                                line_buffering=True, errors="replace"))
        except Exception:
            pass


def _stdout():
    return getattr(sys, "stdout", None)


def _is_tty() -> bool:
    """Терминал ли stdout: на пайпе/редиректе перерисовка строки не нужна."""
    try:
        return bool(getattr(_stdout(), "isatty", lambda: False)())
    except Exception:
        return False


def _columns() -> int:
    """Ширина терминала: длинную строку прогресса режем, иначе \\r не перерисует её."""
    try:
        return max(20, int(shutil.get_terminal_size().columns))
    except Exception:
        return 100


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


# Состояние строки прогресса: сколько символов напечатано и открыта ли строка.
_PROGRESS = {"len": 0, "active": False}


def say_progress(text: str) -> None:
    """Показать/обновить строку прогресса на месте: \\r вместо новой строки.

    На не-tty (лог, пайп) падает обратно на say(): там \\r склеил бы все обновления
    в одну строку, и в логе не осталось бы истории.
    """
    if not _is_tty():
        say(text)
        return
    try:
        text = _clip(text, _columns() - 1)
        # Дополнить пробелами укорачиваемую строку: иначе виден хвост прошлого значения.
        pad = " " * (max(0, _PROGRESS["len"] - len(text)) + 2)
        out = _stdout()
        out.write("\r" + text + pad)
        out.flush()
        _PROGRESS["len"] = len(text)
        _PROGRESS["active"] = True
    except Exception:
        pass


def end_progress() -> None:
    """Закрыть строку прогресса переводом строки: следующий вывод начнётся с новой."""
    if not _PROGRESS["active"]:
        return
    _PROGRESS["active"] = False
    _PROGRESS["len"] = 0
    try:
        out = _stdout()
        out.write("\n")
        out.flush()
    except Exception:
        pass


def say(text: str) -> None:
    """Печать служебной строки: кодировка не должна ломать работу агента.

    Сначала закрывает открытую строку прогресса: иначе «✔ exit 0» приклеится к «⏳ …».
    """
    end_progress()
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        enc = getattr(getattr(sys.stdout, "encoding", None), "lower", lambda: "")() or "utf-8"
        try:
            print(text.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)
        except Exception:
            print(text.encode("ascii", errors="replace").decode("ascii"), flush=True)
    except Exception:
        pass
