"""Потоки вывода: кодировка и безопасная печать.

Агент печатает символы, которых нет в консоли Windows (cp866/cp1251): полосы индикатора
контекста, ⏳/⛔/✅/⚠️ в выводе инструментов и резюме прерывания. Без UTF-8 такой print()
бросает UnicodeEncodeError — и в худшем случае рвёт ход ради служебной строки. Отсюда два
правила: потоки принудительно пересобираются в UTF-8 при импорте агента (cli.py делает это
сам, но `python -m mycoder.agents.agent` и тесты проходят мимо него), а служебная печать
идёт через say(), который на ошибке кодировки теряет символ, а не ход.
"""
import io
import sys


def ensure_utf8_streams() -> None:
    """UTF-8 + построчный flush для stdout/stderr; молча пропускает непересобираемое."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        buffer = getattr(stream, "buffer", None)
        if buffer is None:
            continue
        try:
            setattr(sys, name, io.TextIOWrapper(buffer, encoding="utf-8",
                                                line_buffering=True, errors="replace"))
        except Exception:
            pass


def say(text: str) -> None:
    """Печать служебной строки: кодировка не должна ломать работу агента."""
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
