"""
Детектор зацикливания: повторяющиеся вызовы инструментов в пределах одного хода.

Модель, «зацикленная» на одном действии (read_file → edit_file → ошибка →
read_file снова), тратит шаги графа впустую и упирается в RECURSION_LIMIT.
Детектор ловит петлю раньше: если один и тот же вызов (name + ключевые args)
повторяется LOOP_THRESHOLD раз в последних LOOP_WINDOW вызовах — сигнал на
подталкивание, при повторном зацикливании — graceful stop.

Чистая логика без зависимостей от графа: тестируется на списках вызовов.
"""
from typing import Dict, List, Optional

# Ключи аргументов, по которым вызов узнаётся как «тот же самый».
# path/command/query/item_id/section/pattern — идентификаторы вызова.
# start_line/end_line — диапазон чтения: порционное чтение (разные диапазоны)
# НЕ считается повтором, но один и тот же диапазон дважды — повтор.
_KEY_ARGS = ("path", "command", "query", "item_id", "section", "pattern",
             "start_line", "end_line")


def call_key(name: str, args: dict) -> str:
    """
    Нормализованный ключ вызова: name + ключевые args (в порядке _KEY_ARGS).

    read_file("src/x.go", start_line=1, end_line=200) и
    read_file("src/x.go", start_line=201, end_line=237) — РАЗНЫЕ ключи
    (порционное чтение не повтор).
    read_file("src/x.go", start_line=1, end_line=200) дважды — ОДИН ключ
    (настоящий повтор).
    read_file("src/x.go") без параметров — ключ без диапазонов.
    """
    args = args if isinstance(args, dict) else {}
    parts = [str(name or "").strip().lower()]
    for key in _KEY_ARGS:
        value = args.get(key)
        if value not in (None, ""):
            parts.append(f"{key}={str(value).strip()}")
    return " ".join(parts)


def detect_loop(calls: List[Dict[str, str]], threshold: int, window: int) -> Optional[str]:
    """
    Смотрит последние `window` вызовов; если какой-то ключ встречается >= threshold
    раз — возвращает его (для сообщения), иначе None.

    calls — список {"name": str, "args": dict} в хронологическом порядке
    (последний — самый свежий). Пустой список / threshold < 2 / window < 1 → None.
    """
    if not calls or threshold < 2 or window < 1:
        return None
    recent = calls[-window:]
    counts: Dict[str, int] = {}
    for c in recent:
        key = call_key(c.get("name", ""), c.get("args", {}))
        counts[key] = counts.get(key, 0) + 1
    for key, n in counts.items():
        if n >= threshold:
            return key
    return None


def loop_nudge(key: str, count: int) -> str:
    """Текст подталкивания: модель видит, что зациклилась, и получает инструкцию."""
    return (
        f"[СИСТЕМА] Ты повторяешь один и тот же вызов {count} раз: {key}. "
        f"Остановись. Объясни, что не получается, и попробуй ДРУГОЙ подход — "
        f"не повторяй этот вызов. Если данные уже есть в контексте — используй их, "
        f"не перечитывай. Если задача не решается — остановись и спроси пользователя."
    )


def loop_stop_note(key: str, count: int) -> str:
    """Пометка в тред при graceful stop: модель обязана увидеть, почему ход остановлен."""
    return (
        f"[СИСТЕМА] Ход остановлен: зацикливание — вызов {key} повторился {count} раз. "
        f"Не повторяй этот вызов. Продолжай с другого подхода или спроси пользователя."
    )