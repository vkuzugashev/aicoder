"""
Детектор зацикливания: повторяющиеся вызовы инструментов в пределах одного хода.

Модель, «зацикленная» на одном действии (read_file → edit_file → ошибка →
read_file снова), тратит шаги графа впустую и упирается в RECURSION_LIMIT.
Детектор ловит петлю раньше: если один и тот же вызов (name + ВСЕ args)
повторяется LOOP_THRESHOLD раз в последних LOOP_WINDOW вызовах — сигнал на
подталкивание, при повторном зацикливании — graceful stop.

Чистая логика без зависимостей от графа: тестируется на списках вызовов.
"""
import json
from typing import Dict, List, Optional


def _normalize_value(value) -> str:
    """
    Нормализация значения аргумента для ключа.

    Скаляры (str/int/float/bool) — str(value).strip().
    Списки/словари — JSON-сериализация (stable, отсортированные ключи).
    None / "" — пустая строка (аргумент не участвует в ключе).
    """
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value).strip()
    # Списки, словари, вложенные структуры — JSON (stable)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def call_key(name: str, args: dict) -> str:
    """
    Нормализованный ключ вызова: name + ВСЕ args (в алфавитном порядке).

    read_file("src/x.go", start_line=1, end_line=200) и
    read_file("src/x.go", start_line=201, end_line=237) — РАЗНЫЕ ключи
    (порционное чтение не повтор).
    edit_file("src/x.go", old_text="A", new_text="B") и
    edit_file("src/x.go", old_text="C", new_text="D") — РАЗНЫЕ ключи
    (разные правки не повтор).
    edit_file("src/x.go", old_text="A", new_text="B") дважды — ОДИН ключ
    (настоящий повтор).
    search_codebase(queries=["foo"]) и search_codebase(queries=["bar"]) —
    РАЗНЫЕ ключи (разные запросы не повтор).
    read_file("src/x.go") без параметров — ключ только из name.
    """
    args = args if isinstance(args, dict) else {}
    parts = [str(name or "").strip().lower()]
    for key in sorted(args.keys()):
        value = _normalize_value(args.get(key))
        if value:
            parts.append(f"{key}={value}")
    return " ".join(parts)


def detect_loop(calls: List[Dict[str, str]], threshold: int, window: int) -> Optional[str]:
    """
    Смотрит последние `window` вызовов; если какой-то ключ встречается >= threshold
    раз **без прогресса** между ними — возвращает его (для сообщения), иначе None.

    «Прогресс» — любой вызов, отличный от повторяющегося. Если между двумя
    одинаковыми run_command есть edit_file/write_file — это НЕ зацикливание
    (модель что-то меняет и перепроверяет: тест → фикс → тест → фикс → тест).

    Также ловит **паттерны** (пары): A → B → A → B → A → B (write_file → file_exists).
    Если пара повторяется >= threshold раз подряд — это зацикливание.

    calls — список {"name": str, "args": dict} в хронологическом порядке
    (последний — самый свежий). Пустой список / threshold < 2 / window < 1 → None.
    """
    if not calls or threshold < 2 or window < 1:
        return None
    recent = calls[-window:]
    # Группируем индексы по ключу
    by_key: Dict[str, List[int]] = {}
    for i, c in enumerate(recent):
        key = call_key(c.get("name", ""), c.get("args", {}))
        by_key.setdefault(key, []).append(i)
    # Для каждого ключа с >= threshold вхождениями проверяем «прогресс»
    for key, indices in by_key.items():
        if len(indices) < threshold:
            continue
        # Берём последние threshold вхождений
        last_n = indices[-threshold:]
        # Проверяем, есть ли «прогресс» между ними:
        # если между first и last есть вызов с ДРУГИМ ключом — прогресс есть
        first_idx, last_idx = last_n[0], last_n[-1]
        has_progress = False
        for i in range(first_idx, last_idx + 1):
            c_key = call_key(recent[i].get("name", ""), recent[i].get("args", {}))
            if c_key != key:
                has_progress = True
                break
        # Если прогресса нет — зацикливание
        if not has_progress:
            return key
    # Детекция паттернов (пар): A → B → A → B → A → B
    # Ищем пары (i, i+1), которые повторяются >= threshold раз подряд
    for i in range(len(recent) - 1):
        key_a = call_key(recent[i].get("name", ""), recent[i].get("args", {}))
        key_b = call_key(recent[i + 1].get("name", ""), recent[i + 1].get("args", {}))
        if key_a == key_b:
            continue  # одинаковые вызовы уже обработаны выше
        # Считаем, сколько раз пара (A, B) повторяется подряд начиная с i
        count = 1
        j = i + 2
        while j + 1 < len(recent):
            key_c = call_key(recent[j].get("name", ""), recent[j].get("args", {}))
            key_d = call_key(recent[j + 1].get("name", ""), recent[j + 1].get("args", {}))
            if key_c == key_a and key_d == key_b:
                count += 1
                j += 2
            else:
                break
        if count >= threshold:
            # Возвращаем описание пары
            return f"{key_a} → {key_b}"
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


def loop_ask_note(key: str, count: int) -> str:
    """
    Вопрос модели ПЕРЕД остановкой хода: подтвердить зацикливание или отклонить.

    Модель отвечает первой строкой LOOP=YES (застряла) / LOOP=NO (осознанно
    продолжает) — ответ решает, останавливать ход или дать продолжить.
    """
    return (
        f"[СИСТЕМА] Детектор зацикливания: вызов {key} повторился {count} раз, "
        f"между повторами не было изменений (edit/write). Ход будет остановлен, "
        f"но сначала ответь строго в этом формате:\n"
        f"Первая строка: LOOP=YES (я застряла и не знаю, как продолжить) или "
        f"LOOP=NO (я осознанно продолжаю и сейчас объясню зачем).\n"
        f"Затем одной фразой: что ты пытаешься достичь этим вызовом.\n"
        f"Если LOOP=NO — сразу продолжай работу (вызывай инструменты), "
        f"не повторяя этот же вызов без изменений."
    )


def parse_loop_answer(text: str) -> Optional[str]:
    """
    Разбор ответа модели на вопрос о зацикливании.

    Ищет по строкам ответа маркер LOOP=YES / LOOP=NO (регистр, пробелы и
    двоеточия не важны). Возвращает "yes" / "no"; нет маркера или пустой
    текст → None (вызывающий код трактует консервативно, как "yes" — стоп).
    """
    if not text:
        return None
    for line in str(text).splitlines():
        # Регистр, пробелы и «:» вместо «=» не важны: "loop = yes" == "LOOP=YES"
        compact = line.replace(" ", "").replace("\t", "").replace(":", "=").upper()
        if compact.startswith("LOOP=YES"):
            return "yes"
        if compact.startswith("LOOP=NO"):
            return "no"
    return None