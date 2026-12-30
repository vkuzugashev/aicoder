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


# Вызовы, которые МЕНЯЮТ состояние проекта. Только они считаются «прогрессом»
# для детектора: другое чтение/поиск/команда прогрессом не являются —
# именно на этом ломалась детекция (read_file(a) → read_file(b) → read_file(a)
# выглядело как «прогресс», хотя файл не менялся ни разу).
_MUTATING_TOOLS = frozenset({
    "write_file", "append_file", "edit_file", "replace_in_file",
    "delete_file", "delete_dir", "create_dir", "copy_file", "move_file",
    "start_item", "complete_plan_step", "close_item", "set_item_status",
    "update_state_section", "init_project_state",
    "npm_install", "npm_build",
})

# read_file БЕЗ границ (end_line=0) возвращает не более первых MAX_READ_LINES строк,
# а не «весь файл». read_span отдаёт для такого вызова sentinel (1, 10**9) — если
# записать его в покрытие detect_reread как есть, первое «ознакомительное» чтение
# большого файла отравляет покрытие (1, 10**9), и любое последующее порционное
# чтение того же файла перекрывает «весь файл» → ложный повтор. Поэтому sentinel
# каппится до реального максимума no-bounds чтения: (start, start + no_bounds_max - 1).
_NO_BOUNDS_SENTINEL = 10 ** 9
DEFAULT_NO_BOUNDS_MAX_LINES = 400


def _cap_no_bounds_span(span: Optional[tuple], no_bounds_max: int) -> Optional[tuple]:
    """Для no-bounds чтения (end = sentinel) ограничивает покрытие реально показываемым
    максимумом; явные диапазоны (включая большие) не трогает."""
    if span is None:
        return None
    start, end = span
    if end >= _NO_BOUNDS_SENTINEL:
        end = start + no_bounds_max - 1
    return start, end


def is_mutating(name: str) -> bool:
    """True, если вызов инструмента меняет состояние (write/edit/план/сборка)."""
    return str(name or "").strip().lower() in _MUTATING_TOOLS


# Ключи аргументов, по которым вызов узнаётся в краткой сводке
_TAIL_ARG_KEYS = ("path", "command", "query", "item_id", "section", "ref")


def describe_tail(calls: List[Dict[str, str]], limit: int = 12) -> str:
    """
    Короткая сводка последних вызовов для лога: `read_file(v1.cs:40-199)`.

    Нужна для пост-анализа: по ней в логе видно «карусель» даже там, где
    детектор промолчал (например, при нестандартном пороге/окне).
    """
    if not calls:
        return ""
    tail = calls[-limit:] if limit and limit > 0 else list(calls)
    parts = []
    for c in tail:
        name = str(c.get("name", "") or "?")
        args = c.get("args") if isinstance(c.get("args"), dict) else {}
        shown = ""
        for key in _TAIL_ARG_KEYS:
            value = args.get(key)
            if value not in (None, "", 0, False):
                shown = str(value)
                if "/" in shown or "\\" in shown:
                    shown = shown.replace("\\", "/").rsplit("/", 1)[-1]
                if len(shown) > 40:
                    shown = shown[:40]
                break
        start, end = args.get("start_line"), args.get("end_line")
        rng = f":{start}-{end}" if start or end else ""
        parts.append(f"{name}({shown}{rng})" if (shown or rng) else f"{name}()")
    return " → ".join(parts)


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

    «Прогресс» — вызов, который МЕНЯЕТ состояние (write_file/edit_file/план/сборка;
    см. `is_mutating`). Обычное чтение/поиск прогрессом не считается: модель,
    которая читает a → b → a → b, ничего не меняет и просто ходит по кругу.
    Если между двумя одинаковыми run_command есть edit_file — это НЕ зацикливание
    (модель что-то меняет и перепроверяет: тест → фикс → тест → фикс → тест).

    Также ловит **паттерны**:
      * пары: A → B → A → B → A → B (write_file → file_exists);
      * «карусель» любого периода p=2..6: A → B → C → D → A → B → C → D → A → B → C → D.
        Именно так выглядел реальный инцидент: модель крутила 4 диапазона
        read_file одного файла, и ни один ключ не повторялся threshold раз подряд.

    calls — список {"name": str, "args": dict} в хронологическом порядке
    (последний — самый свежий). Пустой список / threshold < 2 / window < 1 → None.
    """
    if not calls or threshold < 2 or window < 1:
        return None
    recent = calls[-window:]
    keys = [call_key(c.get("name", ""), c.get("args", {})) for c in recent]
    # Группируем индексы по ключу
    by_key: Dict[str, List[int]] = {}
    for i, key in enumerate(keys):
        by_key.setdefault(key, []).append(i)
    # Детекция «карусели»: период p=2..6, повторённый >= threshold раз подряд.
    # p=2 — пары (write_file → file_exists), p=3..6 — реальный инцидент:
    # модель крутила 4 разных диапазона read_file, и ни один ключ не встречался
    # threshold раз подряд, поэтому прежняя детекция молчала.
    # Проверяем ДО одиночных ключей: в чистой карусели каждый ключ встречается
    # ровно threshold раз, и одиночная проверка вернула бы один ключ вместо
    # описания всего цикла «A → B → C → D».
    for p in range(2, 7):
        if len(keys) < p * threshold:
            continue
        tail = keys[-(p * threshold):]
        if all(tail[i] == tail[i + p] for i in range(len(tail) - p)):
            # Прогресс внутри карусели — не цикл: если хотя бы один вызов
            # периода МЕНЯЕТ состояние (write/edit/append/…), модель работает
            # (правка → проверка → правка → проверка), а не ходит по кругу.
            # Без этой проверки легитимный цикл отладки edit → test → edit → test
            # с одинаковыми аргументами (одна и та же правка, повторная проверка)
            # ошибочно останавливался.
            if any(is_mutating(c.get("name", "")) for c in recent[-p:]):
                continue
            return " → ".join(tail[:p])
    # Одиночные ключи: >= threshold вхождений без прогресса между ними.
    # Мутирующий вызов (write/edit/append/…) — это прогресс, а не зацикливание:
    # модель правит файл и перепроверяет (edit → test → edit → test с одной и той
    # же правкой). Исключение: если все вхождения подряд (без вызовов между ними)
    # — чистое зацикливание (одна и та же правка 3 раза без проверки).
    for key, indices in by_key.items():
        if len(indices) < threshold:
            continue
        last_n = indices[-threshold:]
        first_idx, last_idx = last_n[0], last_n[-1]
        # Прогресс есть, если между ними был вызов, МЕНЯЮЩИЙ состояние
        has_progress = any(
            is_mutating(recent[i].get("name", ""))
            for i in range(first_idx, last_idx + 1)
            if keys[i] != key
        )
        if has_progress:
            continue
        # Без прогресса: мутирующий ключ — цикл только если все вхождения подряд
        # (чистое зацикливание); с другими вызовами между ними — модель работает.
        if is_mutating(key.split(" ", 1)[0] if " " in key else key):
            if last_idx - first_idx == len(last_n) - 1:
                return key
            continue
        # Не-мутирующий ключ без прогресса — зацикливание
        return key
    return None


def _is_cycle(key: str) -> bool:
    """Ключ описывает цикл из нескольких вызовов («A → B → C»), а не один вызов."""
    return " → " in str(key or "")


# ===== Повторное чтение файла (карусель со сдвигом диапазона) =====
# Ключ вызова `call_key` включает start_line/end_line, поэтому чтение одного и того
# же файла с чуть сдвинутыми границами (40–77 → 40–78 → 39–78 → 78–199 …) каждый раз
# даёт НОВЫЙ ключ и не ловится ни `detect_loop`, ни кэшем повторов read_file.
# Реальный инцидент: ~270 чтений одного файла за час, сдвиг на 1–2 строки, ноль
# правок. Здесь повтор считается по ПУТИ и ПОКРЫТИЮ строк, без учёта точных границ.

# Аргументы, задающие файл (path — у read_file, dir — на всякий случай у других)
_READ_ARG_KEYS = ("path", "dir")


def _call_path(call: Dict) -> str:
    """Путь из аргументов вызова (в нижнем регистре), либо пустая строка."""
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    for key in _READ_ARG_KEYS:
        value = args.get(key)
        if value:
            return str(value).strip().lower()
    return ""


def _as_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def merge_ranges(ranges: List[tuple]) -> List[tuple]:
    """Склеивает пересекающиеся/смежные интервалы строк: [(1,10),(5,20)] → [(1,20)]."""
    out: List[tuple] = []
    for start, end in sorted(ranges):
        if out and start <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def overlap_percent(ranges: List[tuple], start: int, end: int) -> int:
    """Сколько процентов диапазона [start, end] уже покрыто ranges."""
    if end < start:
        return 0
    total = end - start + 1
    covered = 0
    for a, b in merge_ranges(ranges):
        lo, hi = max(a, start), min(b, end)
        if hi >= lo:
            covered += hi - lo + 1
    return int(100 * min(covered, total) / total) if total > 0 else 0


def read_span(args: Dict) -> Optional[tuple]:
    """
    Диапазон строк, запрошенный read_file: (start, end), 1-based включительно.

    Без границ (или с end_line=0) — «весь доступный кусок»: считаем его как файл
    целиком (end = очень большое число), потому что такой вызов повторяет всё,
    что уже читалось раньше.
    """
    if not isinstance(args, dict):
        return None
    start = _as_int(args.get("start_line"))
    end = _as_int(args.get("end_line"))
    start = start if start > 0 else 1
    end = end if end > 0 else 10 ** 9
    if end < start:
        return None
    return start, end


def detect_reread(calls: List[Dict[str, str]], max_reads: int = 3,
                  overlap: int = 90, window: int = 0,
                  no_bounds_max: int = DEFAULT_NO_BOUNDS_MAX_LINES) -> Optional[str]:
    """
    Ловит повторные чтения ОДНОГО файла без правок — независимо от точных границ.

    Повтором считается чтение, диапазон которого уже покрыт ранее прочитанным
    более чем на `overlap` %. Порционное чтение НОВЫХ участков файла
    (1–200, 201–400, 401–600 …) не является повтором: покрытие каждого нового
    диапазона нулевое.

    read_file БЕЗ границ (end_line=0) возвращает не более первых `no_bounds_max`
    строк, а не весь файл. read_span отдаёт для такого вызова sentinel (1, 10**9);
    здесь он каппится до (start, start + no_bounds_max - 1), чтобы ознакомительное
    чтение большого файла не отравляло покрытие и порционное продолжение не
    ловилось как повтор. Явные диапазоны (в т.ч. большие) не каппятся.

    «Прогресс» — правка этого же файла (write/edit/append; см. is_mutating):
    после неё накопленное покрытие сбрасывается — файл изменился, перечитывать
    законно.

    Возвращает ключ `reread:<path>` при зацикливании, иначе None.
    `max_reads` — сколько ВСЕГО чтений файла (повторов + первое) считать циклом;
    window — смотреть только последние N вызовов (0 — все).
    """
    if not calls or max_reads < 2:
        return None
    recent = calls[-window:] if window and window > 0 else list(calls)
    covered: Dict[str, List[tuple]] = {}
    repeats: Dict[str, int] = {}
    for call in recent:
        name = str(call.get("name", "")).strip().lower()
        path = _call_path(call)
        if is_mutating(name) and path:
            covered.pop(path, None)      # файл изменился — покрытие недействительно
            repeats.pop(path, None)
            continue
        if name != "read_file" or not path:
            continue
        span = _cap_no_bounds_span(read_span(call.get("args") or {}), no_bounds_max)
        if span is None:
            continue
        start, end = span
        prev = covered.get(path, [])
        if prev and overlap_percent(prev, start, end) > overlap:
            repeats[path] = repeats.get(path, 0) + 1
        covered[path] = merge_ranges(prev + [(start, end)])
    # Первое чтение повтором не считается: цикл — это 1 + (max_reads − 1) повторов
    for path, count in repeats.items():
        if count >= max_reads - 1:
            return f"reread:{path}"
    return None


def reread_nudge(key: str, count: int) -> str:
    """Подталкивание при повторном чтении одного файла без правок."""
    path = str(key or "").split(":", 1)[-1]
    return (
        f"[СИСТЕМА] Ты читаешь один и тот же файл «{path}» повторно ({count} раз(а) "
        f"со сдвигом диапазона строк), не меняя его. Новых данных эти чтения не дают: "
        f"содержимое уже получено и лежит в контексте (возможно, свёрнуто пометкой "
        f"[микро-компакт]). Сделай следующий шаг одним из способов: "
        f"1) перестань читать и переходи к ДЕЙСТВИЮ (write_file/edit_file/append_file — "
        f"то, что требует задача); "
        f"2) если нужно ДРУГОЕ место файла — читай участок, который ещё не читал; "
        f"3) если данных достаточно — сформулируй вывод и закрой пункт. "
        f"Повторное чтение того же файла будет отклонено инструментом."
    )


def loop_nudge(key: str, count: int) -> str:
    """Текст подталкивания: модель видит, что зациклилась, и получает инструкцию."""
    if _is_cycle(key):
        return (
            f"[СИСТЕМА] Ты ходишь по кругу: одна и та же последовательность вызовов "
            f"повторилась {count} раз ({key}). Между повторами не было ни одной записи "
            f"или правки файла — то есть новых данных эти вызовы не дают. Остановись. "
            f"Используй то, что уже прочитано в этом контексте (даже если вывод свёрнут "
            f"пометкой [микро-компакт] — данные были получены). Пробуй ДРУГОЙ подход: "
            f"другая цель чтения, другой инструмент (search_codebase), либо сразу "
            f"изменение файла. Если задача не решается — остановись и спроси пользователя."
        )
    return (
        f"[СИСТЕМА] Ты повторяешь один и тот же вызов {count} раз: {key}. "
        f"Остановись. Объясни, что не получается, и попробуй ДРУГОЙ подход — "
        f"не повторяй этот вызов. Если данные уже есть в контексте — используй их, "
        f"не перечитывай. Если задача не решается — остановись и спроси пользователя."
    )


def loop_stop_note(key: str, count: int) -> str:
    """Пометка в тред при graceful stop: модель обязана увидеть, почему ход остановлен."""
    what = f"последовательность вызовов повторилась {count} раз" if _is_cycle(key) \
        else f"вызов {key} повторился {count} раз"
    return (
        f"[СИСТЕМА] Ход остановлен: зацикливание — {what} без изменений состояния. "
        f"Не повторяй этот вызов. Продолжай с другого подхода или спроси пользователя."
    )


def loop_ask_note(key: str, count: int) -> str:
    """
    Вопрос модели ПЕРЕД остановкой хода: подтвердить зацикливание или отклонить.

    Модель отвечает первой строкой LOOP=YES (застряла) / LOOP=NO (осознанно
    продолжает) — ответ решает, останавливать ход или дать продолжить.
    """
    what = (f"последовательность вызовов {key} повторилась {count} раз"
            if _is_cycle(key) else f"вызов {key} повторился {count} раз")
    return (
        f"[СИСТЕМА] Детектор зацикливания: {what}, "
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