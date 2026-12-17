import os
import shutil
from pathlib import Path
from typing import Tuple
from langchain_core.tools import tool

from ..config import config
from ..utils import context as ctx
from ..utils import sandbox
from ..utils.sandbox import SandboxError

# Единая рабочая директория (из config) = папка, откуда запущен агент
WORK_DIR = config.WORK_DIR

# Кэш для file_exists: если файл не найден N раз подряд — предупреждаем модель
_file_exists_cache: dict = {}  # {path: count}

# Кэш повторов read_file: {(путь, mtime_ns, размер, start, end): count}.
# Модель видит в окне свёрнутый вывод ([микро-компакт]) и читает то же место
# заново, хотя данные уже были получены. Повтор неизменённого диапазона
# не даёт новой информации — предупреждаем, а затем отказываем.
_read_repeat_cache: dict = {}

# Покрытие файла за текущий ход: {(путь, mtime_ns, размер): [(start, end), ...]}.
# Ловит «карусель» со сдвигом диапазона: 40–77 → 40–78 → 39–78 — точный отпечаток
# каждый раз новый, а прочитанное место одно и то же. Храним интервалы строк,
# чтобы новый диапазон считался повтором только при высоком перекрытии
# (READ_PATH_OVERLAP_PERCENT): порционное чтение новых участков не блокируется.
_read_coverage: dict = {}
_read_path_counts: dict = {}
# Предупреждение о рассинхроне MAX_READ_CHARS и потолка вывода печатаем один раз
_warned_read_budget = False


def _warn_read_budget(requested: int, effective: int) -> None:
    """Однократное предупреждение: MAX_READ_CHARS больше потолка одного вывода."""
    global _warned_read_budget
    if _warned_read_budget:
        return
    _warned_read_budget = True
    print(f"⚠️ MAX_READ_CHARS={requested} больше потолка одного вывода ({effective} симв.): "
          f"read_file отдаёт не больше {effective} симв. — иначе результат молча срезался бы.")


def reset_read_cache() -> None:
    """Сброс кэша повторов read_file (тесты, смена рабочей папки)."""
    _read_repeat_cache.clear()
    _read_coverage.clear()
    _read_path_counts.clear()
    _file_exists_cache.clear()


def _read_fingerprint(file_path, start: int, end: int):
    """Ключ повтора: путь + mtime/размер (файл не менялся) + запрошенный диапазон."""
    try:
        st = file_path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = (0, 0)
    return (str(file_path).lower(), *stamp, start, end)


def _repeat_note(count: int, path: str, start: int, end: int) -> str:
    """Предупреждение о повторном чтении неизменённого диапазона."""
    rng = f"{start}–{end}" if end else f"с {start}"
    return (f"\n⚠️ Повторное чтение того же места (раз {count}): '{path}', строки {rng}. "
            f"Файл не менялся с прошлого чтения — новых данных этот вызов не даёт. "
            f"Работай с тем, что уже прочитано (даже если вывод свёрнут пометкой "
            f"контекста), либо читай ДРУГОЙ диапазон, либо меняй файл.")


def _forget_reads(file_path) -> None:
    """
    Сброс кэша повторов для файла после записи/правки.

    mtime+размер обычно меняются, но перезапись тем же объёмом в пределах
    одной наносекунды дала бы «тот же» отпечаток — поэтому инвалидируем явно.
    Сбрасываем и покрытие строк: после правки перечитывать законно.
    """
    prefix = str(file_path).lower()
    for key in [k for k in _read_repeat_cache if k[0] == prefix]:
        _read_repeat_cache.pop(key, None)
    for key in [k for k in _read_coverage if k[0] == prefix]:
        _read_coverage.pop(key, None)
    for key in [k for k in _read_path_counts if k[0] == prefix]:
        _read_path_counts.pop(key, None)


def _merge_spans(spans: list) -> list:
    """Склеивает пересекающиеся/смежные интервалы строк."""
    out = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _overlap_percent(spans: list, start: int, end: int) -> int:
    """Сколько процентов диапазона [start, end] уже покрыто spans."""
    total = end - start + 1
    if total <= 0:
        return 0
    covered = 0
    for a, b in _merge_spans(spans):
        lo, hi = max(a, start), min(b, end)
        if hi >= lo:
            covered += hi - lo + 1
    return int(100 * min(covered, total) / total)


def read_text_auto(path) -> Tuple[str, str]:
    """
    Читает текстовый файл, автоматически определяя кодировку:
    utf-8 (с BOM или без), затем config.FALLBACK_ENCODINGS, в конце utf-8 с заменой символов.
    Возвращает (текст, использованная кодировка).
    """
    data = Path(path).read_bytes()
    for enc in ["utf-8-sig", *config.FALLBACK_ENCODINGS]:
        try:
            return data.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace"), "utf-8 (replace)"


def _dominant_eol(path) -> str:
    """Return the prevailing line ending of a file (CRLF or LF), empty if unknown."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return ""
    crlf = raw.count(b"\r\n")
    lf = raw.count(b"\n") - crlf
    if crlf == 0 and lf == 0:
        return ""
    return "\r\n" if crlf >= lf else "\n"



def _match_eol(content: str, eol: str) -> str:
    """Normalize content line endings to eol (LF when eol is empty)."""
    lf = content.replace("\r\n", "\n")
    return lf.replace("\n", "\r\n") if eol == "\r\n" else lf


def _chunk_note(content: str) -> str:
    """Подсказка дробить большой content: он целиком остаётся в истории диалога."""
    limit = config.MAX_WRITE_CHUNK
    if len(content) <= limit:
        return ""
    return (f" ⚠️ {len(content)} симв. одним вызовом (ориентир {limit}). "
            f"Этот объём занимает контекст — большие файлы пиши частями через append_file.")


# Служебные пометки окна контекста (utils/context.py). Модель видит их в собственной
# истории: аргумент большой записи сворачивается в строку вида "[CONTEXT-TRIM] …".
# Если она вернёт этот вызов с тем же аргументом, пометка физически станет содержимым
# файла (реальный инцидент), поэтому запись такого payload отклоняется.
# Сравнение по ПРЕФИКСУ, а не по вхождению: литерал тега в середине файла (правка
# самого context.py, тесты, README) записывать не мешает.
_CTX_MARKERS = (ctx.TRIM_TAG, ctx.COMPACT_TAG, ctx.COMPRESS_TAG, ctx.DROP_TAG, *ctx.LEGACY_TRIM_TAGS)


def _looks_like_context_marker(text) -> bool:
    """True, если payload начинается со служебной пометки окна контекста."""
    s = str(text or "").lstrip()
    return any(s.startswith(m) for m in _CTX_MARKERS)


def _context_marker_error(key: str, path: str) -> str:
    return (f'❌ Файл не изменён: аргумент «{key}» начинается со служебной пометки окна '
            f'контекста ({_CTX_MARKERS[0]}…), а не с содержимого. Такое значение пришло из '
            f'свёрнутой истории вызовов и не является текстом файла. Перечитай файл через '
            f'read_file("{path}") и работай с реальным содержимым; большой объём пиши '
            f'частями через append_file.')


# --- Функции для работы с каталогами ---
@tool
def list_dir(path: str = "") -> str:
    """
    Возвращает список элементов директории с указанием типа: файл или папка.
    Возвращает строку с результатом или сообщение об ошибке.
    """
    try:
        dir_path = sandbox.resolve_read(path, tool="list_dir")
    except SandboxError as e:
        return f"❌ {e}"
    
    # Проверяем существование директории
    if not os.path.exists(dir_path):
        return f"❌ Директория не найдена: '{path}'"
    
    if not os.path.isdir(dir_path):
        return f"❌ Путь не является директорией: '{path}'"
    
    print(f"📁 Список папок и файлов в: {path}")
    
    try:
        items = []
        for name in os.listdir(dir_path):
            item_path = os.path.join(dir_path, name)
            item_type = "📁" if os.path.isdir(item_path) else "📄"
            items.append(f"{item_type} {name}")
        
        if not items:
            return f"📁 Директория '{path}' пуста"
        
        limit = config.MAX_LIST_ITEMS
        result = f"Содержимое '{path}':\n" + "\n".join(items[:limit])
        if len(items) > limit:
            result += f"\n…и ещё {len(items) - limit} позиций (всего {len(items)}). Уточни путь."
        return result
        
    except PermissionError as e:
        # Отказ песочницы обработан выше; сюда приходят только права ОС на папку
        return f"❌ Нет прав на чтение директории: '{path}' ({e})"
    except Exception as e:
        return f"❌ Ошибка при чтении директории: {str(e)}"

@tool
def create_dir(path: str):
    """Создает директорию."""
    try:
        dir_path = sandbox.resolve_write(path, tool="create_dir")
    except SandboxError as e:
        return f"❌ {e}"
    if dir_path.exists():
        if dir_path.is_dir():
            return f"❌ Директория уже существует: '{path}'"
    dir_path.mkdir(parents=True, exist_ok=True)
    return f'✅ Директория успешно создана: {dir_path}'

@tool
def delete_dir(path: str):
    """Удаляет директорию."""
    try:
        dir_path = sandbox.resolve_write(path, tool="delete_dir")
    except SandboxError as e:
        return f"❌ {e}"
    if not dir_path.exists():
        return f"❌ Директория не найдена: '{path}'"
    if sandbox.is_root(dir_path):
        return "❌ Нельзя удалить рабочую директорию (корень доступа)"
    # Служебная папка агента закрыта даже при SANDBOX_MODE=off: её удаление —
    # не задача проекта, а потеря собственного состояния (ключи, чекпоинты, память).
    if sandbox.is_service_dir(dir_path):
        print(f"⛔ delete_dir: попытка удалить служебную папку: {dir_path}")
        return (f"❌ Нельзя удалить служебную папку агента: '{dir_path}' "
                f"(в ней .env, чекпоинты, база знаний, логи). Если её правда нужно "
                f"снести — сделай это вручную вне агента.")
    shutil.rmtree(dir_path)
    return f'✅ Директория успешно удалена {dir_path}'

# --- Функции для работы с файлами ---
@tool
def read_file(path: str, start_line: int = 0, end_line: int = 0, encoding: str = "") -> str:
    """
    Читает текстовый файл целиком или диапазон строк.
    start_line/end_line — номера строк, 1-based, включительно; 0 = без границы.
    Без границ файл отдаётся ЦЕЛИКОМ, если он не больше MAX_READ_LINES строк и
    влезает в символьный бюджет (config._read_char_budget); иначе — первые
    MAX_READ_LINES строк с подсказкой, с какой строки продолжать.
    Возвращает строки с номерами и подсказку, как читать дальше.
    Кодировка определяется автоматически (utf-8, затем запасные).
    """
    try:
        file_path = sandbox.resolve_read(path, tool="read_file")
    except SandboxError as e:
        return f"❌ {e}"

    if not os.path.exists(file_path):
        return f"❌ Файл не найден: '{path}'"

    if os.path.isdir(file_path):
        return f"❌ Путь является директорией, а не файлом: '{path}'"

    print(f"📄 Чтение файла: {path}")
    try:
        if encoding:
            text = file_path.read_text(encoding=encoding)
        else:
            text, _ = read_text_auto(file_path)
    except Exception as e:
        return f"❌ Ошибка чтения файла '{path}': {e}"

    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return f"Файл '{path}' пуст (0 строк)"

    s = start_line if start_line and start_line > 0 else 1
    # Бюджет одного чтения ограничен потолком одного вывода: иначе результат
    # молча срежет _clip_tool_outputs, и модель примет огрызок за весь диапазон.
    budget = config._read_char_budget
    if config.MAX_READ_CHARS > budget:
        _warn_read_budget(config.MAX_READ_CHARS, budget)

    # Быстрый путь «файл целиком»: без явных границ и при влезающем размере
    # (в строки и символы) отдаём весь файл одним вызовом — это и есть ответ на
    # «модель читает большой файл по частям, хотя он помещается в окно».
    # Накладные расходы («N: » перед каждой строкой и заголовок) вычитаем из бюджета.
    overhead = 7 * total + 300
    whole_file = (not end_line or end_line <= 0) and total <= config.MAX_READ_LINES
    whole_file = whole_file and len(text) + overhead <= budget

    if end_line and end_line > 0:
        e = min(end_line, total)
    elif whole_file:
        e = total
    else:
        e = min(s + config.MAX_READ_LINES - 1, total)

    if s > total:
        return f"⚠️ start_line={s} за концом файла (всего {total} строк)"

    # Защита от «карусели со сдвигом диапазона»: тот же неизменённый файл, другой
    # (но почти полностью уже прочитанный) диапазон. Точный отпечаток ниже такой
    # вызов не ловит — 40–77 и 40–78 это разные ключи. Здесь повтор считается по
    # ПЕРЕКРЫТИЮ с уже прочитанным: READ_PATH_WARN-е — предупреждение,
    # READ_PATH_BLOCK-е — отказ. Новые участки файла читаются свободно.
    cover_key = _read_fingerprint(file_path, 0, 0)[:3]
    spans = _read_coverage.setdefault(cover_key, [])
    is_repeat = bool(spans) and _overlap_percent(spans, s, e) >= config.READ_PATH_OVERLAP_PERCENT
    # Номер чтения этого места, включая первое: 2 = первый повтор (как READ_REPEAT_*).
    pcount = 1
    if is_repeat:
        pcount = max(_read_path_counts.get(cover_key, 0), 1) + 1
        _read_path_counts[cover_key] = pcount
        if config.READ_PATH_BLOCK and pcount >= config.READ_PATH_BLOCK:
            print(f"⛔ read_file: повтор прочитанного места ({pcount}x): {path} {s}-{e}")
            return (f"⛔ Не читаю: '{path}', строки {s}–{e} уже прочитаны (повтор #{pcount} "
                    f"со сдвигом границ), файл не менялся. Содержимое этого места уже "
                    f"получено в этом ходе и лежит в контексте (возможно, свёрнуто пометкой "
                    f"[микро-компакт]). Это НЕ потеря данных. Переходи к действию "
                    f"(write_file/edit_file/append_file) или читай участок, который ещё не "
                    f"прочитан. Повторно этот файл не открою.")
    spans.append((s, e))
    _read_coverage[cover_key] = _merge_spans(spans)

    # Защита от «карусели чтения»: тот же файл + тот же диапазон + файл не менялся.
    fingerprint = _read_fingerprint(file_path, s, e)
    repeats = _read_repeat_cache.get(fingerprint, 0) + 1
    _read_repeat_cache[fingerprint] = repeats
    block_at = config.READ_REPEAT_BLOCK
    if block_at and repeats >= block_at:
        print(f"⛔ read_file: повтор неизменённого диапазона ({repeats}x): {path} {s}-{e}")
        return (f"⛔ Не читаю повторно: '{path}', строки {s}–{e} уже читались "
                f"{repeats} раз(а), файл с тех пор не менялся. Содержимое этого диапазона "
                f"уже было получено в этом ходе — оно в контексте (возможно, свёрнуто "
                f"пометкой [микро-компакт], но данные получены). Действуй по тому, что "
                f"есть: правь файл (edit_file/append_file) или читай ДРУГОЙ диапазон "
                f"(read_file с другими start_line/end_line). Тот же вызов результата не даст."
                + (_repeat_note(repeats, path, s, e) if repeats > block_at else ""))

    # Символьный бюджет: защита от файлов с очень длинными строками (минифицированный код).
    # budget посчитан выше (config._read_char_budget) — не больше потолка одного вывода.
    parts = []
    used = 0
    shown_to = s - 1
    for i, ln in enumerate(lines[s - 1:e], start=s):
        row = f"{i}: {ln}"
        if len(row) > budget:
            row = row[:budget] + f"…[строка {i} обрезана, всего {len(ln)} симв.]"
        if parts and used + len(row) + 1 > budget:
            parts.append(f"…[достигнут лимит {budget} симв. Продолжение: read_file(path, start_line={i})]")
            break
        parts.append(row)
        used += len(row) + 1
        shown_to = i

    if shown_to >= total:
        header = f"Файл '{path}': {total} строк (файл целиком, {len(text)} симв.)"
        if s > 1:
            header = f"Файл '{path}': всего {total} строк, показано {s}–{shown_to} (до конца файла)"
    else:
        rest = len("\n".join(lines[shown_to:]))
        header = (f"Файл '{path}': всего {total} строк, показано {s}–{shown_to}. "
                  f"Осталось {total - shown_to} строк (~{rest} симв.) — "
                  f"Дальше: read_file(path, start_line={shown_to + 1})")
    result = header + "\n" + "\n".join(parts)
    if config.READ_PATH_WARN and pcount >= config.READ_PATH_WARN:
        result += (f"\n⚠️ Это уже прочитанное место файла (повтор #{pcount} со сдвигом "
                   f"границ). Новых данных вызов не даёт — переходи к действию или читай "
                   f"непрочитанный участок. Следующий такой повтор будет отклонён.")
    if config.READ_REPEAT_WARN and repeats >= config.READ_REPEAT_WARN:
        result += _repeat_note(repeats, path, s, e)
    return result

@tool
def write_file(path: str, content: str, overwrite: bool = False, confirm: bool = False):
    """
    Записывает файл в рабочую директорию.
    Если файл существует и overwrite=False — выбрасывает ошибку.
    При APPROVE_FILES=true требует подтверждения человека: первый вызов без
    confirm=True возвращает «⏸️ Требуется подтверждение», повторить с confirm=True
    можно только после ответа пользователя (паттерн close_item).
    """
    try:
        file_path = sandbox.resolve_write(path, tool="write_file")
    except SandboxError as e:
        return f"❌ {e}"
    if _looks_like_context_marker(content):
        print(f"⛔ write_file: content — пометка окна контекста, запись отклонена: {path}")
        return _context_marker_error("content", path)

    if file_path.exists() and not overwrite:
        return f"❌ Файл уже существует: '{path}'. Используй overwrite=True для перезаписи"

    # Approval: если включён — просим пользователя подтвердить (паттерн close_item).
    # До побочных эффектов: отказ не должен создавать директории.
    if config.APPROVE_FILES and not confirm:
        preview = content[:80] + ("…" if len(content) > 80 else "")
        return (f"⏸️ Требуется подтверждение. Запись файла: {path}\n"
                f"Содержимое: {preview}\n"
                f"Спроси пользователя и повтори вызов с confirm=True, если он подтвердил.")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"📄 Запись файла: {path}")
    eol = _dominant_eol(file_path)
    try:
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            f.write(_match_eol(content, eol))
            print(f"📄 Файл записан: {path}")
        _forget_reads(file_path)
        return f'✅ Файл успешно записан' + _chunk_note(content)
    except Exception as e:
        # Подробная ошибка: модель должна понять, почему файл не создаётся
        error_details = str(e)
        if "PermissionError" in type(e).__name__ or "permission" in error_details.lower():
            return (f"❌ Не удалось записать файл: {path}. Причина: нет прав на запись. "
                    f"Проверь: 1) права на папку {file_path.parent}, 2) диск не переполнен, "
                    f"3) файл не заблокирован другим процессом.")
        elif "FileNotFoundError" in type(e).__name__:
            return (f"❌ Не удалось записать файл: {path}. Причина: папка не найдена. "
                    f"Проверь, что путь {file_path.parent} существует.")
        else:
            return (f"❌ Не удалось записать файл: {path}. Причина: {error_details}. "
                    f"Проверь: 1) права на запись, 2) путь существует, 3) диск не переполнен.")

@tool
def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False,
              confirm: bool = False) -> str:
    """
    Точечно заменяет old_text на new_text в существующем файле (поиск по содержимому).
    Безопаснее полной перезаписи при малом лимите ответа модели.
    replace_all=False требует, чтобы old_text встречался ровно один раз.
    При APPROVE_FILES=true требует подтверждения человека (confirm=True после ответа).
    """
    try:
        file_path = sandbox.resolve_write(path, tool="edit_file")
    except SandboxError as e:
        return f"❌ {e}"
    if not file_path.exists():
        return f"❌ Файл не найден: '{path}'"
    if file_path.is_dir():
        return f"❌ Это директория, а не файл: '{path}'"
    if not old_text:
        return "❌ old_text пуст — для создания файла используй write_file/append_file"
    for key, value in (("new_text", new_text), ("old_text", old_text)):
        if _looks_like_context_marker(value):
            print(f"⛔ edit_file: {key} — пометка окна контекста, правка отклонена: {path}")
            return _context_marker_error(key, path)

    text, enc = read_text_auto(file_path)
    count = text.count(old_text)
    # Model EOL (usually LF) may differ from file EOL (CRLF):
    # try the mirrored version so a valid edit is not reported as missing.
    if count == 0:
        o = old_text.replace("\r\n", "\n").replace("\n", "\r\n")
        n = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
        if text.count(o):
            old_text, new_text, count = o, n, text.count(o)
        else:
            o = old_text.replace("\r\n", "\n")
            n = new_text.replace("\r\n", "\n")
            if text.count(o):
                old_text, new_text, count = o, n, text.count(o)
    if count == 0:
        return f"❌ Фрагмент не найден в '{path}'. Прочитай файл и уточни old_text (точное совпадение)."
    if count > 1 and not replace_all:
        return (f"❌ Фрагмент встречается {count} раз. Добавь больше контекста в old_text "
                f"или поставь replace_all=True.")

    # Approval: если включён — просим пользователя подтвердить (паттерн close_item)
    if config.APPROVE_FILES and not confirm:
        preview = old_text[:80] + ("…" if len(old_text) > 80 else "")
        return (f"⏸️ Требуется подтверждение. Правка файла: {path}\n"
                f"Заменю: {preview}\n"
                f"На: {new_text[:80] + ('…' if len(new_text) > 80 else '')}\n"
                f"Спроси пользователя и повтори вызов с confirm=True, если он подтвердил.")

    new_content = text.replace(old_text, new_text)
    raw = file_path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    base_enc = (enc or "utf-8").split()[0]
    if base_enc in ("utf-8-sig", "utf-8"):
        enc_out = "utf-8-sig" if has_bom else "utf-8"
    elif base_enc in ("cp1251", "cp1252", "latin-1", "ascii"):
        enc_out = base_enc
    else:
        enc_out = "utf-8"
    try:
        with open(file_path, "w", encoding=enc_out, newline="") as f:
            f.write(new_content)
    except Exception as e:
        return f"❌ Ошибка записи '{path}': {e}"

    _forget_reads(file_path)
    n = count if replace_all else 1
    print(f"✏️ Отредактирован файл: {path}")
    return f"✅ Заменено фрагментов: {n} в '{path}'"

@tool
def append_file(path: str, content: str, confirm: bool = False) -> str:
    """
    Дописывает content в конец файла (создаёт файл, если его нет).
    Используется для построения больших файлов по частям, когда весь файл
    не помещается в один ответ модели.
    При APPROVE_FILES=true требует подтверждения человека (confirm=True после ответа).
    """
    try:
        file_path = sandbox.resolve_write(path, tool="append_file")
    except SandboxError as e:
        return f"❌ {e}"
    if _looks_like_context_marker(content):
        print(f"⛔ append_file: content — пометка окна контекста, запись отклонена: {path}")
        return _context_marker_error("content", path)

    # Approval: если включён — просим пользователя подтвердить (паттерн close_item)
    if config.APPROVE_FILES and not confirm:
        preview = content[:80] + ("…" if len(content) > 80 else "")
        return (f"⏸️ Требуется подтверждение. Допись в файл: {path}\n"
                f"Содержимое: {preview}\n"
                f"Спроси пользователя и повтори вызов с confirm=True, если он подтвердил.")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existed = file_path.exists()
        eol = _dominant_eol(file_path)
        with open(file_path, "a", encoding="utf-8", newline="") as f:
            f.write(_match_eol(content, eol))
        # Подсчёт строк через with: прежний open() без контекста оставлял
        # дескриптор висеть до GC и на Windows держал файл заблокированным.
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            total = sum(1 for _ in f)
        _forget_reads(file_path)
        print(f"📄 Append в файл: {path}")
        action = "дописано в" if existed else "создан и записан"
        return f"✅ Файл {action}: '{path}' (теперь ~{total} строк)" + _chunk_note(content)
    except Exception as e:
        return f"❌ Ошибка дописи '{path}': {e}"

@tool
def delete_file(path: str):
    """Удаляет файл."""
    try:
        file_path = sandbox.resolve_write(path, tool="delete_file")
    except SandboxError as e:
        return f"❌ {e}"
    if file_path.exists():
        try:
            file_path.unlink()
            print(f"🗑️ Файл удалён: {path}")
            return f'✅ Файл успешно удалён'
        except Exception as e:
            return f"❌ Ошибка при удалении файла: {str(e)}"
    else:
        return f"❌ Файл не найден: '{path}'"

@tool
def copy_file(path: str, pathto: str):
    """Копирует файл из path в pathto (источник остаётся на месте)."""
    try:
        src = sandbox.resolve_read(path, tool="copy_file")
        dst = sandbox.resolve_write(pathto, tool="copy_file")
    except SandboxError as e:
        return f"❌ {e}"
    if not src.exists():
        return f"❌ Файл не найден: '{path}'"
    if src.is_dir():
        return f"❌ Это директория, а не файл: '{path}'"
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"📄 Файл скопирован: {path} -> {pathto}")
        return f"✅ Файл скопирован: '{path}' -> '{pathto}'"
    except Exception as e:
        return f"❌ Ошибка при копировании файла: {str(e)}"

@tool
def file_exists(path: str):
    """
    Проверяет, существует ли файл.
    Возвращает True, если файл существует и это именно файл (не папка).
    """
    try:
        file_path = sandbox.resolve_read(path, tool="file_exists")
    except SandboxError as e:
        return f"❌ {e}"
    # Ключ — нормализованный resolved-путь: «a.py», «./a.py» и «A.PY» на Windows
    # это одна и та же запись. С сырым path счётчик повторов рассыпался на
    # несколько ключей, и предупреждение на 3-й раз не появлялось никогда.
    key = str(file_path)
    if file_path.exists():
        if file_path.is_file():
            print(f"📄 Файл найден: {path}")
            # Сбрасываем кэш, если файл найден
            _file_exists_cache.pop(key, None)
            return f'✅ Файл существует'
    
    # Файл не найден — увеличиваем счётчик
    count = _file_exists_cache.get(key, 0) + 1
    _file_exists_cache[key] = count
    
    if count >= 3:
        # Предупреждаем модель: файл не появляется после write_file
        return (f"❌ Файл не найден: '{path}' (повторный запрос, {count} раз). "
                f"Если ты только что вызвал write_file для этого файла — проверь, "
                f"что write_file вернул успех. Если write_file вернул ошибку — "
                f"прочитай её внимательно. Если файл всё равно не появляется — "
                f"попробуй создать его через run_command (echo > file) или проверь права.")
    else:
        return f"❌ Файл не найден: '{path}'"

@tool
def dir_exists(path: str):
    """
    Проверяет, существует ли директория.
    Возвращает True, если путь указывает на существующую папку.
    """
    try:
        dir_path = sandbox.resolve_read(path, tool="dir_exists")
    except SandboxError as e:
        return f"❌ {e}"
    if dir_path.exists():
        if dir_path.is_dir():
            print(f"📁 Директория найдена: {path}")
            return f'✅ Директория существует'

    return f"❌ Директория не найдена: '{path}'"

@tool
def pwd():
    """
    Получить путь к текущей рабочей директории и границы доступа к файлам.
    """
    if not sandbox.enabled():
        return f"{WORK_DIR}\nПесочница выключена (SANDBOX_MODE=off): доступ без ограничений."
    rw, ro = sandbox.roots()
    lines = [f"Рабочая папка: {rw[0]}"]
    extra = [f"{p} (чтение+запись)" for p in rw[1:]] + [f"{p} (только чтение)" for p in ro]
    if extra:
        lines.append("Дополнительно открыто: " + "; ".join(extra))
    lines.append("Вне этих корней чтение и запись запрещены (и через run_command тоже).")
    return "\n".join(lines)

