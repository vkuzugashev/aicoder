import os
import shutil
from pathlib import Path
from typing import Tuple
from langchain_core.tools import tool

from ..config import config

# Единая рабочая директория (из config) = папка, откуда запущен агент
WORK_DIR = config.WORK_DIR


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


def _is_read_only(path: Path) -> bool:
    """Read-only отключён: агент читает и пишет прямо в рабочей папке (CWD)."""
    return False


def _read_only_error(path: str) -> str:
    return (f"❌ Папка с исходниками '{config.SOURCE_DIR_NAME}' доступна только для чтения. "
            f"Запись запрещена: '{path}'. Результат пиши в '{config.TARGET_DIR_NAME}'.")


def _canonical(p: Path) -> Path:
    """Снимает расширенный префикс Windows (extended-length path вида backslash-backslash-?-backslash),
    чтобы пути корректно сравнивались и открывались. На других ОС возвращает путь как есть."""
    s = str(p)
    if s.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + s[8:])
    if s.startswith("\\\\?\\"):
        return Path(s[4:])
    return p


def _safe_path(path: str, base_dir: Path) -> Path:
    """
    Проверяет, что путь находится внутри разрешенной директории.

    Args:
        path: Путь к файлу/папке (относительный или абсолютный)
        base_dir: Базовая разрешенная директория

    Returns:
        Абсолютный нормализованный путь (без расширенного префикса Windows)

    Raises:
        PermissionError: Если путь выходит за пределы base_dir
    """
    base_resolved = _canonical(base_dir.resolve())

    # Обработка пустого пути
    if not path or path == "":
        return base_resolved

    # Объединяем с base_dir только если путь не абсолютный
    if os.path.isabs(path):
        full_path = _canonical(Path(path).resolve())
    else:
        full_path = _canonical((base_dir / path).resolve())

    # Сравниваем нормализованные представления (регистр/разделители),
    # снимая расхождения расширенного префикса — иначе relative_to ложно отказывает.
    b = os.path.normcase(str(base_resolved)).rstrip("\\/")
    f = os.path.normcase(str(full_path))
    if f == b or f.startswith(b + os.sep):
        return full_path

    raise PermissionError(
        f"Доступ запрещен!\n"
        f"  Разрешенная директория: {base_resolved}\n"
        f"  Запрошенный путь: {full_path}"
    )

# --- Функции для работы с каталогами ---
@tool
def list_dir(path: str = "") -> str:
    """
    Возвращает список элементов директории с указанием типа: файл или папка.
    Возвращает строку с результатом или сообщение об ошибке.
    """
    dir_path = _safe_path(path, WORK_DIR)
    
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
        
    except PermissionError:
        return f"❌ Нет прав на чтение директории: '{path}'"
    except Exception as e:
        return f"❌ Ошибка при чтении директории: {str(e)}"

@tool
def create_dir(path: str):
    """Создает директорию."""
    dir_path = _safe_path(path, WORK_DIR)
    if _is_read_only(dir_path):
        return _read_only_error(path)
    if dir_path.exists():
        if dir_path.is_dir():
            return f"❌ Директория уже существует: '{path}'"
    dir_path.mkdir(parents=True, exist_ok=True)
    return f'✅ Директория успешно создана: {dir_path}'

@tool
def delete_dir(path: str):
    """Удаляет директорию."""
    dir_path = _safe_path(path, WORK_DIR)
    if _is_read_only(dir_path):
        return _read_only_error(path)
    if not dir_path.exists():
        return f"❌ Директория не найдена: '{path}'"
    if dir_path == WORK_DIR.resolve():
        return "❌ Нельзя удалить рабочую директорию"
    shutil.rmtree(dir_path)
    return f'✅ Директория успешно удалена {dir_path}'

# --- Функции для работы с файлами ---
@tool
def read_file(path: str, start_line: int = 0, end_line: int = 0, encoding: str = "") -> str:
    """
    Читает текстовый файл целиком или диапазон строк.
    start_line/end_line — номера строк, 1-based, включительно; 0 = без границы.
    Если границы не заданы — читается не более MAX_READ_LINES строк с начала.
    Возвращает строки с номерами и подсказку, как читать дальше.
    Кодировка определяется автоматически (utf-8, затем запасные).
    """
    file_path = _safe_path(path, WORK_DIR)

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
    if end_line and end_line > 0:
        e = min(end_line, total)
    else:
        e = min(s + config.MAX_READ_LINES - 1, total)

    if s > total:
        return f"⚠️ start_line={s} за концом файла (всего {total} строк)"

    # Символьный бюджет: защита от файлов с очень длинными строками (минифицированный код)
    budget = config.MAX_READ_CHARS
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

    header = f"Файл '{path}': всего {total} строк, показано {s}–{shown_to}"
    if shown_to < total:
        header += f". Дальше: read_file(path, start_line={shown_to + 1})"
    return header + "\n" + "\n".join(parts)

@tool
def write_file(path: str, content: str, overwrite: bool = False):
    """
    Записывает файл в рабочую директорию.
    Если файл существует и overwrite=False — выбрасывает ошибку.
    """
    file_path = _safe_path(path, WORK_DIR)
    if _is_read_only(file_path):
        return _read_only_error(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if file_path.exists() and not overwrite:
        return f"❌ Файл уже существует: '{path}'. Используй overwrite=True для перезаписи"
    
    print(f"📄 Запись файла: {path}")
    eol = _dominant_eol(file_path)
    try:
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            f.write(_match_eol(content, eol))
            print(f"📄 Файл записан: {path}")
        return f'✅ Файл успешно записан' + _chunk_note(content)
    except Exception as e:
        return f"❌ Ошибка при записи файла: {str(e)}"

@tool
def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """
    Точечно заменяет old_text на new_text в существующем файле (поиск по содержимому).
    Безопаснее полной перезаписи при малом лимите ответа модели.
    replace_all=False требует, чтобы old_text встречался ровно один раз.
    """
    file_path = _safe_path(path, WORK_DIR)
    if not file_path.exists():
        return f"❌ Файл не найден: '{path}'"
    if file_path.is_dir():
        return f"❌ Это директория, а не файл: '{path}'"
    if not old_text:
        return "❌ old_text пуст — для создания файла используй write_file/append_file"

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

    n = count if replace_all else 1
    print(f"✏️ Отредактирован файл: {path}")
    return f"✅ Заменено фрагментов: {n} в '{path}'"

@tool
def append_file(path: str, content: str) -> str:
    """
    Дописывает content в конец файла (создаёт файл, если его нет).
    Используется для построения больших файлов по частям, когда весь файл
    не помещается в один ответ модели.
    """
    file_path = _safe_path(path, WORK_DIR)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existed = file_path.exists()
        eol = _dominant_eol(file_path)
        with open(file_path, "a", encoding="utf-8", newline="") as f:
            f.write(_match_eol(content, eol))
        total = sum(1 for _ in open(file_path, "r", encoding="utf-8", errors="replace"))
        print(f"📄 Append в файл: {path}")
        action = "дописано в" if existed else "создан и записан"
        return f"✅ Файл {action}: '{path}' (теперь ~{total} строк)" + _chunk_note(content)
    except Exception as e:
        return f"❌ Ошибка дописи '{path}': {e}"

@tool
def create_file(path: str):
    """Создает файл. Ошибается, если файл уже есть."""
    file_path = _safe_path(path, WORK_DIR)
    if file_path.exists():
        return f"❌ Файл уже существует: '{path}'."
    try:
        with os.open(file_path, os.O_CREAT) as f:
            pass
        print(f"📄 Файл создан: {path}")
        return f'✅ Файл успешно создан'
    except Exception as e:
        return f"❌ Ошибка при создании файла: {str(e)}"

@tool
def delete_file(path: str):
    """Удаляет файл."""
    file_path = _safe_path(path, WORK_DIR)
    if _is_read_only(file_path):
        return _read_only_error(path)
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
    src = _safe_path(path, WORK_DIR)
    dst = _safe_path(pathto, WORK_DIR)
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
    file_path = _safe_path(path, WORK_DIR)
    if file_path.exists():
        if file_path.is_file():
            print(f"📄 Файл найден: {path}")
            return f'✅ Файл существует'
    
    return f"❌ Файл не найден: '{path}'"

@tool
def dir_exists(path: str):
    """
    Проверяет, существует ли директория.
    Возвращает True, если путь указывает на существующую папку.
    """
    dir_path = _safe_path(path, WORK_DIR)
    if dir_path.exists():
        if dir_path.is_dir():
            print(f"📁 Директория найдена: {path}")
            return f'✅ Директория существует'

    return f"❌ Директория не найдена: '{path}'"

@tool
def pwd():
    """
    Получить путь к текущей рабочей директории
    """
    return WORK_DIR

