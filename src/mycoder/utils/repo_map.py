"""
RepoMap: статическая карта репозитория (структура + символы + импорты + граф вызовов).

Зачем. RAG (`stores/rag_store.py`) режет код на чанки по 2000 символов и отдаёт
`page_content[:500]`: модель видит «кусок текста», а не «класс A → метод B → вызывает C».
Поэтому навигация «где объявлено / кто вызывает / какие импорты заденет правка»
упирается в рекурсивный `list_dir` + `read_file` (отсюда «карусель чтения», под
которую в `utils/loops.py` уже есть отдельный детектор).

RepoMap закрывает эту нишу детерминированно: разбор через tree-sitter
(`tree_sitter_language_pack.process`) даёт готовые `structure` (вложенные
`StructureItem` с сигнатурами), `imports` и `metrics`; граф вызовов строится
дополнительным проходом по AST (call_expression/invocation_expression).

Почему не свой AST-обход. `tree_sitter_language_pack` 2.x уже отдаёт структуру
для 100+ языков, а сигнатуры/вложенность/видимость размечены по полям узлов.
Своими руками остаётся только то, чего в пакете нет: рёбра вызовов и ранжирование.

Кэш. `.mycoder/repo_map.json`, ключ записи — `(mtime, size)`. Кэш пишется напрямую
(`Path.write_text`), а не через `sandbox.resolve_write`: служебная папка
`DATA_DIR` закрыта для инструментов агента, но служебные модули (`project_state.py`,
`rag_store.py`) ведут туда свои файлы сами.

Никаких сетевых обращений: грамматики лежат в нативном расширении пакета.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import config

CACHE_VERSION = 1

# Фолбэк, если пакет не определил язык по расширению (detect_language_from_path).
LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".cs": "csharp",
    ".go": "go",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "tsx",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin",
    ".rs": "rust", ".rb": "ruby", ".php": "php",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".swift": "swift", ".scala": "scala", ".lua": "lua",
}

# Расширения, которые в карту кода не идут. Без этого denylist'а пакет
# определяет, например, `.txt` как `vimdoc` (грамматика справки Vim) и тащит
# документацию в карту — шум в контексте без единого символа кода.
_NOT_CODE_EXT = {
    ".txt", ".md", ".markdown", ".rst", ".adoc", ".log", ".csv", ".tsv",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".xml", ".html", ".htm", ".css", ".scss", ".sass", ".less",
    ".lock", ".sum", ".mod", ".svg", ".png", ".jpg", ".jpeg", ".gif",
}

# Узлы AST, означающие вызов функции/метода, в порядке встречаемости по языкам:
# python — call; js/ts/go/rust — call_expression; c# — invocation_expression;
# java — method_invocation; php — function_call_expression/member_call_expression;
# конструкторы — object_creation_expression (c#/java/php), new_expression (js/ts).
# Проверялось разбором образцов на реальных грамматиках tree-sitter.
_CALL_NODES = {
    "call", "call_expression", "invocation_expression", "method_invocation",
    "function_call_expression", "member_call_expression",
    "object_creation_expression", "new_expression",
}
# Поля, где tree-sitter держит вызываемое выражение.
_CALL_FIELDS = ("function", "name", "expression", "constructor")

# Встроенные функции/методы языков: в графе вызовов это шум — их «объявление»
# в проекте не найти, а веса они набирают много (print/len/run в каждой функции).
_BUILTIN_CALLS = frozenset({
    # Python
    "print", "len", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
    "range", "enumerate", "zip", "open", "super", "isinstance", "getattr", "setattr",
    "hasattr", "min", "max", "sum", "any", "all", "map", "filter", "sorted", "repr",
    "type", "id", "iter", "next", "vars", "format", "input", "abs", "round",
    "issubclass", "callable", "delattr", "compile", "exec", "eval", "dir", "hash",
    "append", "extend", "insert", "remove", "pop", "get", "keys", "values", "items",
    "split", "strip", "replace", "join", "lower", "upper", "startswith", "endswith",
    "read", "write", "close", "encode", "decode", "format", "copy", "update", "add",
    # JS/TS
    "console", "log", "require", "parseInt", "parseFloat", "setTimeout", "clearTimeout",
    "setInterval", "clearInterval", "alert", "fetch", "then", "catch", "push", "slice",
    "forEach", "filter", "reduce", "includes", "indexOf", "toString", "valueOf",
    # C#/Java/Go
    "WriteLine", "Write", "ToString", "Equals", "GetHashCode", "GetType", "Add",
    "Contains", "Length", "Count", "println", "printf", "Sprintf", "Errorf", "make",
    "new", "append", "panic", "recover", "delete", "close", "cap", "copy",
    # общие служебные
    "run", "main", "init", "__init__", "constructor", "__str__", "__repr__",
})


# --- Язык --------------------------------------------------------------------

def detect_language(path) -> Optional[str]:
    """Язык кода по имени файла: пакет, затем таблица расширений.

    Документация/данные отсекаются denylist'ом ДО пакета: `detect_language_from_path`
    для `.txt` отдаёт `vimdoc`, для `.md` — `markdown`, и такие файлы в карту не нужны.
    """
    suffix = Path(str(path)).suffix.lower()
    if suffix in _NOT_CODE_EXT:
        return None
    try:
        from tree_sitter_language_pack import detect_language_from_path
        lang = detect_language_from_path(str(path))
        if lang:
            return lang
    except Exception:
        # Пакет не установлен (или не потянул грамматику): без этой ветки карта
        # пустела молча — detect_language возвращал None для всех файлов.
        pass
    # Фолбэк по расширению: таблица LANG_BY_EXT существует именно для этого случая.
    return LANG_BY_EXT.get(suffix)


# --- Разбор одного файла -----------------------------------------------------

def _span_line(span) -> int:
    """Однобазовая строка начала (Span 0-based → +1)."""
    try:
        return int(span.start_line) + 1
    except Exception:
        return 0


def _structure_node(item) -> dict:
    """StructureItem → компактный словарь (рекурсивно по children).

    Сигнатура обрезается: она идёт в карту, а не в компилятор, поэтому длинные
    списки параметров (атрибуты, generics) только раздувают контекст.
    """
    return {
        "name": item.name or "",
        "kind": str(item.kind or ""),
        # Сигнатуры бывают многострочными (перенос параметров) — для карты
        # нужна одна строка, иначе рендер разъезжается.
        "signature": re.sub(r"\s+", " ", (item.signature or "")).strip()[:160],
        "line": _span_line(item.span) if item.span is not None else 0,
        "children": [_structure_node(c) for c in (item.children or [])],
    }


def _call_target_name(node, source: bytes) -> str:
    """Имя вызываемого из узла вызова/выражения: `a.b.c()` → `c`."""
    for field in _CALL_FIELDS:
        try:
            child = node.child_by_field_name(field)
        except Exception:
            child = None
        if child is None:
            continue
        text = source[child.start_byte:child.end_byte].decode("utf-8", errors="replace").strip()
        for sep in ("->", "::", "."):
            if sep in text:
                text = text.rsplit(sep, 1)[-1]
        text = text.strip("()<>[] \t\r\n")
        if text and text.isidentifier():
            return text
    return ""


def _extract_calls(lang: str, source: bytes, max_calls: int = 400) -> List[str]:
    """Имена вызываемых функций через дополнительный проход по AST.

    `process()` рёбер вызовов не отдаёт, поэтому парсим ещё раз тем же
    tree-sitter. Ошибки разбора/грамматики глушим: граф — эвристика, он не
    должен ломать карту структуры.
    """
    try:
        from tree_sitter import Parser
        from tree_sitter_language_pack import get_language
        parser = Parser(get_language(lang))
        tree = parser.parse(source)
    except Exception:
        return []

    names: List[str] = []
    seen = set()
    stack = [tree.root_node]
    while stack and len(names) < max_calls:
        node = stack.pop()
        # Конструкторы (new_expression/object_creation_expression) — тоже вызов:
        # `_call_target_name` берёт имя из поля constructor, ребро ведёт к классу.
        if node.type in _CALL_NODES:
            name = _call_target_name(node, source)
            if name and name not in seen and name not in _BUILTIN_CALLS:
                seen.add(name)
                names.append(name)
        if node.children:
            stack.extend(node.children)
    return names


def supported(path) -> bool:
    return detect_language(path) is not None


def extract_file(path: Path, rel: str, with_calls: bool = True) -> dict:
    """Разбор одного файла → запись карты (без кэша; кэш — в build)."""
    try:
        from tree_sitter_language_pack import process, ProcessConfig
    except Exception as exc:               # пакет не установлен
        return {"rel": rel, "error": f"tree-sitter недоступен: {exc}"}

    from ..tools.file_tools import read_text_auto

    lang = detect_language(path)
    if not lang:
        return {"rel": rel, "lang": None, "symbols": [], "imports": [], "calls": []}

    try:
        st = path.stat()
        source_text, _ = read_text_auto(path)
    except Exception as exc:
        return {"rel": rel, "lang": lang, "error": f"чтение: {exc}"}

    try:
        result = process(source_text, ProcessConfig(
            language=lang,
            features=["STRUCTURE", "IMPORTS"],   # metrics считаются всегда
            max_source_bytes=config.RAG_MAX_FILE_SIZE,
            parse_timeout_ms=5000,
        ))
    except Exception as exc:
        # Битый/слишком большой файл не валит карту: фиксируем ошибку в записи.
        return {"rel": rel, "lang": lang, "mtime": st.st_mtime,
                "size": st.st_size, "error": f"разбор: {exc}"}

    entry = {
        "rel": rel,
        "lang": lang,
        "mtime": st.st_mtime,
        "size": st.st_size,
        "lines": int(getattr(result.metrics, "total_lines", 0) or 0),
        "symbols": [_structure_node(i) for i in (result.structure or [])],
        "imports": [
            {"source": imp.source or "", "items": list(imp.items or [])}
            for imp in (result.imports or [])
        ],
        "calls": (_extract_calls(lang, source_text.encode("utf-8", errors="replace"))
                  if with_calls else []),
    }
    if getattr(result.metrics, "error_count", 0):
        entry["syntax_errors"] = int(result.metrics.error_count)
    return entry


# --- Кэш ---------------------------------------------------------------------

def cache_path() -> Path:
    return Path(getattr(config, "REPO_MAP_CACHE", config.DATA_DIR / "repo_map.json"))


def _load_cache() -> dict:
    path = cache_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") == CACHE_VERSION and isinstance(data.get("files"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"version": CACHE_VERSION, "files": {}}


def _save_cache(data: dict) -> None:
    """Прямая запись: DATA_DIR — служебная папка, sandbox.resolve_write её закрывает."""
    path = cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def clear_cache() -> None:
    try:
        cache_path().unlink()
    except OSError:
        pass


def _fresh(entry: Optional[dict], st) -> bool:
    """Запись карты соответствует текущему файлу (mtime + размер)? """
    return bool(entry) and entry.get("mtime") == st.st_mtime and entry.get("size") == st.st_size


# --- Обход дерева ------------------------------------------------------------

def iter_source_files(root: Path, max_depth: int = 0, max_files: int = 0):
    """Файлы под root: без IGNORE_DIRS, крупных и бинарных, с учётом глубины.

    Песочница проверяется на каждом файле: карта не должна становиться обходом
    границы доступа (журнал отказов при этом не засоряется — просто пропуск).
    """
    from . import sandbox

    ignore = {d.lower() for d in config.IGNORE_DIRS}
    limit_files = max_files or getattr(config, "REPO_MAP_MAX_FILES", 5000)
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        try:
            depth = 0 if base == root else len(base.relative_to(root).parts)
        except ValueError:
            depth = 0
        dirnames[:] = [d for d in dirnames if d.lower() not in ignore]
        if max_depth and depth >= max_depth:
            dirnames[:] = []
        for name in filenames:
            if count >= limit_files:
                return
            file_path = base / name
            if not supported(file_path):
                continue
            try:
                st = file_path.stat()
            except OSError:
                continue
            if st.st_size > config.RAG_MAX_FILE_SIZE:
                continue
            if sandbox.enabled():
                try:
                    sandbox.resolve_read(file_path, tool="repo_map")
                except sandbox.SandboxError:
                    continue
            count += 1
            yield file_path


def build(root=None, max_depth: int = 0, max_files: int = 0,
          with_calls: bool = True, force: bool = False) -> dict:
    """Карта под root с кэшем: `{"root", "files": {rel: entry}, "stats": {...}}`."""
    root = Path(root or config.WORK_DIR).resolve()
    cache = {"version": CACHE_VERSION, "files": {}} if force else _load_cache()

    files: Dict[str, dict] = {}
    reused = parsed = 0
    t0 = time.time()
    for file_path in iter_source_files(root, max_depth, max_files):
        try:
            rel = str(file_path.relative_to(root)).replace("\\", "/")
        except ValueError:
            continue
        try:
            st = file_path.stat()
        except OSError:
            continue
        entry = cache["files"].get(rel)
        if not force and _fresh(entry, st):
            files[rel] = entry
            reused += 1
            continue
        files[rel] = extract_file(file_path, rel, with_calls=with_calls)
        parsed += 1

    # Пустой результат обхода не должен затирать непустой кэш: иначе временная
    # деградация (нет пакета грамматик, пустой корень, сбой диска) молча
    # уничтожала бы карту, собранную ранее.
    wiped = False
    if files or not cache.get("files"):
        cache["files"] = files
        _save_cache(cache)
    else:
        wiped = True
        files = cache["files"]
    return {
        "root": str(root),
        "files": files,
        "stats": {"files": len(files), "parsed": parsed, "cached": reused,
                  "wiped": int(wiped),
                  "seconds": round(time.time() - t0, 2)},
    }



# --- Ранжирование и граф -----------------------------------------------------

def _iter_names(symbols: List[dict]):
    """Имена символов рекурсивно (включая методы внутри классов)."""
    for sym in symbols:
        if sym.get("name"):
            yield sym["name"]
        yield from _iter_names(sym.get("children") or [])


def reference_counts(files: Dict[str, dict]) -> Dict[str, int]:
    """Сколько файлов упоминают имя (по вызовам и импортам) — «важность» как в Aider."""
    counts: Dict[str, int] = {}
    for entry in files.values():
        names = set(entry.get("calls") or [])
        for imp in entry.get("imports") or []:
            names.update(imp.get("items") or [])
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    return counts


def call_edges(files: Dict[str, dict]) -> List[Tuple[str, str]]:
    """Рёбра графа вызовов `(файл-вызов, файл-объявление)`.

    Объявление ищется по имени среди символов проекта (включая вложенные методы).
    Неоднозначное имя (есть в 2+ файлах) даёт несколько рёбер: разрешение типов
    без компилятора невозможно, и лучше показать оба варианта, чем потерять связь.
    """
    declared: Dict[str, List[str]] = {}
    for rel, entry in files.items():
        for name in _iter_names(entry.get("symbols") or []):
            declared.setdefault(name, []).append(rel)

    edges: List[Tuple[str, str]] = []
    seen = set()
    for rel, entry in files.items():
        for name in set(entry.get("calls") or []):
            for target in declared.get(name, []):
                if target != rel and (rel, target) not in seen:
                    seen.add((rel, target))
                    edges.append((rel, target))
    return edges


# --- Рендер ------------------------------------------------------------------

_KIND_MARKS = {"class": "class", "interface": "interface", "function": "def",
               "method": "def", "module": "module", "enum": "enum", "struct": "struct"}


def _symbol_lines(symbols: List[dict], depth: int, indent: str,
                  counts: Dict[str, int], show_calls: bool,
                  calls: List[str]) -> List[str]:
    out: List[str] = []
    for sym in symbols:
        pad = indent + "  " * depth
        name = sym.get("name") or "?"
        mark = _KIND_MARKS.get((sym.get("kind") or "").lower(), "·")
        line = sym.get("line") or 0
        sig = sym.get("signature") or ""
        sig = sig if len(sig) <= 90 else sig[:87] + "..."
        suffix = f" (line {line})" if line else ""
        out.append(f"{pad}{mark} {name}{suffix}" + (f"  →  {sig}" if sig else ""))
        out.extend(_symbol_lines(sym.get("children") or [], depth + 1, indent,
                                 counts, show_calls, calls))
    return out


def _file_calls_line(entry: dict, counts: Dict[str, int]) -> List[str]:
    """Одна строка «кем вызывает» на файл: имена, встречающиеся 2+ раз в проекте."""
    calls = entry.get("calls") or []
    top = [c for c in calls if counts.get(c, 0) >= 2][:8]
    return [f"  ⟶ calls: {', '.join(top)}"] if top else []



def render(map_data: dict, path: str = "", query: str = "", depth: int = 2,
           show_calls: bool = False, max_chars: int = 0) -> str:
    """Markdown-карта: `path: def/class …`. `query` фильтрует по пути и символам."""
    limit = max_chars or getattr(config, "REPO_MAP_BUDGET", 6000)
    files: Dict[str, dict] = map_data.get("files") or {}
    if not files:
        return "Карта пуста: в проекте нет файлов поддерживаемых языков."

    since = (path or "").replace("\\", "/").strip("/")
    if since:
        files = {rel: e for rel, e in files.items()
                 if rel == since or rel.startswith(since + "/")}

    q = (query or "").strip().lower()
    if q:
        files = {rel: e for rel, e in files.items()
                 if q in rel.lower()
                 or any(q in n.lower() for n in _iter_names(e.get("symbols") or []))}
    if not files:
        return f"Ничего не найдено в карте по фильтру (path='{path}', query='{query}')."

    counts = reference_counts(files)
    edges = call_edges(files) if show_calls else []
    inbound: Dict[str, int] = {}
    for _, target in edges:
        inbound[target] = inbound.get(target, 0) + 1

    total_lines = sum(int(e.get("lines") or 0) for e in files.values())
    lines: List[str] = [
        f"=== КАРТА РЕПОЗИТОРИЯ ({len(files)} файлов, ~{total_lines} строк) ==="]

    # Сортировка: важные (много входящих вызовов) выше, внутри — по алфавиту.
    ordered = sorted(files.items(), key=lambda kv: (-inbound.get(kv[0], 0), kv[0]))
    for rel, entry in ordered:
        if len("\n".join(lines)) >= limit:
            lines.append(f"…обрезано по бюджету ({limit} символов).")
            break
        meta = f" ({entry.get('lines') or '?'} lines, {entry.get('lang') or '?'}"
        if inbound.get(rel):
            meta += f", ← {inbound[rel]} calls"
        meta += ")"
        if entry.get("error"):
            lines.append(f"{rel}{meta}: ⚠️ {entry['error']}")
            continue
        lines.append(f"{rel}{meta}")
        shown = [s for s in (entry.get("symbols") or [])
                 if (s.get("kind") or "").lower() != "module"]
        body = _symbol_lines(shown[:60], 0, "  ", counts, show_calls,
                             entry.get("calls") or [])
        if len(shown) > 60:
            body.append(f"  …ещё {len(shown) - 60} символов")
        if show_calls:
            body.extend(_file_calls_line(entry, counts))
        for imp in (entry.get("imports") or [])[:5]:
            items = ", ".join(imp.get("items") or [])[:100]
            body.append(f"  ⟵ import {imp.get('source')}: {items}")
        lines.extend(body)

    text = "\n".join(lines)
    if len(text) > limit:
        text = text[:limit].rsplit("\n", 1)[0] + f"\n…обрезано по бюджету ({limit} символов)."
    return text


def summarize_for_state(map_data: dict, max_bytes: int = 0) -> str:
    """Компактная структура проекта для PROJECT_STATE.md (дерево папок + ключевые символы)."""
    limit = max_bytes or getattr(config, "STATE_MAX_BYTES", 3072)
    files: Dict[str, dict] = map_data.get("files") or {}
    dirs: Dict[str, int] = {}
    for rel in files:
        parent = str(Path(rel).parent).replace("\\", "/")
        dirs[parent] = dirs.get(parent, 0) + 1

    lines = ["Папки: " + ", ".join(f"{d or '.'} ({n})" for d, n in sorted(dirs.items())[:20])]
    counts = reference_counts(files)
    top_named: List[Tuple[int, str, str]] = []
    for rel, entry in files.items():
        for name in _iter_names(entry.get("symbols") or []):
            weight = counts.get(name, 0)
            if weight >= 2:
                top_named.append((weight, name, rel))
    top_named.sort(key=lambda x: (-x[0], x[1]))
    if top_named:
        lines.append("Ключевые символы: " + ", ".join(
            f"{name} ({rel})" for _, name, rel in top_named[:12]))
    return "\n".join(lines)[:limit]


