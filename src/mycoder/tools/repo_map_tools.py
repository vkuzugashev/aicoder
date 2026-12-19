"""
Инструмент `repo_map` — доступ к статической карте репозитория (utils/repo_map.py).

Почему отдельный инструмент, а не блок промпта. Карта на большом проекте —
тысячи строк; держать её в каждом запросе дорого (контекст-ядро вытесняется).
Поэтому по умолчанию модель вызывает карту явно и с фильтром (`path`/`query`),
а `REPO_MAP_IN_PROMPT=true` дополнительно вставляет сжатый срез в системный контекст.

Песочница: путь проверяется `sandbox.resolve_read`, как у `list_dir`/`read_file`.
Ошибка возвращается строкой с `❌` — модель читает строку, а не исключение.
"""
from langchain_core.tools import tool

from ..config import config
from ..utils import repo_map as repomap


@tool
def repo_map(path: str = "", query: str = "", depth: int = 0,
             show_calls: bool = False, max_chars: int = 0) -> str:
    """Карта кода: файлы, классы/функции с сигнатурами, импорты, кто кого вызывает.

    Вызывай ДО чтения файлов, чтобы понять структуру и найти место объявления,
    вместо рекурсивного list_dir. path — подпапка проекта ('' — весь проект),
    query — фильтр по имени файла или символа, show_calls — добавить граф вызовов
    (кто вызывает и сколько раз), max_chars — бюджет вывода (0 — из конфига).
    """
    from ..utils import sandbox

    try:
        root = sandbox.resolve_read(path or ".", tool="repo_map")
    except sandbox.SandboxError as exc:
        return f"❌ {exc}"
    if not root.exists():
        return f"❌ Путь не найден: '{path or '.'}'"
    if not root.is_dir():
        return f"❌ Путь не является директорией: '{path or '.'}'"

    limit = max_chars if max_chars > 0 else config.REPO_MAP_BUDGET
    try:
        data = repomap.build(
            root,
            max_depth=depth if depth > 0 else config.REPO_MAP_MAX_DEPTH,
            max_files=config.REPO_MAP_MAX_FILES,
            with_calls=show_calls,
        )
        text = repomap.render(
            data, path="", query=query, depth=depth,
            show_calls=show_calls, max_chars=limit,
        )
    except Exception as exc:                      # пакет/грамматика/диск
        return f"❌ Ошибка построения карты: {exc}"

    stats = data.get("stats", {})
    print(f"🗺️  repo_map: {stats.get('files', 0)} файлов "
          f"(разобрано {stats.get('parsed', 0)}, из кэша {stats.get('cached', 0)})")
    return text
