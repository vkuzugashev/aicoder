"""
Полная очистка состояния агента (команда CLI `reset`).

Состояние живёт в нескольких слоях, и «почистить контекст» недостаточно, если
остаются артефакты, которые подставляются в КАЖДЫЙ запрос модели или находятся
поиском: тогда следующий ход начинается не с чистого листа.

Слои и что с ними делает reset:
  checkpoints/checkpoint.sqlite  — история диалога (все треды)        → DELETE строк
  chroma_db/memory               — RAG-память диалога и решений       → reset_collection
  chroma_db/code                 — индекс кодовой базы                → reset_collection
  PROJECT_STATE.md, active_plan  — блоки, внедряемые в каждый запрос  → удаление файлов
  logs/, transcripts/            — метрики, отказы, транскрипты       → удаление (живой лог в keep)
  sandbox/                       — кэши pip/npm, tmp дочерних процессов → удаление

Неприкосновенно всегда: .env (секреты), prompts/ (правки пользователя и .seed.json),
сам каталог chroma_db (чистятся коллекции внутри — процесс держит БД открытой).

Модуль намеренно НЕ импортирует агент: обратное направление дало бы цикл импортов.
Здесь только операции над файлами/БД, пригодные для тестов без запуска модели.
"""
import logging
import shutil
import time
from pathlib import Path
from typing import Iterable, List, Tuple

from ..config import config

logger = logging.getLogger(__name__)


def parse_reset_command(text: str) -> Tuple[bool, bool]:
    """
    Разбирает ввод пользователя для команды reset.

    Возвращает (это_reset, подтверждено):
      "reset"        -> (True, False) — запрос подтверждения;
      "reset yes"    -> (True, True)  — выполнять;
      "reset --yes"  -> (True, True)  — то же;
      всё остальное  -> (False, False).

    Очистка необратима, поэтому выполнение требует явного подтверждения:
    случайный Enter после «reset» не должен ничего удалять.
    """
    parts = str(text or "").strip().lower().split()
    if not parts or parts[0] != "reset":
        return False, False
    confirm = len(parts) > 1 and parts[1] in ("yes", "--yes", "y", "-y")
    return True, confirm


def remove_tree(path: Path, attempts: int = 3) -> bool:
    """
    Удаляет каталог/файл, повторяя попытку при временной блокировке.

    На Windows удаление часто падает на первом проходе (антивирус или чужой
    хэндл ещё не отпустили файл), поэтому пара повторов с небольшой паузой
    заметно повышает успех. Отсутствие пути — уже успех (идемпотентность).
    """
    target = Path(path)
    if not target.exists():
        return True
    for attempt in range(1, max(1, attempts) + 1):
        try:
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=False)
            else:
                target.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError as e:
            if attempt >= attempts:
                logger.warning(f"reset: не удалось удалить {target}: {type(e).__name__}: {e}")
                return False
            time.sleep(0.15 * attempt)
    return False


def clear_dir(path: Path, keep: Iterable[str] = ()) -> List[str]:
    """
    Очищает содержимое каталога, не удаляя его самого.

    keep — имена, которые трогать нельзя (например, активный лог: его держит
    открытым FileHandler, и удаление на Windows всё равно не сработает).
    Возвращает список успешно удалённых имён.
    """
    directory = Path(path)
    if not directory.exists():
        return []
    protected = set(keep)
    removed: List[str] = []
    try:
        entries = list(directory.iterdir())
    except OSError as e:
        logger.warning(f"reset: не удалось прочитать {directory}: {e}")
        return removed
    for entry in entries:
        if entry.name in protected:
            continue
        if remove_tree(entry):
            removed.append(entry.name)
    return removed


def reset_project_state() -> List[str]:
    """Удаляет PROJECT_STATE.md и план задачи: они подставляются в каждый запрос."""
    removed: List[str] = []
    for path in (config.PROJECT_STATE_FILE, config.PLAN_FILE):
        if Path(path).exists() and remove_tree(path):
            removed.append(Path(path).name)
    return removed


def sandbox_dirs() -> List[Path]:
    """Каталоги кэшей и временных файлов дочерних процессов (utils/sandbox.py)."""
    base = config.DATA_DIR / "sandbox"
    return [base / name for name in ("tmp", "npm-cache", "pip-cache", "xdg-cache", "home")]


def transcripts_dir() -> Path:
    """Каталог транскриптов ходов (пишется при TRANSCRIPT_ENABLED)."""
    return config.DATA_DIR / "transcripts"
