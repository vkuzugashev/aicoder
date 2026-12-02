"""Конфигурация агента"""
import hashlib
import json
import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

# .env: пакетный — только база, затем переменные окружения, затем проектный
# <рабочая папка>/.mycoder/.env, который перекрывает и пакет, и окружение.
_HERE = Path(__file__).resolve().parent


def _work_dir_before_env() -> Path:
    """Рабочая папка на момент импорта config (из окружения или текущий cwd)."""
    return Path(os.getenv("WORK_DIR") or Path.cwd()).resolve()


def _data_dir_before_env() -> Path:
    """Служебная папка на момент импорта: MYCODER_DIR, иначе <рабочая>/.mycoder."""
    env_dir = os.getenv("MYCODER_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return _work_dir_before_env() / ".mycoder"


def load_env_files(package_env: Path, data_dir: Path, work_dir: Path) -> list:
    """
    Загружает .env в порядке приоритета: пакет (база) -> окружение -> проект.
    Проектный файл применяется с override=True, то есть перекрывает в том числе
    переменные, заданные в системе. Возвращает применённые файлы по убыванию
    приоритета (первый — определяющий).
    """
    applied = []
    if package_env.is_file():
        load_dotenv(package_env)
    for candidate in dict.fromkeys([data_dir / ".env", work_dir / ".mycoder" / ".env"]):
        if candidate.is_file():
            load_dotenv(candidate, override=True)
            applied.append(candidate)
    return applied + ([package_env] if package_env.is_file() else [])


_ENV_FILES = load_env_files(_HERE / ".env", _data_dir_before_env(), _work_dir_before_env())

class Config:
    # API
    MODEL_NAME = os.getenv("MODEL_NAME", "")
    MODEL_URL = os.getenv("MODEL_URL", "https://foundation-models.api.cloud.ru/v1")
    API_KEY = os.getenv("API_KEY", "")
    
    # Модель
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.5"))
    MAX_TOKENS = int(os.getenv("MAX_TOKENS_RESPONSE", "4096"))
    TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))

    # Лимиты инструментов работы с файлами (учёт малого лимита ответа модели)
    MAX_READ_LINES = int(os.getenv("MAX_READ_LINES", "200"))      # строк за один read_file по умолчанию
    MAX_READ_CHARS = int(os.getenv("MAX_READ_CHARS", "12000"))    # символов за один read_file (защита от длинных строк)
    MAX_LIST_ITEMS = int(os.getenv("MAX_LIST_ITEMS", "200"))      # позиций за один list_dir
    MAX_WRITE_CHUNK = int(os.getenv("MAX_WRITE_CHUNK", "2000"))   # ориентир символов на один write/append

    # Запуск команд (run_command)
    SHELL_TIMEOUT = int(os.getenv("SHELL_TIMEOUT", "120"))        # секунд по умолчанию
    MAX_CMD_OUTPUT = int(os.getenv("MAX_CMD_OUTPUT", "4000"))     # символов вывода, выше — обрезать
    ALLOW_SHELL = os.getenv("ALLOW_SHELL", "true").lower() in ("1", "true", "yes", "on")
    # На сколько секунд дробится ожидание команды: поток освобождается чаще, поэтому
    # прерывание/таймаут срабатывают почти сразу и печатается «⏳ выполняется Ns».
    CMD_PROGRESS_INTERVAL = max(1, int(os.getenv("CMD_PROGRESS_INTERVAL", "10")))
    
    # Контекст: реальное окно модели (дефолт консервативный, уточняется из ответа API)
    MAX_CONTEXT = int(os.getenv("MAX_CONTEXT_TOKENS", "32768"))
    # Запас на погрешность аппроксимации токенов и служебные обёртки API
    CONTEXT_SAFETY = int(os.getenv("CONTEXT_SAFETY", "2048"))
    # Символов на токен: ~4 для английского, ~2.5 для русского текста
    CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", "2.5"))
    # Сколько последних выводов инструментов не сжимать при нехватке бюджета
    KEEP_RECENT_TOOL_OUTPUTS = int(os.getenv("KEEP_RECENT_TOOL_OUTPUTS", "4"))
    # Микро-компакт: старые раздутые выводы сворачиваются до ссылки и пары строк
    COMPACT_TOOL_OUTPUTS = os.getenv("COMPACT_TOOL_OUTPUTS", "true").lower() in ("1", "true", "yes", "on")
    COMPACT_KEEP_RECENT = int(os.getenv("COMPACT_KEEP_RECENT", "8"))         # сколько свежих выводов не трогать
    COMPACT_MIN_CHARS = int(os.getenv("COMPACT_MIN_CHARS", "1200"))          # что считать раздутым выводом
    COMPACT_EXCERPT_CHARS = int(os.getenv("COMPACT_EXCERPT_CHARS", "700"))   # потолок замены
    COMPACT_HEAD_LINES = int(os.getenv("COMPACT_HEAD_LINES", "3"))           # строк с начала
    COMPACT_TAIL_LINES = int(os.getenv("COMPACT_TAIL_LINES", "2"))           # строк с конца
    # Аргументы записи в ходах модели: тело файла после успешной записи не нужно держать в окне
    TRIM_CALL_ARGS = os.getenv("TRIM_CALL_ARGS", "true").lower() in ("1", "true", "yes", "on")
    TRIM_KEEP_RECENT = int(os.getenv("TRIM_KEEP_RECENT", "6"))        # сколько последних вызовов не трогать
    TRIM_MIN_CHARS = int(os.getenv("TRIM_MIN_CHARS", "600"))          # значение аргумента, с которого режем
    TRIM_EXCERPT_CHARS = int(os.getenv("TRIM_EXCERPT_CHARS", "140"))  # потолок пометки вместо тела (минимум 140)
    # Индикатор заполнения окна: step (на каждый шаг) | turn (итог хода) | off
    CTX_INDICATOR = os.getenv("CTX_INDICATOR", "step").strip().lower()
    CTX_BAR_WIDTH = int(os.getenv("CTX_BAR_WIDTH", "28"))
    CTX_WARN_PERCENT = int(os.getenv("CTX_WARN_PERCENT", "80"))
    # Потолок одного вывода инструмента, попадающего в историю
    MAX_TOOL_OUTPUT = int(os.getenv("MAX_TOOL_OUTPUT", "8000"))

    # Сколько последних сообщений отправлять модели (граница окна по количеству)
    KEEP_LAST_MESSAGES = max(1, int(os.getenv("KEEP_LAST_MESSAGES", "20")))

    # Состояние проекта (уровень 1 контекста) — единственный артефакт PROJECT_STATE.md
    STATE_MAX_BYTES = int(os.getenv("STATE_MAX_BYTES", "3072"))   # 1–3 КБ
    PLAN_MAX_LINES = int(os.getenv("PLAN_MAX_LINES", "10"))       # 5–10 строк плана текущей задачи
    CLOSE_REQUIRES_CONFIRM = os.getenv("CLOSE_REQUIRES_CONFIRM", "false").lower() in ("1", "true", "yes", "on")
    
    # RAG
    # По умолчанию выключен: Chroma и модель эмбеддингов тяжёлые, включай явно (RAG_ENABLED=true)
    RAG_ENABLED = os.getenv("RAG_ENABLED", "false").lower() in ("1", "true", "yes", "on")
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", "10"))
    RAG_CHUNK_SIZE = 2000
    RAG_CHUNK_OVERLAP = 400
    # Пусто или ".*" - индексировать все текстовые файлы, иначе список через запятую: ".py,.js,.md"
    RAG_FILE_EXTENSIONS = os.getenv("RAG_FILE_EXTENSIONS") or ".*"
    RAG_MAX_FILE_SIZE = int(os.getenv("RAG_MAX_FILE_SIZE", str(1024 * 1024)))  # байт
    
    # Кодировки: сначала utf-8, затем эти (через запятую)
    FALLBACK_ENCODINGS = [
        e.strip() for e in os.getenv("FALLBACK_ENCODINGS", "cp1251").split(",") if e.strip()
    ]
    
    # Папки, которые не индексируются
    IGNORE_DIRS = {
        d.strip() for d in os.getenv(
            "IGNORE_DIRS",
            ".git,node_modules,__pycache__,dist,build,bin,obj,.venv,venv,.idea,.vs,.mycoder"
        ).split(",") if d.strip()
    }
    
    # Граф
    RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", "30"))

    # Авто-продолжение при обрыве ответа (finish_reason=length) или пустом финальном сообщении
    AUTO_CONTINUE = os.getenv("AUTO_CONTINUE", "true").lower() in ("1", "true", "yes", "on")
    MAX_CONTINUES = int(os.getenv("MAX_CONTINUES", "3"))   # сколько раз подряд дописывать за один ход

    # Прерывание хода: Ctrl+Break (SIGBREAK) — прервать текущий ход и вернуться в диалог,
    # Ctrl+C (SIGINT) — выход из сессии. Резервный способ без сигналов (терминалы, которые
    # не передают Break): набрать INTERRUPT_COMMAND и Enter прямо во время хода.
    INTERRUPT_SUMMARY_CHARS = int(os.getenv("INTERRUPT_SUMMARY_CHARS", "600"))
    INTERRUPT_COMMAND = (os.getenv("INTERRUPT_COMMAND", "stop") or "stop").strip().lower()
    # Период опроса флага прерывания, сек: loop.add_signal_handler на Windows не работает,
    # поэтому сигнал только ставит флаг, а watchdog его замечает с такой задержкой.
    INTERRUPT_POLL = max(0.05, float(os.getenv("INTERRUPT_POLL", "0.1")))
    
    # Директории
    # BASE_DIR — папка пакета (встроенные prompts, запасной .env)
    BASE_DIR = Path(__file__).resolve().parent
    # Файлы .env, реально применённые при импорте, по убыванию приоритета
    ENV_FILES = list(_ENV_FILES)
    # WORK_DIR — рабочая папка = директория, из которой запущен агент.
    # Агент читает и пишет файлы прямо здесь (без разделения src/dst).
    WORK_DIR = Path(os.getenv("WORK_DIR") or Path.cwd()).resolve()
    # DATA_DIR — служебная папка внутри рабочей (логи, checkpoints, chroma, .env),
    # создаётся автоматически, если отсутствует.
    DATA_DIR = Path(os.getenv("MYCODER_DIR") or WORK_DIR / ".mycoder").resolve()

    CHECKPOINT_DIR = DATA_DIR / "checkpoints"
    CHROMA_DIR = DATA_DIR / "chroma_db"
    LOGS_DIR = DATA_DIR / "logs"
    EMBEDDINGS_DIR = DATA_DIR / "embeddings_cache"
    # Пользовательские промпты здесь замещают встроенные (BASE_DIR / "prompts")
    PROMPTS_DIR = DATA_DIR / "prompts"
    # Уровень 1: единственный артефакт состояния проекта (вне контекста)
    PROJECT_STATE_FILE = DATA_DIR / "PROJECT_STATE.md"
    # Уровень 2: план текущей задачи (живёт только время выполнения пункта)
    PLAN_FILE = DATA_DIR / "active_plan.json"

    # Песочница: границы доступа ИНСТРУМЕНТОВ агента к файловой системе.
    # Вне рабочих корней запрещены и чтение, и запись; расширить доступ можно только
    # явно (ALLOWED_DIRS / READ_ONLY_DIRS) с перезапуском. Правила в utils/sandbox.py.
    # off — отключить проверки полностью (возврат к «работает где хочет»).
    SANDBOX_MODE = (os.getenv("SANDBOX_MODE") or "strict").strip().lower()
    # Дополнительные корни: "D:\\refs;E:\\libs" (чтение+запись) или "ro:D:\\Python312\\Lib"
    # (только чтение). Разделитель — ';' (или ',' если ';' в строке нет).
    ALLOWED_DIRS = os.getenv("ALLOWED_DIRS", "")
    READ_ONLY_DIRS = os.getenv("READ_ONLY_DIRS", "")
    # Glob-шаблоны, закрытые даже внутри рабочей папки (сверяются с относительным
    # путём и с именем файла). Пустая строка = запретов нет.
    DENY_PATTERNS = [p.strip() for p in os.getenv(
        "DENY_PATTERNS",
        ".git/**,.env,.env.*,*.pem,*.key,*.pfx,id_rsa*,credentials*,*.secret*"
    ).split(",") if p.strip()]
    # Проверять ли текст команды (run_command) на пути вне корней и редиректы.
    CHECK_COMMANDS = os.getenv("CHECK_COMMANDS", "true").lower() in ("1", "true", "yes", "on")
    # Inline-код интерпретаторов (python -c, powershell -Command) сканируется тем же
    # экстрактором; base64-обёртки (-EncodedCommand) декодируются и проверяются.
    STRICT_INTERPRETERS = os.getenv("STRICT_INTERPRETERS", "true").lower() in ("1", "true", "yes", "on")
    # Кэш/временные файлы дочерних процессов уводятся в <.mycoder>/... , чтобы npm/pip
    # не писали в профиль пользователя. ISOLATE_HOME подменяет HOME/USERPROFILE — по
    # умолчанию выключено: ломает git identity и учётные данные инструментов.
    ISOLATE_TMP = os.getenv("ISOLATE_TMP", "true").lower() in ("1", "true", "yes", "on")
    ISOLATE_HOME = os.getenv("ISOLATE_HOME", "false").lower() in ("1", "true", "yes", "on")
    # Рабочая папка = корень диска или домашняя папка означает «песочницы фактически нет».
    # По умолчанию такой запуск запрещён; осознанный обход — ALLOW_BROAD_WORK_DIR=true.
    ALLOW_BROAD_WORK_DIR = os.getenv("ALLOW_BROAD_WORK_DIR", "false").lower() in ("1", "true", "yes", "on")
    # Журнал отказов: видно, где агент упёрся в границу, чтобы осознанно расширить доступ.
    DENIED_LOG = LOGS_DIR / "denied.log"

    # Исходники и результат — сама рабочая папка (read-only отключён).
    SOURCE_DIR_NAME = os.getenv("SOURCE_DIR") or WORK_DIR.name
    TARGET_DIR_NAME = os.getenv("TARGET_DIR") or WORK_DIR.name

    @property
    def SOURCE_DIR(self) -> Path:
        return self.WORK_DIR

    @property
    def TARGET_DIR(self) -> Path:
        return self.WORK_DIR

    def load_prompt(self, name: str) -> str:
        """Загружает промпт: сначала .mycoder/prompts/<name>, иначе встроенный."""
        user_path = self.PROMPTS_DIR / name
        if user_path.exists():
            return user_path.read_text(encoding="utf-8")
        bundled = self.BASE_DIR / "prompts" / name
        return bundled.read_text(encoding="utf-8")

    @staticmethod
    def _sha256(path: Path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    @property
    def _seed_manifest(self) -> Path:
        return self.PROMPTS_DIR / ".seed.json"

    def _load_seed_manifest(self) -> dict:
        mf = self._seed_manifest
        if mf.exists():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def _seed_prompts(self):
        """Синхронизирует .mycoder/prompts со встроенными, не затирая ручные правки.

        Манифест .seed.json хранит хэш встроенного файла на момент копирования,
        поэтому устаревание копии перестаёт быть незаметным:
          - копию не правили  -> обновляем до версии из пакета;
          - копию правили     -> не трогаем, но предупреждаем;
          - копии нет          -> создаём;
          - копия от старой версии без манифеста -> сохраняем её как <name>.old и обновляем.
        """
        self.PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
        bundled = self.BASE_DIR / "prompts"
        if not bundled.exists():
            return

        manifest = self._load_seed_manifest()
        for src in bundled.iterdir():
            if not src.is_file():
                continue
            dst = self.PROMPTS_DIR / src.name
            src_hash = self._sha256(src)

            if not dst.exists():
                shutil.copy2(src, dst)
                manifest[src.name] = src_hash
                continue

            dst_hash = self._sha256(dst)
            seeded_hash = manifest.get(src.name)

            if seeded_hash is None:
                # Копия создана версией без манифеста: эталон неизвестен,
                # отличить правку от устаревания нельзя -> бережём копию и обновляем.
                if dst_hash != src_hash:
                    backup = dst.with_name(dst.name + ".old")
                    shutil.copy2(dst, backup)
                    print(f"[WARN] Промпт '{src.name}' устарел и заменён версией из пакета; "
                          f"прежняя копия сохранена как '{backup.name}'")
                shutil.copy2(src, dst)
                manifest[src.name] = src_hash
                continue

            if dst_hash == src_hash:
                manifest[src.name] = src_hash
                continue

            if dst_hash == seeded_hash:
                # Не редактировалось вручную -> безопасно подтягиваем актуальную версию
                shutil.copy2(src, dst)
                manifest[src.name] = src_hash
                print(f"[INFO] Промпт '{src.name}' обновлён до версии из пакета")
            else:
                # Копия отличается и от пакета, и от эталона -> правил человек.
                # Тревожимся только если встроенная версия реально ушла вперёд.
                if src_hash != seeded_hash:
                    print(f"[WARN] Промпт '{src.name}' изменён вручную и ОТСТАЛ от версии пакета. "
                          f"Встроенный вариант: {src}. Обновите копию или удалите её.")

        self._seed_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def __init__(self):
        dirs = [self.DATA_DIR, self.CHECKPOINT_DIR, self.LOGS_DIR]
        if self.RAG_ENABLED:
            # Хранилище и кэш эмбеддингов не создаём, пока RAG реально не включён
            dirs += [self.CHROMA_DIR, self.EMBEDDINGS_DIR]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        self._seed_prompts()

# Создаём ОДИН экземпляр
config = Config()