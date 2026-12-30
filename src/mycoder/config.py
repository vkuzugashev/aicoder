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


class McpServerConfig:
    """Один внешний MCP-сервер: куда подключаться и с какими заголовками."""
    __slots__ = ("name", "url", "headers", "timeout")

    def __init__(self, name: str, url: str, headers: dict, timeout=None):
        self.name = name
        self.url = url
        self.headers = headers
        self.timeout = timeout  # None -> дефолт MCP_TIMEOUT


def _parse_mcp_headers(raw: str) -> dict:
    """'KEY=VAL;KEY2=VAL2' -> {'KEY': 'VAL', 'KEY2': 'VAL2'}. Пусто -> {}."""
    headers = {}
    for part in (raw or "").split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if key:
            headers[key] = value
    return headers


def _parse_mcp_servers() -> list:
    """
    Собирает список MCP-серверов из нумерованных переменных MCP_N_* (N=1..K).

    Каждый сервер: MCP_N_NAME (обязательно), MCP_N_URL (обязательно),
    MCP_N_HEADERS (опц.), MCP_N_TIMEOUT (опц.). Пустой MCP_N_NAME или пропуск
    номера завершает сканирование. Возвращает список McpServerConfig.
    """
    servers = []
    n = 1
    while True:
        name = (os.getenv(f"MCP_{n}_NAME") or "").strip()
        if not name:
            break
        url = (os.getenv(f"MCP_{n}_URL") or "").strip()
        if not url:
            # Сервер без URL бесполезен: пропускаем, но не рвём весь список.
            n += 1
            continue
        timeout_raw = (os.getenv(f"MCP_{n}_TIMEOUT") or "").strip()
        try:
            timeout = max(1, int(timeout_raw)) if timeout_raw else None
        except ValueError:
            timeout = None
        servers.append(McpServerConfig(
            name=name,
            url=url,
            headers=_parse_mcp_headers(os.getenv(f"MCP_{n}_HEADERS") or ""),
            timeout=timeout,
        ))
        n += 1
    return servers


class Config:
    # API
    MODEL_NAME = os.getenv("MODEL_NAME", "")
    MODEL_URL = os.getenv("MODEL_URL", "https://foundation-models.api.cloud.ru/v1")
    API_KEY = os.getenv("API_KEY", "")
    
    # Модель
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.5"))
    MAX_TOKENS = int(os.getenv("MAX_TOKENS_RESPONSE", "4096"))
    TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))

    # Ретраи вызова модели: 429 (rate limit), 5xx и сетевые ошибки повторяются,
    # пока лимит провайдера не восстановится. Без ретраев один 429 на любом
    # шаге графа убивает весь ход (call_model возвращает ERROR, граф уходит в END).
    MAX_RETRIES = max(0, int(os.getenv("MAX_RETRIES", "6")))          # попыток после первой
    RETRY_BASE_DELAY = max(0.1, float(os.getenv("RETRY_BASE_DELAY", "2.0")))   # стартовая задержка, сек
    RETRY_MULTIPLIER = max(1.0, float(os.getenv("RETRY_MULTIPLIER", "2.0")))   # множитель экспоненты
    RETRY_MAX_DELAY = max(1.0, float(os.getenv("RETRY_MAX_DELAY", "60.0")))    # потолок задержки, сек

    # Лимиты инструментов работы с файлами (учёт малого лимита ответа модели)
    # Строк за один read_file по умолчанию. Файл, который целиком влезает в этот
    # лимит (и в символьный бюджет, см. _read_char_budget), отдаётся ОДНИМ вызовом:
    # меньше повторных чтений «хвоста» файла, в контексте сразу весь нужный текст.
    MAX_READ_LINES = int(os.getenv("MAX_READ_LINES", "400"))
    MAX_READ_CHARS = int(os.getenv("MAX_READ_CHARS", "12000"))    # символов за один read_file (защита от длинных строк)
    MAX_LIST_ITEMS = int(os.getenv("MAX_LIST_ITEMS", "200"))      # позиций за один list_dir
    MAX_WRITE_CHUNK = int(os.getenv("MAX_WRITE_CHUNK", "2000"))   # ориентир символов на один write/append
    # Защита от «карусели чтения»: read_file одного и того же неизменённого файла
    # с тем же диапазоном. Модель видит в окне свёрнутый вывод и читает заново,
    # хотя содержимое уже было получено. Начиная с READ_REPEAT_WARN-го повтора
    # результат дополняется предупреждением, с READ_REPEAT_BLOCK-го — не читается
    # вовсе (инструмент возвращает отказ с инструкцией). 0 — не ограничивать.
    READ_REPEAT_WARN = int(os.getenv("READ_REPEAT_WARN", "2"))
    READ_REPEAT_BLOCK = int(os.getenv("READ_REPEAT_BLOCK", "3"))
    # Защита от «карусели» со СДВИГОМ диапазона: read_file того же неизменённого
    # файла, но с другими start_line/end_line (40–77 → 40–78 → 39–78 …). Ключ
    # повтора здесь — путь + покрытые строки, а не точные границы. Новый диапазон,
    # который уже прочитан более чем на READ_PATH_OVERLAP_PERCENT %, считается
    # повтором: с READ_PATH_WARN-го такого чтения — предупреждение, с
    # READ_PATH_BLOCK-го — отказ. Чтение НОВЫХ участков (порционный обход файла)
    # не блокируется никогда. 0 — не ограничивать.
    READ_PATH_WARN = int(os.getenv("READ_PATH_WARN", "2"))
    READ_PATH_BLOCK = int(os.getenv("READ_PATH_BLOCK", "3"))
    READ_PATH_OVERLAP_PERCENT = int(os.getenv("READ_PATH_OVERLAP_PERCENT", "90"))

    # Запуск команд (run_command)
    SHELL_TIMEOUT = int(os.getenv("SHELL_TIMEOUT", "120"))        # секунд по умолчанию
    MAX_CMD_OUTPUT = int(os.getenv("MAX_CMD_OUTPUT", "4000"))     # символов вывода, выше — обрезать
    ALLOW_SHELL = os.getenv("ALLOW_SHELL", "true").lower() in ("1", "true", "yes", "on")
    # На сколько секунд дробится ожидание команды: поток освобождается чаще, поэтому
    # прерывание/таймаут срабатывают почти сразу и обновляется строка «⏳ выполняется Ns».
    CMD_PROGRESS_INTERVAL = max(1, int(os.getenv("CMD_PROGRESS_INTERVAL", "10")))
    
    # Контекст: реальное окно модели (дефолт консервативный, уточняется из ответа API)
    MAX_CONTEXT = int(os.getenv("MAX_CONTEXT_TOKENS", "32768"))
    # Символов на токен: ~4 для английского, ~2.5 для русского текста
    CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", "2.5"))
    # Калибровка бюджета по фактическому input_tokens из usage_metadata:
    # если реальное окно оказалось крупнее/мельче оценки, следующий шаг
    # пересобирает окно с уточненным бюджетом. Без этого ручка CHARS_PER_TOKEN
    # остаётся единственной точкой калибровки и грубой.
    CALIBRATE_BUDGET = os.getenv("CALIBRATE_BUDGET", "true").lower() in ("1", "true", "yes", "on")
    # С этого процента заполнения бюджета включаются «предупредительные» ступени
    # (микро-компакт выводов, обрезка аргументов записи). Ниже порога окно не
    # трогается вовсе: контент прочитанных файлов остаётся в контексте, пока
    # в этом есть место. Аварийные ступени (сжатие, вытеснение) работают
    # независимо от порога — только при реальной нехватке бюджета.
    COMPACT_START_PERCENT = int(os.getenv("COMPACT_START_PERCENT", "40"))
    # Модель сама управляет контекстом: инструмент drop_context(ref) позволяет
    # ей явно удалить из окна вывод, который она уже использовала. Вызванный
    # инструмент помечает аргументы, а fit_window сворачивает помеченные
    # сообщения в пометку. При false инструмент не выдаётся модели, механика
    # сворачивания пометок не работает — только автоматические ступени.
    MODEL_CONTEXT_CONTROL = os.getenv("MODEL_CONTEXT_CONTROL", "true").lower() in ("1", "true", "yes", "on")
    # Микро-компакт: старые раздутые выводы сворачиваются до ссылки и пары строк.
    # Пороги по умолчанию расчётные от размера окна (см. свойства ниже);
    # переменные окружения остаются как ручной override для особых случаев.
    COMPACT_TOOL_OUTPUTS = os.getenv("COMPACT_TOOL_OUTPUTS", "true").lower() in ("1", "true", "yes", "on")
    COMPACT_HEAD_LINES = int(os.getenv("COMPACT_HEAD_LINES", "3"))           # строк с начала
    COMPACT_TAIL_LINES = int(os.getenv("COMPACT_TAIL_LINES", "2"))           # строк с конца
    # Аргументы записи в ходах модели: тело файла после успешной записи не нужно держать в окне
    TRIM_CALL_ARGS = os.getenv("TRIM_CALL_ARGS", "true").lower() in ("1", "true", "yes", "on")
    # Индикатор заполнения окна: step (на каждый шаг) | turn (итог хода) | off
    CTX_INDICATOR = os.getenv("CTX_INDICATOR", "step").strip().lower()
    CTX_BAR_WIDTH = int(os.getenv("CTX_BAR_WIDTH", "28"))
    CTX_WARN_PERCENT = int(os.getenv("CTX_WARN_PERCENT", "80"))

    # ===== РАСЧЁТНЫЕ ПОРОГИ КОНТЕКСТА =====
    # Единая ручка — размер окна (MAX_CONTEXT). Все пороги ниже по умолчанию
    # выражаются в долях от него, чтобы поведение не зависело от того, работает
    # ли агент на 8k, 32k или 262k окне. Ручные значения из окружения
    # перекрывают расчётные (override), как и раньше.
    #
    # _env(name, computed): если переменная задана в окружении — её значение,
    # иначе расчётное. Так существующие .env продолжают работать без изменений.
    @staticmethod
    def _env(name: str, computed: int) -> int:
        raw = os.getenv(name)
        if raw is None or not str(raw).strip():
            return computed
        try:
            return int(str(raw).strip())
        except ValueError:
            return computed

    @property
    def _ctx_safety(self) -> int:
        """Запас на погрешность: 2% окна, минимум 1024."""
        return self._env("CONTEXT_SAFETY", max(1024, int(self.MAX_CONTEXT * 0.02)))

    @property
    def _tool_output_limit(self) -> int:
        """Потолок одного вывода: 5% окна, минимум 4000 симв."""
        return self._env("MAX_TOOL_OUTPUT", max(4000, int(self.MAX_CONTEXT * 0.05 * self.CHARS_PER_TOKEN)))

    @property
    def _read_char_budget(self) -> int:
        """Символьный бюджет одного read_file: не больше потолка одного вывода.

        MAX_READ_CHARS задаёт «сколько отдаём», _tool_output_limit — «сколько всего
        может лежать в окне от одного вывода». Если первое больше второго, ступень
        _clip_tool_outputs (utils/context.py) молча срезает результат: модель думает,
        что прочитала диапазон целиком, а в окне только его начало. Поэтому бюджет
        чтения ограничиваем потолком вывода с запасом на заголовок.
        """
        return max(2000, min(self.MAX_READ_CHARS, self._tool_output_limit - 400))

    @property
    def _compact_min_chars(self) -> int:
        """Вывод длиннее 1% окна считается раздутым (минимум 1200 симв.)."""
        return self._env("COMPACT_MIN_CHARS", max(1200, int(self.MAX_CONTEXT * 0.01 * self.CHARS_PER_TOKEN)))

    @property
    def _compact_excerpt_chars(self) -> int:
        """Потолок замены: 0.5% окна (минимум 700 симв.)."""
        return self._env("COMPACT_EXCERPT_CHARS", max(700, int(self.MAX_CONTEXT * 0.005 * self.CHARS_PER_TOKEN)))

    @property
    def _trim_min_chars(self) -> int:
        """Тело аргумента длиннее 0.5% окна сворачивается (минимум 600 симв.)."""
        return self._env("TRIM_MIN_CHARS", max(600, int(self.MAX_CONTEXT * 0.005 * self.CHARS_PER_TOKEN)))

    @property
    def _trim_excerpt_chars(self) -> int:
        """Потолок пометки вместо тела: 0.1% окна (минимум 140 симв.)."""
        return self._env("TRIM_EXCERPT_CHARS", max(140, int(self.MAX_CONTEXT * 0.001 * self.CHARS_PER_TOKEN)))

    @property
    def _compact_keep_recent(self) -> int:
        """Свежих выводов, которые не трогаем: КОЛИЧЕСТВО сообщений (по умолчанию 6).

        Раньше считалось как 2% бюджета в токенах (тысячи) и использовалось как
        число сообщений — из-за этого «свежими» оказывалась вся история, и
        микро-компакт/обрезка аргументов никогда не срабатывали, оставляя только
        вытеснение. Свежих выводов немного, поэтому задаём их штуками.
        """
        return max(0, self._env("COMPACT_KEEP_RECENT", 6))

    @property
    def _trim_keep_recent(self) -> int:
        """Свежих вызовов, которые не трогаем: КОЛИЧЕСТВО (по умолчанию 4)."""
        return max(0, self._env("TRIM_KEEP_RECENT", 4))

    @property
    def _keep_recent_tool_outputs(self) -> int:
        """Свежих выводов для аварийного сжатия: КОЛИЧЕСТВО (по умолчанию 3)."""
        return max(0, self._env("KEEP_RECENT_TOOL_OUTPUTS", 3))

    @property
    def _keep_last_messages(self) -> int:
        """Верхняя граница окна по числу сообщений: 10% бюджета, минимум 10.
        При больших окнах по факту отключается — окном управляют токены."""
        return self._env("KEEP_LAST_MESSAGES", max(10, int(self._budget() * 0.10)))

    def _budget(self) -> int:
        """Бюджет диалога без системного блока: от него считаются «свежие» пороги."""
        return max(512, self.MAX_CONTEXT - self.MAX_TOKENS - self._ctx_safety)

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

    # RepoMap — статическая карта кода (структура/символы/импорты/граф вызовов).
    # Дополняет RAG: RAG ищет «смысл» по чанкам, карта — «где объявлено и кто зовёт».
    # По умолчанию выключена, как и RAG: инструмент добавляет пакет грамматик и
    # блок контекста. При включении карта строится один раз и кэшируется по mtime.
    REPO_MAP_ENABLED = os.getenv("REPO_MAP_ENABLED", "false").lower() in ("1", "true", "yes", "on")
    # Вставлять карту в системный контекст (сверху, после PROJECT_STATE).
    # false — модель вызывает инструмент repo_map сама, когда он нужен.
    REPO_MAP_IN_PROMPT = os.getenv("REPO_MAP_IN_PROMPT", "false").lower() in ("1", "true", "yes", "on")
    REPO_MAP_BUDGET = int(os.getenv("REPO_MAP_BUDGET", "6000"))        # символов на карту
    REPO_MAP_MAX_DEPTH = int(os.getenv("REPO_MAP_MAX_DEPTH", "0"))      # 0 — без ограничения
    REPO_MAP_MAX_FILES = int(os.getenv("REPO_MAP_MAX_FILES", "5000"))

    # Внешние MCP-серверы (Jira, Confluence, GitLab и т.п.): агент только ПОДКЛЮЧАЕТСЯ
    # к ним по URL (streamable HTTP) и получает их инструменты. Своих серверов агент не
    # запускает. Серверы задаются нумерованными переменными MCP_N_* (N=1..K):
    #   MCP_N_NAME    — имя (префикс инструментов: mcp_<name>_<tool>)
    #   MCP_N_URL     — endpoint MCP-сервера
    #   MCP_N_HEADERS — заголовки, "KEY=VAL;KEY2=VAL2" (например Authorization=Bearer ...)
    #   MCP_N_TIMEOUT — таймаут вызова инструмента, сек (дефолт MCP_TIMEOUT)
    # Пустой MCP_N_NAME (или пропуск номера) завершает список. По умолчанию выключено.
    MCP_ENABLED = os.getenv("MCP_ENABLED", "false").lower() in ("1", "true", "yes", "on")
    MCP_TIMEOUT = max(1, int(os.getenv("MCP_TIMEOUT", "60")))
    # Пауза перед единственным автоматическим повтором вызова MCP-инструмента
    # после транспортной ошибки (обрыв/таймаут/рестарт сервера), сек.
    MCP_RETRY_DELAY = max(0.0, float(os.getenv("MCP_RETRY_DELAY", "1.0")))
    MCP_SERVERS = _parse_mcp_servers()
    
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
    # Бюджет действий на ход: сколько вызовов инструментов допустимо за один ход.
    # RECURSION_LIMIT считает шаги графа и при поднятом лимите не мешает модели
    # делать сотни однотипных вызовов. Достижение бюджета — graceful stop с резюме
    # (как по RECURSION_LIMIT). 0 — не ограничивать.
    MAX_ACTIONS_PER_TURN = max(0, int(os.getenv("MAX_ACTIONS_PER_TURN", "80")))
    # Жёсткий предохранитель поверх MAX_ACTIONS_PER_TURN: даже если бюджет
    # отключён (0) или задрат в .env, ход всё равно не может длиться бесконечно
    # (реальный инцидент: 541 вызов инструментов за час). 0 — не ограничивать.
    ACTIONS_HARD_LIMIT = max(0, int(os.getenv("ACTIONS_HARD_LIMIT", "400")))

    # Защита от зацикливания: детектор повторяющихся вызовов инструментов.
    # Если один и тот же вызов (name + ключевые args) повторяется LOOP_THRESHOLD
    # раз в последних LOOP_WINDOW вызовах хода — модель получает подталкивание;
    # при повторном зацикливании ход завершается gracefully (резюме + пометка в тред).
    # RECURSION_LIMIT остаётся жёстким потолком «на всякий случай».
    LOOP_DETECT = os.getenv("LOOP_DETECT", "true").lower() in ("1", "true", "yes", "on")
    LOOP_THRESHOLD = int(os.getenv("LOOP_THRESHOLD", "3"))
    # Окно детектора: 12 (а не 6) — «карусель» из 3–4 разных вызовов, повторяющаяся
    # по кругу, в окно 6 не попадает вовсе (каждый ключ встречается 1–2 раза).
    LOOP_WINDOW = int(os.getenv("LOOP_WINDOW", "12"))
    # Спросить модель до остановки: при повторном зацикливании модель получает вопрос
    # (LOOP=YES — застряла / LOOP=NO — осознанно продолжает). YES или нечитаемый
    # ответ — graceful stop; NO — ход продолжается, но не чаще LOOP_MAX_OVERRIDES
    # раз за ход (защита от вечного «LOOP=NO»).
    LOOP_ASK = os.getenv("LOOP_ASK", "true").lower() in ("1", "true", "yes", "on")
    LOOP_MAX_OVERRIDES = max(0, int(os.getenv("LOOP_MAX_OVERRIDES", "1")))

    # Транскрипт для пост-анализа: каждый ход пишется в .mycoder/transcripts/<turn_id>.jsonl
    # (сообщения, tool_calls, tool_results, токены, время). Полезно для отладки и аудита.
    TRANSCRIPT_ENABLED = os.getenv("TRANSCRIPT_ENABLED", "false").lower() in ("1", "true", "yes", "on")

    # Approval-механизм: спрашивать пользователя перед выполнением команд/изменением файлов.
    # По умолчанию false (для обратной совместимости). При true — агент вызывает ask_user
    # перед run_command/edit_file/write_file/append_file.
    APPROVE_COMMANDS = os.getenv("APPROVE_COMMANDS", "false").lower() in ("1", "true", "yes", "on")
    APPROVE_FILES = os.getenv("APPROVE_FILES", "false").lower() in ("1", "true", "yes", "on")

    # Логирование: уровень (DEBUG/INFO/WARNING/ERROR) и формат (text/json).
    # DEBUG — подробные логи (prompt, ответ модели, полный результат инструментов).
    # INFO — ключевые события (контекст, шаги, вызовы инструментов, MCP).
    # WARNING — только предупреждения и ошибки (по умолчанию для обратной совместимости).
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
    LOG_FORMAT = os.getenv("LOG_FORMAT", "text").lower()  # text или json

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
    # Сколько последних чекпоинтов каждого треда хранить (остальные удаляются,
    # чтобы checkpoint.sqlite не рос бесконечно). 1 = только последний чекпоинт.
    CHECKPOINT_KEEP = max(1, int(os.getenv("CHECKPOINT_KEEP", "5")))
    # Как часто после чистки делать VACUUM (каждые N чисток; 0 — никогда).
    # VACUUM физически уменьшает файл, но дорогая операция — не каждый ход.
    CHECKPOINT_VACUUM_EVERY = max(0, int(os.getenv("CHECKPOINT_VACUUM_EVERY", "5")))
    # Писать сжатое fit_window окно обратно в state.messages (иначе чекпоинт
    # копит всю историю и растёт до GB). false = прежнее append-only поведение.
    PERSIST_COMPACTED_WINDOW = os.getenv("PERSIST_COMPACTED_WINDOW", "true").lower() in ("1", "true", "yes", "on")
    CHROMA_DIR = DATA_DIR / "chroma_db"
    LOGS_DIR = DATA_DIR / "logs"
    EMBEDDINGS_DIR = DATA_DIR / "embeddings_cache"
    # Пользовательские промпты здесь замещают встроенные (BASE_DIR / "prompts")
    PROMPTS_DIR = DATA_DIR / "prompts"
    # Уровень 1: единственный артефакт состояния проекта (вне контекста)
    PROJECT_STATE_FILE = DATA_DIR / "PROJECT_STATE.md"
    # Уровень 2: план текущей задачи (живёт только время выполнения пункта)
    PLAN_FILE = DATA_DIR / "active_plan.json"
    # Кэш карты репозитория (RepoMap): {"version": 1, "files": {rel: entry}}
    REPO_MAP_CACHE = DATA_DIR / "repo_map.json"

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