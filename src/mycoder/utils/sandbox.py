"""Границы доступа инструментов агента к файловой системе (песочница).

Зачем нужен отдельный модуль. Файловые инструменты и раньше проверяли путь через
`file_tools._safe_path(path, WORK_DIR)`, но `run_command` проверял только аргумент
`path` (будущий cwd), а не текст команды: `type C:\\Users\\...`, `del /q D:\\...`,
`python -c "open(r'C:\\x','w')"` проходили свободно. То есть запрет был только в
системном промпте, а не в коде. Здесь собраны все правила в одном месте:
корни доступа, deny-шаблоны, проверка путей и разбор командной строки.

Модель поведения (SANDBOX_MODE=strict, по умолчанию):
  * рабочие корни — WORK_DIR (чтение+запись) плюс ALLOWED_DIRS / READ_ONLY_DIRS;
  * всё вне корней запрещено и на чтение, и на запись; расширить доступ можно только
    явным списком в .env с перезапуском, интерактивных вопросов нет;
  * отказ возвращается как SandboxError, инструменты отдают его строкой с инструкцией
    (исключение модель читает как сбой и пробует обойти).

Ограничение, которое нужно принимать всерьёз: на Windows из user-mode нельзя
полностью запретить дочернему процессу доступ к диску (job object файловую систему
не ограничивает), поэтому сканер команд — гардрейл, а не jail. Он отсекает явные
пути, редиректы, аргументы-пути и пути внутри inline-кода интерпретаторов, но не
знает, что делает сама запущенная программа (инсталляторы, глобальные кэши npm/pip).
Побочную запись в профиль пользователя дополнительно убирает child_env().
"""
import base64
import fnmatch
import os
import re
import shlex
import time
from pathlib import Path
from typing import List, Optional, Tuple

from ..config import config


class SandboxError(PermissionError):
    """Отказ песочницы. Наследуется от PermissionError: старый код, ловящий
    PermissionError (build_tools, list_dir), продолжает работать без изменений."""


# --- Корни доступа -----------------------------------------------------------

_roots_cache: Optional[Tuple[List[Path], List[Path]]] = None


def canonical(p: Path) -> Path:
    """Снимает расширенный префикс Windows (\\\\?\\ и \\\\?\\UNC\\), иначе сравнение
    путей и открытие файлов ведут себя по-разному. На других ОС путь как есть."""
    s = str(p)
    if s.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + s[8:])
    if s.startswith("\\\\?\\"):
        return Path(s[4:])
    return p


def _split_list(raw: str) -> List[str]:
    """Список каталогов: разделитель ';' (в путях встречается ','), но если ';' нет —
    допускаем ','. Пустые элементы отбрасываются."""
    if not raw:
        return []
    sep = ";" if ";" in raw else ","
    return [part.strip() for part in raw.split(sep) if part.strip()]


def _parse_root(item: str) -> Tuple[Path, bool]:
    """'ro:D:\\lib' -> (Path, False) только чтение; 'D:\\refs' -> (Path, True) и на запись."""
    low = item.lower()
    for prefix in ("ro:", "read-only:", "readonly:"):
        if low.startswith(prefix):
            return Path(item[len(prefix):]).expanduser(), False
    for prefix in ("rw:", "read-write:"):
        if low.startswith(prefix):
            return Path(item[len(prefix):]).expanduser(), True
    return Path(item).expanduser(), True


def roots() -> Tuple[List[Path], List[Path]]:
    """(корни чтения+записи, корни только чтения). WORK_DIR всегда первый."""
    global _roots_cache
    if _roots_cache is not None:
        return _roots_cache
    rw: List[Path] = [canonical(config.WORK_DIR.resolve())]
    ro: List[Path] = []
    for raw in _split_list(config.ALLOWED_DIRS):
        path, writable = _parse_root(raw)
        try:
            target = canonical(path.resolve())
        except OSError:
            continue
        (rw if writable else ro).append(target)
    for raw in _split_list(config.READ_ONLY_DIRS):
        path, _ = _parse_root(raw)
        try:
            ro.append(canonical(path.resolve()))
        except OSError:
            continue
    _roots_cache = (rw, ro)
    return _roots_cache


def reset_cache() -> None:
    """Сброс после изменения config (тесты, смена настроек на лету)."""
    global _roots_cache
    _roots_cache = None


def enabled() -> bool:
    return config.SANDBOX_MODE != "off"


def _within(root: Path, target: Path) -> bool:
    """target лежит внутри root (с учётом регистра и '/' vs '\\' на Windows)."""
    b = os.path.normcase(str(root)).rstrip("\\/")
    f = os.path.normcase(str(target))
    if not b:                      # корень POSIX-диска: '/' после rstrip даёт пустую строку
        return f.startswith("/")
    return f == b or f.startswith(b + os.sep) or f.startswith(b + "/")


def _locate(target: Path) -> Tuple[Optional[Path], bool]:
    """(корень, можно_писать) для target; (None, False), если target вне корней."""
    for root in roots()[0]:
        if _within(root, target):
            return root, True
    for root in roots()[1]:
        if _within(root, target):
            return root, False
    return None, False


def is_root(path) -> bool:
    """path совпадает с одним из рабочих корней — такие папки удалять нельзя."""
    try:
        target = os.path.normcase(str(canonical(Path(path).resolve())))
    except OSError:
        return False
    return any(os.path.normcase(str(r)) == target for r in roots()[0])


def is_service_dir(path) -> bool:
    """path — служебная папка агента (DATA_DIR) или файл/папка внутри неё."""
    try:
        target = canonical(Path(path).resolve())
    except OSError:
        return False
    data_dir = canonical(config.DATA_DIR.resolve())
    return target == data_dir or _within(data_dir, target)


# --- Отказ -------------------------------------------------------------------

def _rel_to_roots(target: Path) -> List[str]:
    """Относительные представления target для сверки с DENY_PATTERNS."""
    out: List[str] = []
    for root in list(roots()[0]) + list(roots()[1]):
        try:
            rel = target.relative_to(root)
        except ValueError:
            continue
        out.append(str(rel).replace("\\", "/"))
    return out


def _denied_pattern(target: Path) -> str:
    """Первый совпавший DENY-шаблон ('' если нет). Сверяется с относительным путём
    и с именем файла, поэтому '.env' закрывает и '.mycoder/.env'."""
    if not config.DENY_PATTERNS:
        return ""
    rels = [r.lower() for r in _rel_to_roots(target)]
    name = target.name.lower()
    for pattern in config.DENY_PATTERNS:
        pat = pattern.strip().lower().replace("\\", "/")
        if not pat:
            continue
        if fnmatch.fnmatch(name, pat):
            return pattern.strip()
        for rel in rels:
            if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat.rstrip("/") + "/*"):
                return pattern.strip()
            # '.git/**' должен закрывать и саму папку '.git'
            if pat.endswith("/**") and rel == pat[:-3]:
                return pattern.strip()
    return ""


def _roots_hint() -> str:
    rw, ro = roots()
    parts = [f"{p} (чтение+запись)" for p in rw]
    parts += [f"{p} (только чтение)" for p in ro]
    return "; ".join(parts)


def log_denial(tool: str, subject: str, reason: str) -> None:
    """Журнал отказов: без него пользователь не узнает, что песочница что-то отсекла.
    Ошибка записи журнала не должна ломать сам инструмент."""
    try:
        path = config.DENIED_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {tool or '-'}: {reason} | {subject}\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
        if path.stat().st_size > 256 * 1024:      # журнал не разрастается бесконечно
            tail = path.read_bytes()[-128 * 1024:]
            path.write_bytes(b"[...] " + tail)
    except OSError:
        pass
    try:
        from .metrics import metrics
        metrics.denied += 1
    except Exception:
        pass


def _abs(path, base: Path) -> Path:
    """Абсолютный канонический путь: относительные считаются от base, симлинки
    разрешаются (иначе джанкшен внутри проекта выводил бы запись наружу)."""
    base = canonical(base.resolve())
    raw = str(path or "").strip()
    if not raw:
        return base
    expanded = os.path.expandvars(os.path.expanduser(raw))
    candidate = Path(expanded) if os.path.isabs(expanded) else (base / expanded)
    try:
        return canonical(candidate.resolve())
    except OSError:
        return canonical(candidate)


def _outside_error(action: str, requested: str, target: Path) -> str:
    return (f"Доступ вне рабочей папки запрещён ({action}): '{requested}' → {target}. "
            f"Разрешённые корни: {_roots_hint()}. Чтобы открыть ещё — добавь в "
            f"{config.DATA_DIR / '.env'} строку ALLOWED_DIRS=\"D:\\refs\" (или "
            f"READ_ONLY_DIRS=\"ro:D:\\lib\") и перезапусти агент. "
            f"Обход через run_command тоже блокируется.")


def resolve_read(path, base=None, tool: str = "") -> Path:
    """Путь для чтения. SandboxError — если вне корней или под DENY-шаблон."""
    base = Path(base) if base is not None else config.WORK_DIR
    target = _abs(path, base)
    if not enabled():
        return target
    if _locate(target)[0] is None:
        log_denial(tool or "path", str(path), "вне корней (чтение)")
        raise SandboxError(_outside_error("чтение", str(path), target))
    blocked = _denied_pattern(target)
    if blocked:
        log_denial(tool or "path", str(path), f"DENY_PATTERNS: {blocked}")
        raise SandboxError(
            f"Чтение закрыто шаблоном '{blocked}' (DENY_PATTERNS): '{path}' → {target}. "
            f"Служебные и секретные файлы не читаются; ослабь настройку, если мешает."
        )
    return target


def resolve_write(path, base=None, tool: str = "") -> Path:
    """Путь для записи: только корни чтения+записи; служебная папка закрыта."""
    base = Path(base) if base is not None else config.WORK_DIR
    target = _abs(path, base)
    if not enabled():
        return target
    root, writable = _locate(target)
    if root is None:
        log_denial(tool or "path", str(path), "вне корней (запись)")
        raise SandboxError(_outside_error("запись", str(path), target))
    if not writable:
        log_denial(tool or "path", str(path), f"корень только для чтения: {root}")
        raise SandboxError(
            f"Папка подключена только для чтения ({root}): запись в '{path}' запрещена. "
            f"Для записи добавь её в ALLOWED_DIRS без префикса ro:."
        )
    data_dir = canonical(config.DATA_DIR.resolve())
    if _within(data_dir, target):
        log_denial(tool or "path", str(path), f"служебная папка {data_dir.name}")
        raise SandboxError(
            f"Служебная папка '{data_dir}' принадлежит агенту (логи, чекпоинты, база "
            f"знаний, .env, промпты): изменять её инструментами нельзя. Правь встроенный "
            f"шаблон пакета или попроси пользователя сделать это вручную."
        )
    blocked = _denied_pattern(target)
    if blocked:
        log_denial(tool or "path", str(path), f"DENY_PATTERNS: {blocked}")
        raise SandboxError(
            f"Запись закрыта шаблоном '{blocked}' (DENY_PATTERNS): '{path}' → {target}. "
            f".git, .env и ключи не трогай — работай с файлами проекта."
        )
    return target


# --- Запуск: границы и окружение ---------------------------------------------

def too_broad() -> str:
    """Предупреждение, если рабочая папка = корень диска или домашняя папка:
    формально песочница есть, фактически она покрывает пол-дерева."""
    work = canonical(config.WORK_DIR.resolve())
    try:
        home = canonical(Path.home().resolve())
    except OSError:
        home = None
    if home is not None and work == home:
        return f"рабочая папка совпадает с домашней ({work})"
    if re.fullmatch(r"[A-Za-z]:\\?", str(work)) or str(work) in ("\\", "/"):
        return f"рабочая папка — корень диска ({work})"
    if home is not None and _within(work, home):
        return f"домашняя папка ({home}) лежит внутри рабочей ({work})"
    return ""


def startup_notice() -> str:
    """Строка баннера: границы видны сразу, а не после первого отказа."""
    if not enabled():
        return "⚠ песочница ОТКЛЮЧЕНА (SANDBOX_MODE=off): файлы и команды без ограничений"
    rw, ro = roots()
    extra = ""
    if len(rw) > 1 or ro:
        extra = " | доп. корни: " + ", ".join(str(p) for p in rw[1:] + ro)
    cmd = "проверяются" if config.CHECK_COMMANDS else "без проверки (CHECK_COMMANDS=false)"
    return f"рабочая папка: {rw[0]}{extra} | команды: {cmd}"


def child_env(cwd=None) -> Optional[dict]:
    """Окружение дочернего процесса: кэш и временные файлы уводятся в служебную
    папку, иначе npm/pip пишут в профиль пользователя «мимо» рабочей папки — это
    и есть самый частый случай «агент что-то создал вне проекта».
    None — окружение не меняем (песочница выключена или всё по умолчанию)."""
    if not enabled():
        return None
    if not (config.ISOLATE_TMP or config.ISOLATE_HOME):
        return None
    env = dict(os.environ)
    base = canonical(config.DATA_DIR.resolve()) / "sandbox"
    if config.ISOLATE_TMP:
        tmp = base / "tmp"
        for target in (tmp, base / "npm-cache", base / "pip-cache", base / "xdg-cache"):
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        for key in ("TMP", "TEMP", "TMPDIR"):
            env[key] = str(tmp)
        # npm читает и npm_config_cache, и NPM_CONFIG_CACHE; на Windows регистр неважен,
        # на POSIX важен — ставим оба.
        for key in ("NPM_CONFIG_CACHE", "npm_config_cache"):
            env[key] = str(base / "npm-cache")
        env["PIP_CACHE_DIR"] = str(base / "pip-cache")
        env["XDG_CACHE_HOME"] = str(base / "xdg-cache")
    if config.ISOLATE_HOME:
        home = base / "home"
        try:
            home.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        env["HOME"] = str(home)
        env["USERPROFILE"] = str(home)
    return env


# --- Сканер команд -----------------------------------------------------------
# Текст команды разбирается «как текст», а не как AST: cmd.exe и powershell
# экранируют кавычки по-разному, а inline-код интерпретатора (python -c "...")
# всё равно остаётся частью строки. Это гардрейл: явные пути, редиректы,
# аргументы-пути и смена папки наружу отсекаются, но программа, которая пишет
# «внутрь себя» (инсталлятор, глобальный npm), отсюда невидима.

_TAIL = r"[^\s\"'`,;|<>()]*"

# URL (http://, git@host:, ssh://) — не пути агента: без маски «https://x» даёт
# ложный «диск» s:// и команда блокируется по несуществующей причине.
_URL_RE = re.compile(r"(?<![\w.])[A-Za-z][A-Za-z0-9+.\-]*://\S+")

# Путь-подобные литералы: диск, UNC, %ENV%\, ~/, $env:X\, известные POSIX-корни
# и «лесенки» ../ ..\ (единственный способ уйти наружу относительным путём).
_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9._+-])[A-Za-z]:[\\/]" + _TAIL
    + r"|\\\\[^" + r"\s\"'`,;|<>()" + r"]+"
    + r"|%" + r"[A-Za-z_][A-Za-z0-9_]*" + r"%[\\/]" + _TAIL
    + r"|~[\\/]" + _TAIL
    + r"|\$env:" + r"[A-Za-z_][A-Za-z0-9_]*(?:[\\/]" + _TAIL + r")?"
    + r"|/(?:usr|etc|var|home|tmp|opt|root|mnt|media|proc|sys|dev|srv|run)(?:[\\/]" + _TAIL + r")?"
    + r"|(?:\.\.[\\/])+" + _TAIL
)

# Смена рабочей папки: «cd .. && type secret.txt» не содержит путей, но выводит
# из-под песочницы — проверяем цель перехода так же, как путь.
_CD_RE = re.compile(
    r"(?:(?:^|[\s;&|])(?:cd|chdir|pushd|set-location|sl)(?![A-Za-z0-9_])\s*"
    r"(?P<t>\"[^\"]+\"|'[^']+'|[^\s|&;]+))", re.IGNORECASE)

# Перенаправления: 1>, >>, 2>, >"файл"
_REDIR_RE = re.compile(
    r"(?:\d>>?|\d?>)(?P<t>\s*\"[^\"]+\"|\s*'[^']+'|\s*[^\s|&;<>()]+)")

_PATH_FLAGS = {
    "-c", "-C", "-d", "-f", "-file", "--file", "-o", "-O", "--out", "--output",
    "--output-dir", "--outdir", "--outputdir", "--prefix", "--directory", "--dir",
    "--root", "--target", "--git-dir", "--work-tree", "--namespace", "--cache-dir",
    "--savedir", "--install-dir", "--manifest", "--project", "--project-dir",
    "--path", "--config", "--from-file", "--to", "--dest", "--destination",
    "--exclude-from",
}
_WRITE_FLAGS = {"-o", "-O", "--out", "--output", "--output-dir", "--outdir",
                "--outputdir", "--savedir", "--target", "--dest", "--destination",
                "--file", "-file", "--from-file", "-f"}
# tar -czf x.tar / zip -rf x.zip: путь идёт значением составного флага с 'f'
_F_COMPOUND = re.compile(r"-[a-zA-Z]*f[a-zA-Z]*")
# Исполняемые файлы запускаем и снаружи: иначе не работают git, python, npm из PATH
_EXEC_EXTS = {".exe", ".bat", ".cmd", ".com"}


def _looks_pathy(token: str) -> bool:
    if token in (".", "..", "~", "/"):
        return True
    return bool(_PATH_RE.search(token))


def _is_docker_invocation(text: str) -> bool:
    r"""Сама команда — запуск docker/docker-compose (первый токен), а не путь-аргумент.

    Покрывает `docker …`, `docker.exe …`, `docker compose …`,
    `C:\Program Files\Docker\…\docker.exe …` (кавычки вокруг пути с пробелами
    учитываются shlex'ом). `sudo docker` / docker не первым токеном не
    распознаются — обход только когда docker и есть выполняемая команда.
    """
    try:
        toks = shlex.split(text, posix=True)
    except ValueError:
        toks = text.split()
    if not toks:
        return False
    first = toks[0].strip().strip("\"").strip("'")
    name = os.path.basename(first).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name in ("docker", "docker-compose")


def _check_literal(raw, cwd: Path, problems: List[str], kind: str, write: bool = False) -> None:
    """Один путь-кандидат из команды: развернуть, разрешить, проверить границы."""
    # Точку не снимаем: '..' — это путь наверх, а не конец предложения.
    token = str(raw).strip().strip("\"'").rstrip(",;:)]")
    if not token or not _looks_pathy(token):
        return
    expanded = os.path.expandvars(os.path.expanduser(token))
    # POSIX-абсолютные пути проверяем только когда они существуют: в sed/awk
    # 's|/usr/local|/opt|g' — это текст шаблона, а не обращение к файлу.
    if expanded.startswith("/") and os.name == "nt" and not os.path.exists(expanded):
        return
    target = _abs(expanded, cwd)
    if target.is_file() and target.suffix.lower() in _EXEC_EXTS:
        return
    root, writable = _locate(target)
    if root is None:
        problems.append(f"{kind}: «{token}» → {target} — вне рабочих корней")
        return
    if write and not writable:
        problems.append(f"{kind}: «{token}» → {root} подключена только для чтения")
        return
    blocked = _denied_pattern(target)
    if blocked:
        problems.append(f"{kind}: «{token}» → закрыто шаблоном '{blocked}'")


def _tokens(text: str) -> List[str]:
    """Разбор на токены без выбрасывания кавычек (posix=False сохраняет обратные
    слэши в путях Windows). Ошибка разбора — наивный split."""
    try:
        return shlex.split(text, posix=False)
    except ValueError:
        return text.split()


def _flag_pairs(text: str) -> List[Tuple[str, str, bool]]:
    """Пары (флаг, значение-путь, это запись): только для флагов из белого списка
    и составных вида -czf, у которых следующий токен — файл."""
    toks = _tokens(text)
    bare = {f.lstrip("-").replace("_", "-").lower() for f in _PATH_FLAGS}
    out: List[Tuple[str, str, bool]] = []
    i = 0
    while i < len(toks):
        raw = str(toks[i]).strip("\"'")
        low = raw.lower()
        value = None
        step = 1
        if low in _PATH_FLAGS and i + 1 < len(toks):
            value, step = toks[i + 1], 2
        elif "=" in low and low.split("=", 1)[0].lstrip("-").replace("_", "-") in bare:
            value = raw.split("=", 1)[1]
        elif not low.startswith("--") and _F_COMPOUND.fullmatch(low) and i + 1 < len(toks):
            value, step = toks[i + 1], 2
        i += step
        if value:
            out.append((low, str(value), low in _WRITE_FLAGS))
    return out


def _check_denied_names(text: str, cwd: Path, problems: List[str]) -> None:
    """Имена закрытых файлов внутри команд: `python -c "open('.env','w')"` не содержит
    пути, но обращается к файлу, который песочница бережёт. Проверяются и токены, и
    подстроки: shell склеивает кавычки, и shlex видит их иначе, чем cmd.exe."""
    if not config.DENY_PATTERNS:
        return
    seen = set()
    for tok in _tokens(text) + re.findall(r"[^\s\"'`,;|<>()]+", text):
        t = tok.strip("\"'")
        if not t or t.startswith("-") or len(t) > 120 or t.lower() in seen:
            continue
        seen.add(t.lower())
        if "/" not in t and "\\" not in t and "." not in t:
            continue
        target = _abs(t, cwd)
        if _locate(target)[0] is None:      # снаружи — правило про границы уже сработало
            continue
        blocked = _denied_pattern(target)
        if blocked:
            problems.append(f"обращение к закрытому файлу: «{t}» → шаблон '{blocked}'")


def _scan_encoded(text: str, cwd: Path) -> List[str]:
    """powershell -EncodedCommand <base64>: содержимое разворачивается и сканируется.
    Недекодируемое тело в strict режиме — тоже нарушение (проверить нельзя)."""
    out: List[str] = []
    if not config.STRICT_INTERPRETERS:
        return out
    enc = re.compile(r"(?i)(?:^|[\s\"'])(?:-enc|-e?c|-encodedcommand|-command-encoded)"
                     r"(?:\s+|=)(?P<b64>[A-Za-z0-9+/]{16,}={0,2})")
    for m in enc.finditer(text):
        blob = m.group("b64")
        decoded = ""
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4))
            decoded = raw.decode("utf-16-le", errors="replace")
            if decoded.count("\x00") > len(decoded) // 2:
                decoded = raw.decode("utf-8", errors="replace")
        except Exception:
            decoded = ""
        if not decoded.strip():
            out.append("base64-обёртка (-EncodedCommand) не разбирается — что делает "
                       "команда, проверить нельзя")
            continue
        for mm in _PATH_RE.finditer(_URL_RE.sub(" ", decoded)):
            _check_literal(mm.group(), cwd, out, "путь внутри -EncodedCommand")
    return out


def check_command(command, cwd=None) -> List[str]:
    """Список нарушений границ в тексте команды; пусто — команда проходит.
    Строки человекочитаемые: их отдаёт модели run_command как причину отказа."""
    if not enabled() or not config.CHECK_COMMANDS:
        return []
    text = command if isinstance(command, str) else " ".join(str(c) for c in command)
    if not text.strip():
        return []

    # Docker-команды (запуск контейнеров/образов/compose) из проверки путей песочницей
    # исключаются: `-v`/`--mount`/`-f`/`--name` несут абсолютные хост-пути вне рабочей
    # папки, и это легальный dev-workflow, а не обход песочницы. Не-docker команды
    # проверяются как раньше. (docker не первым токеном / `sudo docker` не обходятся.)
    if _is_docker_invocation(text):
        return []

    base = Path(cwd) if cwd else config.WORK_DIR
    problems: List[str] = []
    seen = set()
    scanned = _URL_RE.sub(" ", text)   # URL — не пути агента, маскируем до поиска литералов
    for m in _PATH_RE.finditer(scanned):
        raw = m.group()
        if raw.lower() in seen:
            continue
        seen.add(raw.lower())
        _check_literal(raw, base, problems, "путь в команде")
    for m in _CD_RE.finditer(text):
        _check_literal(m.group("t"), base, problems, "выход за пределы папки (cd)", write=True)
    for m in _REDIR_RE.finditer(text):
        _check_literal(m.group("t"), base, problems, "перенаправление (запись)", write=True)
    for flag, value, is_write in _flag_pairs(text):
        _check_literal(value, base, problems, f"аргумент {flag}", write=is_write)
    _check_denied_names(text, base, problems)
    problems += _scan_encoded(text, base)
    return list(dict.fromkeys(problems))


def denial_text(command, problems: List[str], tool: str = "run_command") -> str:
    """Готовый ответ инструмента: что именно запрещено и как поступить легально.
    Строкой, а не исключением — иначе модель видит сбой и ищет обход."""
    subject = command if isinstance(command, str) else " ".join(map(str, command))
    log_denial(tool, subject, "; ".join(problems)[:300])
    return ("❌ Команда заблокирована песочницей: выход за пределы рабочей папки.\n  - "
            + "\n  - ".join(problems[:6])
            + f"\nРабочая папка: {roots()[0][0]}."
            + "\nВарианты: сделай это внутри рабочей папки; попроси пользователя добавить"
              f" путь в ALLOWED_DIRS ({config.DATA_DIR / '.env'}); опасную команду он может"
              " выполнить сам; SANDBOX_MODE=off снимает ограничения совсем."
              "\nНе пытайся обойти ограничение другим способом.")
