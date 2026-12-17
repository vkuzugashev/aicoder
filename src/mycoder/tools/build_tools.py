"""Запуск внешних команд (npm install/build, произвольный shell).

Все три инструмента идут через tools/processes.py: дочерний процесс регистрируется в
реестре и ожидается сегментами по CMD_PROGRESS_INTERVAL, поэтому ход прерывается в
любой момент — дерево процессов убивается, поток исполнителя освобождается, а в консоли
виден прогресс. Прямой subprocess.run так не умеет: он держит поток до конца таймаута,
и отмена хода выглядит как зависание агента.
"""
from langchain_core.tools import tool

from ..config import config
from ..utils import sandbox
from ..utils.sandbox import SandboxError
from ..utils.streams import say
from . import processes


def _clip(text: str, limit: int = 0) -> str:
    """Обрезает вывод команды или сборки до MAX_CMD_OUTPUT с пометкой об объёме."""
    limit = limit or config.MAX_CMD_OUTPUT
    text = (text or "").strip()
    if len(text) > limit:
        return text[:limit] + f"\n…[вывод обрезан, всего {len(text)} симв.]"
    return text


def _interrupted(res) -> str:
    """Ответ инструмента, если команду сняли прерыванием хода (не таймаутом)."""
    if not res.interrupted:
        return ""
    return (f"❌ Прервано пользователем на {res.elapsed:.0f}s: {res.command}. "
            f"Процесс и его потомки убиты; результат команды неполный.")



@tool
def npm_install(path: str, options: str = ''):
    """
    Выполнение установки пакетов, для вызова передать путь к папке с проектом и опции установки
    """
    try:
        full_path = sandbox.resolve_write(path, tool="npm_install")
        command = f'npm install {options}'
        problems = sandbox.check_command(command, full_path)
        if problems:
            return sandbox.denial_text(command, problems, "npm_install")
        say(f"🖥️ Выполняется: {command}  (лимит 120s, Ctrl+Break прервёт)")
        res = processes.run_shell(command, cwd=str(full_path), timeout=120,
                                  label=f"npm install {options}".strip(),
                                  env=sandbox.child_env(full_path))
        if _interrupted(res):
            say("   ⛔ прервано пользователем")
            return _interrupted(res)
        if res.timed_out:
            return "❌ Команда выполнялась слишком долго (>120 сек), процесс убит"
        output = res.stdout if res.stdout else res.stderr if res.stderr else "✅ Выполнено (нет вывода)"
        return _clip(output)
    except SandboxError as e:
        return f"❌ {e}"
    except Exception as e:
        return f"Ошибка: {str(e)}"


@tool
def npm_build(path: str, options: str = ''):
    """
    Построение проекта. 
    Параметры:
    - path: путь к папке с проектом (например, 'api' или 'client')
    - options: дополнительные опции сборки
    """
    try:
        full_path = sandbox.resolve_write(path, tool="npm_build")
        
        # Проверяем наличие package.json
        package_json = full_path / 'package.json'
        if not package_json.exists():
            return f"❌ package.json не найден в {path}"
        
        # Безопасная команда
        command = ['npm', 'run', 'build']
        if options:
            command.extend(options.split())
        problems = sandbox.check_command(command, full_path)
        if problems:
            return sandbox.denial_text(command, problems, "npm_build")
        
        say(f"🖥️ Выполняется: {' '.join(command)}")
        say(f"   Папка: {full_path} (лимит 180s, Ctrl+Break прервёт)")
        
        res = processes.run_shell(command, cwd=str(full_path), timeout=180, shell=False,
                                  label=" ".join(command), env=sandbox.child_env(full_path))
        if _interrupted(res):
            say("   ⛔ прервано пользователем")
            return _interrupted(res)
        if res.timed_out:
            return "❌ Сборка превысила лимит времени (>180 сек), процесс убит"
        if res.note == "not-found":
            return "❌ npm не установлен или не найден в PATH"
        
        # ✅ Проверяем код возврата
        if res.returncode == 0:
            output = _clip(res.stdout)
            if output:
                return f"✅ Сборка успешна:\n{output}"
            return "✅ Сборка успешна (нет вывода)"
        # ❌ Ошибка сборки
        error_msg = _clip((res.stderr or "").strip() or (res.stdout or "").strip() or "Неизвестная ошибка")
        return f"❌ Ошибка сборки (код {res.returncode}):\n{error_msg}"

    except SandboxError as e:
        return f"❌ {e}"

    except PermissionError as e:
        return f"❌ Нет доступа к папке {path}: {e}"
    
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"


@tool
def run_command(command: str, path: str = "", timeout: int = 0,
                confirm: bool = False) -> str:
    """
    Выполняет shell-команду в рабочей директории и возвращает результат.
    Параметры:
    - command: строка команды (python --version, git status, pytest -q, node x.js, pip install ...).
    - path: подпапка внутри рабочей (cwd); пусто = корень рабочей папки проекта.
    - timeout: секунд ожидания; 0 = значение по умолчанию (SHELL_TIMEOUT).
    - confirm: True — подтверждение человека, обязательное при APPROVE_COMMANDS=true.
    Возвращает код возврата и вывод (stdout+stderr), обрезанный до лимита.
    Не запускай интерактивные/бесконечные процессы (dev-серверы, --watch) без небольшого timeout.
    Песочница: команда не должна обращаться к путям вне рабочей папки — такие вызовы
    блокируются (cd .., абсолютные пути, редиректы наружу, --prefix/--target/--git-dir).
    """
    if not config.ALLOW_SHELL:
        return "❌ Запуск команд отключён (ALLOW_SHELL=false)."
    if not command or not command.strip():
        return "❌ Пустая команда."

    try:
        cwd = sandbox.resolve_write(path or "", tool="run_command")
    except SandboxError as e:
        return f"❌ {e}"

    # path ограничивает только cwd, а команда может читать и писать где угодно,
    # поэтому текст команды проверяется отдельно (utils/sandbox.check_command).
    problems = sandbox.check_command(command, cwd)
    if problems:
        say(f"⛔ заблокировано песочницей: {command.strip()}")
        return sandbox.denial_text(command, problems, "run_command")

    t = timeout if timeout and timeout > 0 else config.SHELL_TIMEOUT

    # Approval: если включён — просим пользователя подтвердить (паттерн close_item).
    # До строки «запускаю» и до запуска процесса: неподтверждённая команда не должна
    # выглядеть запущенной и не должна ничего менять в проекте.
    if config.APPROVE_COMMANDS and not confirm:
        return (f"⏸️ Требуется подтверждение. Команда: `{command}` (cwd={cwd}, лимит {int(t)}s). "
                f"Спроси пользователя и повтори вызов с confirm=True, если он подтвердил.")

    # Строка ДО запуска: молчаливое ожидание длинной команды выглядит как зависание.
    say(f"🖥️ run_command: {command}  (cwd={cwd}, лимит {int(t)}s, "
        f"Ctrl+Break — прервать ход)")

    res = processes.run_shell(command, cwd=str(cwd), timeout=t, label=command.strip(),
                              env=sandbox.child_env(cwd))

    stop = _interrupted(res)      # один раз: функция собирает строку ответа
    if stop:
        say(f"   ⛔ прервано на {res.elapsed:.1f}s (процесс снят вместе с потомками)")
        return stop
    if res.timed_out:
        say(f"   ⏱ таймаут {int(t)}s — процесс убит")
        return f"❌ Таймаут: команда превысила {t}s (процесс убит): {command}"
    if res.note == "not-found":
        return f"❌ {res.stderr.strip() or 'Команда не найдена'}"

    out = res.stdout or ""
    err = res.stderr or ""
    combined = _clip(out + ("\n" if out and err else "") + err) or "(нет вывода)"

    status = "✅ exit 0" if res.returncode == 0 else f"⚠️ exit {res.returncode}"
    say(f"   ✔ {status} за {res.elapsed:.1f}s")
    return f"{status}\n$ {command}\n{combined}"