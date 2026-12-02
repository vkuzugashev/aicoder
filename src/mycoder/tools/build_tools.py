import subprocess

from langchain_core.tools import tool

from ..config import config
from .file_tools import WORK_DIR, _safe_path


def _clip(text: str, limit: int = 0) -> str:
    """Обрезает вывод команды или сборки до MAX_CMD_OUTPUT с пометкой об объёме."""
    limit = limit or config.MAX_CMD_OUTPUT
    text = (text or "").strip()
    if len(text) > limit:
        return text[:limit] + f"\n…[вывод обрезан, всего {len(text)} симв.]"
    return text


@tool
def npm_install(path: str, options: str = ''):
    """
    Выполнение установки пакетов, для вызова передать путь к папке с проектом и опции установки
    """
    try:
        full_path = _safe_path(path, WORK_DIR)
        command = f'npm install {options}'
        print(f"🖥️ Выполняется: {command}")
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=120, cwd=full_path
        )
        output = result.stdout if result.stdout else result.stderr if result.stderr else "✅ Выполнено (нет вывода)"
        return _clip(output)
    except subprocess.TimeoutExpired:
        return "❌ Команда выполнялась слишком долго (>120 сек)"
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
        full_path = _safe_path(path, WORK_DIR)
        
        # Проверяем наличие package.json
        package_json = full_path / 'package.json'
        if not package_json.exists():
            return f"❌ package.json не найден в {path}"
        
        # Безопасная команда
        command = ['npm', 'run', 'build']
        if options:
            command.extend(options.split())
        
        print(f"🖥️ Выполняется: {' '.join(command)}")
        print(f"   Папка: {full_path}")
        
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            cwd=str(full_path),
            shell=False  # ✅ Безопасно
        )
        
        # ✅ Проверяем код возврата
        if result.returncode == 0:
            output = _clip(result.stdout)
            if output:
                return f"✅ Сборка успешна:\n{output}"
            return "✅ Сборка успешна (нет вывода)"
        else:
            # ❌ Ошибка сборки
            error_msg = _clip(result.stderr.strip() or result.stdout.strip() or "Неизвестная ошибка")
            return f"❌ Ошибка сборки (код {result.returncode}):\n{error_msg}"
            
    except subprocess.TimeoutExpired:
        return "❌ Сборка превысила лимит времени (>180 сек)"
    
    except FileNotFoundError:
        return f"❌ npm не установлен или не найден в PATH"
    
    except PermissionError as e:
        return f"❌ Нет доступа к папке {path}: {e}"
    
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"


@tool
def run_command(command: str, path: str = "", timeout: int = 0) -> str:
    """
    Выполняет shell-команду в рабочей директории и возвращает результат.
    Параметры:
    - command: строка команды (python --version, git status, pytest -q, node x.js, pip install ...).
    - path: подпапка внутри рабочей (cwd); пусто = корень рабочей папки проекта.
    - timeout: секунд ожидания; 0 = значение по умолчанию (SHELL_TIMEOUT).
    Возвращает код возврата и вывод (stdout+stderr), обрезанный до лимита.
    Не запускай интерактивные/бесконечные процессы (dev-серверы, --watch) без небольшого timeout.
    """
    if not config.ALLOW_SHELL:
        return "❌ Запуск команд отключён (ALLOW_SHELL=false)."
    if not command or not command.strip():
        return "❌ Пустая команда."

    try:
        cwd = _safe_path(path, WORK_DIR) if path else WORK_DIR
    except PermissionError as e:
        return f"❌ {e}"

    t = timeout if timeout and timeout > 0 else config.SHELL_TIMEOUT

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=t,
            cwd=str(cwd),
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return f"❌ Таймаут: команда превысила {t}s: {command}"
    except FileNotFoundError as e:
        return f"❌ Команда не найдена: {e}"
    except Exception as e:
        return f"❌ Ошибка выполнения: {e}"

    out = result.stdout or ""
    err = result.stderr or ""
    combined = _clip(out + ("\n" if out and err else "") + err) or "(нет вывода)"

    status = "✅ exit 0" if result.returncode == 0 else f"⚠️ exit {result.returncode}"
    print(f"🖥️ run_command: {command}  (cwd={cwd})")
    return f"{status}\n$ {command}\n{combined}"