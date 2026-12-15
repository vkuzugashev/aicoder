"""Реестр дочерних процессов, запускаемых инструментами агента.

Зачем нужен. `subprocess.run()` блокирует поток исполнителя до конца команды, а
отмена asyncio-задачи хода этот поток не останавливает: дочерний `cmd.exe` (и его
потомки — npm, python, pytest) продолжает жить, вывод не появляется, агент
«подвисает» на весь `SHELL_TIMEOUT`. Отсюда три требования:

1. ожидание дробится на короткие сегменты (`CMD_PROGRESS_INTERVAL`), поэтому поток
   освобождается часто, `kill_all()` срабатывает почти мгновенно, а повторный вызов
   `Popen.communicate()` допустим (CPython сохраняет накопленный вывод); заодно это даёт
   видимый прогресс — строка «⏳ выполняется Ns» перерисовывается на месте, а не плодит
   по строке на каждые N секунд;
2. процессы регистрируются в общем реестре и убиваются ДЕРЕВОМ: `taskkill /F /T` на
   Windows, группа процессов на POSIX — иначе после `cmd.exe` остаётся живой потомок;
3. дети получают собственную группу процессов, чтобы Ctrl+C консоли не убивал их
   произвольно: управляемое прерывание делает только этот модуль.

`kill_all(reason)` помечает запись реестра, и запустивший её поток получает в
результате `interrupted=True` — так вызывающий код отличает прерывание пользователем
от собственного таймаута команды.
"""
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from ..config import config
from ..utils.streams import end_progress, say_progress

_LOCK = threading.Lock()
# pid -> запись реестра (_Entry)
_ACTIVE: dict = {}


@dataclass
class ProcResult:
    """Итог запуска команды: вывод плюс признаки, ПОЧЕМУ процесс завершился."""
    returncode: Optional[int]
    stdout: str = ""
    stderr: str = ""
    elapsed: float = 0.0
    timed_out: bool = False
    interrupted: bool = False   # убит по запросу (Ctrl+Break / stop / выход из сессии)
    killed: bool = False        # убит вообще (таймаут или запрос)
    command: str = ""
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.killed


@dataclass
class _Entry:
    proc: "subprocess.Popen"
    label: str
    started: float
    killed: bool = False
    reason: str = ""


def _label(command, limit: int = 90) -> str:
    text = command if isinstance(command, str) else " ".join(str(c) for c in command)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def active() -> List[tuple]:
    """Живые процессы: (pid, подпись, секунд в работе) — для резюме и прогресса."""
    now = time.monotonic()
    with _LOCK:
        return [(e.proc.pid, e.label, now - e.started) for e in _ACTIVE.values()]


def describe_active() -> str:
    items = active()
    if not items:
        return ""
    return ", ".join(f"{lab} ({int(sec)}s)" for _, lab, sec in items[:3])


def _popen_kwargs() -> dict:
    """Своя группа процессов: сигналы консоли до детей не доходят, убиваем явно."""
    kwargs = {}
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    return kwargs


def _kill_tree(entry: _Entry) -> bool:
    """Убивает процесс вместе с потомками. Возвращает True, если кто-то был жив."""
    proc = entry.proc
    if proc.poll() is not None:
        return False

    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    else:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if proc.poll() is not None:
                break
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except (ProcessLookupError, PermissionError, OSError):
                break
            if sig == signal.SIGTERM:
                time.sleep(1.5)

    if proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    return True


def _drain(proc: "subprocess.Popen", timeout: float = 2.0):
    """Дочитать остаток буферов и закрыть каналы после убийства/таймаута."""
    try:
        return proc.communicate(timeout=timeout)
    except Exception:
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        return "", ""


def run_shell(command, *, cwd: Optional[str] = None, timeout: Optional[float] = None,
              shell: bool = True, encoding: str = "utf-8", errors: str = "replace",
              label: str = "", progress: bool = True,
              quiet: bool = False, env: Optional[dict] = None) -> ProcResult:
    """
    Запуск команды с управляемым ожиданием: сегментами по CMD_PROGRESS_INTERVAL,
    с регистрацией в реестре — значит, процесс можно убить в любой момент.

    progress=True обновляет одну строку «⏳ выполняется Ns» каждые CMD_PROGRESS_INTERVAL
    секунд (перерисовка на месте, а не новая строка на каждый шаг): молчаливое ожидание
    длинной команды выглядит как зависание.
    env — окружение процесса (sandbox.child_env уводит кэш и temp в служебную папку);
    None = наследовать окружение агента.
    """
    step = max(1, int(getattr(config, "CMD_PROGRESS_INTERVAL", 10) or 10))
    t = float(timeout) if timeout and timeout > 0 else float(config.SHELL_TIMEOUT)
    label = label or _label(command)

    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            command,
            shell=shell,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding=encoding,
            errors=errors,
            **_popen_kwargs(),
        )
    except FileNotFoundError as e:
        return ProcResult(None, "", f"Команда не найдена: {e}",
                          time.monotonic() - started, command=label, note="not-found")
    except Exception as e:
        return ProcResult(None, "", f"Ошибка запуска: {e}",
                          time.monotonic() - started, command=label, note="spawn-error")

    entry = _Entry(proc=proc, label=label, started=started)
    with _LOCK:
        _ACTIVE[proc.pid] = entry

    stdout, stderr = "", ""
    timed_out = False
    last_note = 0
    deadline = started + t

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                stdout, stderr = proc.communicate(timeout=min(remaining, step))
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                if progress and not quiet:
                    elapsed = int(time.monotonic() - started)
                    if elapsed >= last_note + step:
                        last_note = elapsed
                        say_progress(f"   ⏳ выполняется {elapsed}s (лимит {int(t)}s) — "
                                     f"Ctrl+Break прервёт ход: {label}")

        # Строка прогресса открыта без перевода строки — закрываем, иначе «✔ exit 0»
        # и прочие служебные строки приклеятся к ней.
        end_progress()
        killed = False
        if proc.poll() is None and (timed_out or entry.killed):
            _kill_tree(entry)
            killed = True
        if timed_out or entry.killed:
            out2, err2 = _drain(proc)
            stdout = (stdout or "") + (out2 or "")
            stderr = (stderr or "") + (err2 or "")
            killed = killed or proc.poll() is not None
    finally:
        with _LOCK:
            _ACTIVE.pop(proc.pid, None)

    elapsed = time.monotonic() - started
    returncode = proc.poll()
    if returncode is None:
        try:
            returncode = proc.wait(timeout=2)
        except Exception:
            pass

    return ProcResult(
        returncode=returncode,
        stdout=stdout or "",
        stderr=stderr or "",
        elapsed=elapsed,
        timed_out=timed_out,
        interrupted=bool(entry.killed and not timed_out),
        killed=killed or timed_out or bool(entry.killed),
        command=label,
        note="timeout" if timed_out else ("interrupted" if entry.killed else ""),
    )


def kill_all(reason: str = "") -> int:
    """Гасит все дочерние процессы агента. Возвращает число убитых."""
    with _LOCK:
        entries = list(_ACTIVE.values())
        for e in entries:
            e.killed = True
            e.reason = reason or "прервано"
    done = 0
    for e in entries:
        try:
            if _kill_tree(e):
                done += 1
        except Exception:
            pass
    return done

