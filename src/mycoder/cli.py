"""Точка входа CLI: запуск агента из любой директории.

Рабочая директория = текущая (Path.cwd()). Служебные данные и проектный .env
складываются в подпапку .mycoder внутри рабочей директории (см. config.Config).
stdout принудительно пересобирается в UTF-8: индикатор заполнения окна ([CTX ..])
печатает полосу из █/░ и предупреждения ⚠/‼ — без этого на консоли Windows в cp866
они падали с UnicodeEncodeError.
"""
import sys
import io
import asyncio


def main() -> None:
    # Принудительная авто-flush для stdout (кириллица/эмодзи в консоли)
    try:
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", line_buffering=True
        )
        sys.stderr = io.TextIOWrapper(
            sys.stderr.buffer, encoding="utf-8", line_buffering=True
        )
    except Exception:
        pass

    # Импортируем после настройки stdout, чтобы не терять вывод
    from mycoder.agents.agent import main as agent_main

    if sys.platform == "win32":
        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        except Exception as e:
            print("Warning: Could not set event loop policy: " + str(e), flush=True)

    print("Starting agent...", flush=True)

    try:
        asyncio.run(agent_main())
    except KeyboardInterrupt:
        print("\nInterrupted", flush=True)
        sys.exit(0)
    except Exception as e:
        print("Fatal error: " + str(e), flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
