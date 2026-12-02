"""Точка входа CLI: запуск агента из любой директории.

Рабочая директория = текущая (Path.cwd()). Служебные данные и проектный .env
складываются в подпапку .mycoder внутри рабочей директории (см. config.Config).
Флаги --rag / --no-rag переключают RAG на этот запуск: применяются к config
до импорта агента, поэтому перекрывают и RAG_ENABLED из .env (проектный .env
грузится с override=True и через os.environ флаг бы проиграл).
stdout принудительно пересобирается в UTF-8 (utils/streams.py): индикатор заполнения
окна ([CTX ..]) печатает полосу из █/░, а команды и резюме прерывания — ⏳/⛔/✅/⚠; без
этого на консоли Windows в cp866 они падали с UnicodeEncodeError.
"""
import sys
import asyncio


def _apply_rag_flags(argv, config) -> None:
    """--rag включает RAG, --no-rag выключает; вызывается до импорта агента."""
    if "--rag" in argv:
        config.RAG_ENABLED = True
    if "--no-rag" in argv:
        config.RAG_ENABLED = False


def main() -> None:
    # Импортируем после настройки stdout, чтобы не терять вывод.
    # config идёт первым: флаги применяются до импорта агента, который
    # именно на импорте собирает список инструментов
    from mycoder.utils.streams import ensure_utf8_streams
    ensure_utf8_streams()

    from mycoder.config import config
    _apply_rag_flags(sys.argv[1:], config)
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
        # Обработчик SIGINT ставит флаг выхода; сюда доходит только Ctrl+C до
        # установки хэндлеров (старт) — выходим по-хорошему, а не молча повисая.
        print("\nInterrupted", flush=True)
        from mycoder.tools import processes
        processes.kill_all("Ctrl+C при запуске")
        sys.exit(0)
    except Exception as e:
        print("Fatal error: " + str(e), flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
