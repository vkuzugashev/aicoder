"""
Управление контекстным окном модели.

Считает токены по объектам сообщений (включая tool_calls и схемы инструментов)
и вписывает диалог в бюджет смягчёнными шагами:
  0. обрезка чрезмерно длинных выводов инструментов;
  0.5 микро-компакт: старый раздутый вывод сворачивается до ссылки на вызов
     и пары строк сути (постановка и ходы модели не затрагиваются);
  1. сжатие остальных старых ToolMessage на месте (пары с AIMessage сохраняются);
  2. вытеснение самых старых сообщений целиком.
"""
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from ..config import config

# Формулировки ошибки переполнения у разных OpenAI-совместимых провайдеров
_CONTEXT_ERROR_MARKERS = (
    "maximum context length",
    "context_length_exceeded",
    "context length",
    "context window",
    "too many tokens",
    "prompt is too long",
    "input length",
    "exceeds the model",
    "reduce your prompt",
)

# "maximum context length is 131072 tokens" и т.п.
_LIMIT_RE = re.compile(
    r"(?:maximum context length|context window|context length)[^0-9]{0,24}(\d{3,9})", re.I
)


def _approx_count(messages: Sequence[Any], tools: Optional[list] = None) -> int:
    """Оценка без калибровки: аддитивна, поэтому пригодна для пошагового суммирования."""
    return count_tokens_approximately(
        list(messages), tools=tools, chars_per_token=config.CHARS_PER_TOKEN
    )


def count_tokens(messages: Sequence[Any], tools: Optional[list] = None) -> int:
    """
    Оценка токенов запроса: считает tool_calls и схемы инструментов,
    а коэффициент уточняет по usage_metadata последнего ответа модели.
    """
    return count_tokens_approximately(
        list(messages),
        tools=tools,
        chars_per_token=config.CHARS_PER_TOKEN,
        use_usage_metadata_scaling=True,
    )


def _has_tool_calls(msg: Any) -> bool:
    return bool(getattr(msg, "tool_calls", None))


def _clip_tool_outputs(messages: Sequence[BaseMessage]) -> Tuple[List[BaseMessage], int]:
    """Страховка: ни один вывод инструмента не бывает длиннее MAX_TOOL_OUTPUT."""
    limit = config.MAX_TOOL_OUTPUT
    out: List[BaseMessage] = []
    clipped = 0
    for msg in messages:
        text = msg.content if isinstance(msg, ToolMessage) else None
        if isinstance(text, str) and len(text) > limit:
            note = f"\n…[вывод обрезан, всего {len(text)} симв.]"
            out.append(msg.model_copy(update={"content": text[:limit] + note}))
            clipped += 1
        else:
            out.append(msg)
    return out, clipped


# По этому префиксу узнаётся уже свёрнутый вывод: повторный проход его не тронет
COMPACT_TAG = "[микро-компакт]"
# Ключи аргументов, по которым вывод опознаётся: файл, команда, запрос
_REF_KEYS = ("path", "command", "query", "item_id", "section", "pattern")


def _call_index(messages: Sequence[BaseMessage]) -> Dict[str, tuple]:
    """tool_call_id -> (имя инструмента, аргументы) по AIMessage этого же окна."""
    index: Dict[str, tuple] = {}
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            if not tid:
                continue
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
            index[tid] = (name or "", args if isinstance(args, dict) else {})
    return index


def _reference(name: str, args: dict, msg: Any = None) -> str:
    """Короткая ссылка на вызов: что и с какими аргументами запрашивали."""
    name = name or getattr(msg, "name", "") or "tool"
    for key in _REF_KEYS:
        value = args.get(key)
        if value:
            text = " ".join(str(value).split())
            if len(text) > 80:
                text = text[:80] + "…"
            return f'{name}("{text}")'
    for key, value in args.items():
        if value not in (None, "", 0, False):
            return f"{name}({key}={str(value)[:60]})"
    return f"{name}()"


def _excerpt(text: str, budget: int) -> str:
    """Несколько начальных и несколько конечных строк: начало кода, конец лога."""
    lines = [ln[:400] for ln in text.splitlines()]
    if not lines or budget <= 0:
        return ""
    head_n = max(0, config.COMPACT_HEAD_LINES)
    tail_n = max(0, config.COMPACT_TAIL_LINES)
    if len(lines) <= head_n + tail_n:
        parts = list(lines)
    else:
        skipped = len(lines) - head_n - tail_n
        parts = lines[:head_n] + [f"… пропущено {skipped} строк …"] + lines[-tail_n:]
    kept, used = [], 0
    for line in parts:
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)


def _micro_compact(messages: List[BaseMessage]) -> Tuple[List[BaseMessage], int]:
    """
    Обрезка одного раздувшегося tool-выхода: тело заменяется ссылкой на вызов
    и 3–5 строками сути. Меняется только content у ToolMessage — постановка
    (HumanMessage), ходы модели (AIMessage) и пары tool_calls/результат целы.
    Идемпотентна: уже свёрнутый вывод пропускается.
    """
    if not config.COMPACT_TOOL_OUTPUTS:
        return list(messages), 0
    keep = max(0, config.COMPACT_KEEP_RECENT)
    floor = max(0, config.COMPACT_MIN_CHARS)
    index = _call_index(messages)
    positions = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    targets = positions[:-keep] if keep else positions
    out = list(messages)
    compacted = 0
    for i in targets:
        msg = out[i]
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if len(text) <= floor or text.startswith(COMPACT_TAG):
            continue
        name, args = index.get(msg.tool_call_id, ("", {}))
        note = f"{COMPACT_TAG} {_reference(name, args, msg)} · было {len(text)} симв."
        body = _excerpt(text, max(0, config.COMPACT_EXCERPT_CHARS - len(note) - 1))
        out[i] = msg.model_copy(update={"content": f"{note}\n{body}" if body else note})
        compacted += 1
    return out, compacted


def _compress_old_tool_outputs(messages: List[BaseMessage]) -> Tuple[List[BaseMessage], int]:
    """Заменяет тело старых выводов инструментов маркером, не трогая структуру диалога."""
    keep = max(0, config.KEEP_RECENT_TOOL_OUTPUTS)
    positions = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    targets = positions[:-keep] if keep else positions
    out = list(messages)
    compressed = 0
    for i in targets:
        msg = out[i]
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if len(text) <= 120 or text.startswith(COMPACT_TAG):
            continue
        out[i] = msg.model_copy(update={"content": f"[вывод инструмента сжат: {len(text)} симв.]"})
        compressed += 1
    return out, compressed


def _call_ids(msg: Any) -> list:
    ids = []
    for tc in getattr(msg, "tool_calls", None) or []:
        tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
        if tid:
            ids.append(tid)
    return ids


def _sanitize(window: List[BaseMessage], protected: Any = None) -> List[BaseMessage]:
    """
    Убирает из окна сообщения, которые по отдельности делают запрос невалидным:
    - ToolMessage без своего AIMessage с tool_calls;
    - AIMessage с tool_calls, для которых не осталось всех результатов.
    Защищённое сообщение (последний запрос пользователя) не удаляется.
    """
    answered = {tid for m in window if isinstance(m, ToolMessage) for tid in [m.tool_call_id]}
    parents = set()
    for m in window:
        if _has_tool_calls(m):
            parents.update(_call_ids(m))

    out = []
    for m in window:
        if m is not protected:
            if isinstance(m, ToolMessage):
                if m.tool_call_id not in parents:
                    continue
            elif isinstance(m, AIMessage) and _has_tool_calls(m):
                if not all(tid in answered for tid in _call_ids(m)):
                    continue
        out.append(m)

    while out and isinstance(out[0], ToolMessage):
        out = out[1:]
    return out


def fit_window(messages: Sequence[BaseMessage], budget: int,
               max_count: Optional[int] = None,
               tools: Optional[list] = None) -> Tuple[List[BaseMessage], Dict[str, int]]:
    """
    Возвращает (окно, статистику). Окно вписывается в budget токенов,
    max_count ограничивает число сообщений сверху (KEEP_LAST_MESSAGES).
    """
    total = len(messages)
    tail = list(messages)
    if max_count and total > max_count:
        tail = tail[-max_count:]
    tail, clipped = _clip_tool_outputs(tail)
    tail, compacted = _micro_compact(tail)

    # Последний запрос пользователя должен остаться в контексте
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    if last_human is not None and not any(m is last_human for m in tail):
        tail = [last_human] + tail
    tail = _sanitize(tail, last_human)

    # Калибровка снимается один раз, дальше только аддитивные суммы (линейно по размеру)
    schema = _approx_count([], tools) if tools else 0
    per = [_approx_count([m]) for m in tail]
    approx = schema + sum(per)
    factor = count_tokens(tail, tools) / approx if approx else 1.0
    limit = budget / factor if factor > 0 else budget

    # Ступень 1: сжать старые выводы инструментов, прежде чем выбрасывать сообщения
    compressed = 0
    if approx > limit:
        tail, compressed = _compress_old_tool_outputs(tail)
        per = [_approx_count([m]) for m in tail]
        approx = schema + sum(per)

    # Ступень 2: вытеснять самые старые сообщения, пока бюджет не будет выполнен
    dropped = 0
    if approx > limit:
        keep = [True] * len(tail)
        for i, m in enumerate(tail):
            if approx <= limit or len(tail) - dropped <= 1:
                break
            if m is last_human:
                continue
            approx -= per[i]
            keep[i] = False
            dropped += 1
        tail = [m for m, k in zip(tail, keep) if k]
        tail = _sanitize(tail, last_human)

    tokens = int((schema + sum(_approx_count([m]) for m in tail)) * factor)
    stats = {
        "total": total,
        "kept": len(tail),
        "tokens": tokens,
        "clipped": clipped,
        "compacted": compacted,
        "compressed": compressed,
        "dropped": dropped,
    }
    return tail, stats


def is_context_error(exc: BaseException) -> bool:
    """Переполнение ли контекста: формулировки у провайдеров различаются."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in text for marker in _CONTEXT_ERROR_MARKERS):
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 413


def parse_context_limit(exc: BaseException) -> Optional[int]:
    """Размер окна из текста ошибки, если провайдер его сообщил."""
    match = _LIMIT_RE.search(str(exc))
    return int(match.group(1)) if match else None


def budget_for(system_tokens: int, max_context: Optional[int] = None) -> int:
    """Сколько токенов остаётся на окно диалога при данном системном блоке."""
    limit = config.MAX_CONTEXT if max_context is None else max_context
    return max(512, limit - system_tokens - config.MAX_TOKENS - config.CONTEXT_SAFETY)

