"""
Управление контекстным окном модели.

Считает токены по объектам сообщений (включая tool_calls и схемы инструментов)
и вписывает диалог в бюджет смягчёнными шагами:
  0. обрезка чрезмерно длинных выводов инструментов;
  1. сжатие старых ToolMessage на месте (пары с AIMessage сохраняются);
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
        if len(text) <= 120:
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

