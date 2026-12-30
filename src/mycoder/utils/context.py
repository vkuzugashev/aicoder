"""
Управление контекстным окном модели.

Считает токены по объектам сообщений (включая tool_calls и схемы инструментов)
и вписывает диалог в бюджет смягчёнными шагами:
  0. обрезка чрезмерно длинных выводов инструментов;
  0.5 микро-компакт: старый раздутый вывод сворачивается до ссылки на вызов
     и пары строк сути (постановка и ходы модели не затрагиваются);
  0.6 аргументы записи в старых ходах: тело файла заменяется путём и размером;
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
    """Страховка: ни один вывод инструмента не бывает длиннее расчётного потолка."""
    limit = config._tool_output_limit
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
# Пометка в свёрнутом выводе: данные УЖЕ получены, перечитывать их не нужно.
# Без неё модель трактует свёрнутый вывод как «данные потеряны» и повторяет
# тот же вызов — самоподдерживающийся цикл (реальный инцидент).
COMPACT_REPEAT_HINT = ("содержимое уже получено — повторный вызов с теми же аргументами "
                       "вернёт тот же результат, перечитывать не нужно")

# Аварийная ступень сжатия: тело старого вывода заменяется этой меткой
COMPRESS_TAG = "[вывод инструмента сжат"
# Модель явно попросила удалить вывод из контекста (инструмент drop_context).
# Пометка ставится в аргументы tool_calls; fit_window сворачивает такие вызовы
# в короткую метку. Отдельный тег (не COMPACT_TAG): механика идемпотентна и
# не путает «свёрнуто автоматически» с «удалено моделью».
DROP_TAG = "[удалено моделью]"
# Ключ в args tool_call, по которому узнаётся пометка drop_context
_DROP_ARG_KEY = "_drop"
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


# Сколько последних выводов read_file (по путям) не сворачивать микро-компактом:
# модель ещё работает с этими файлами, и свёрнутое чтение она перечитывает заново.
READ_KEEP_PATHS = 2


def _last_read_ids(messages: Sequence[BaseMessage],
                   max_paths: int = READ_KEEP_PATHS) -> set:
    """tool_call_id последних read_file по каждому пути: их выводы компакт не трогает.

    Тела аргументов записи защищены _last_payload_calls, а выводы ЧТЕНИЯ — нет:
    свежайшее чтение активного файла уезжало в свёртку вместе со старыми, и модель
    перечитывала только что полученное (источник «повторных чтений»). Ограничиваем
    список последними READ_KEEP_PATHS путями, чтобы компакт продолжал экономить.
    """
    last: Dict[str, str] = {}
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            if not isinstance(tc, dict):
                continue
            if str(tc.get("name", "")).strip().lower() != "read_file":
                continue
            args = tc.get("args")
            if not isinstance(args, dict):
                continue
            path = str(args.get("path") or "")
            tid = tc.get("id")
            if path and tid:
                last[path] = tid      # идём слева направо — остаётся последний вызов
    recent = list(last.items())[-max(0, max_paths):] if max_paths else []
    return {tid for _, tid in recent}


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


def _micro_compact(messages: List[BaseMessage], budget: int = 0) -> Tuple[List[BaseMessage], int]:
    """
    Обрезка одного раздувшегося tool-выхода: тело заменяется ссылкой на вызов
    и 3–5 строками сути. Меняется только content у ToolMessage — постановка
    (HumanMessage), ходы модели (AIMessage) и пары tool_calls/результат целы.
    Идемпотентна: уже свёрнутый вывод пропускается.
    Свежайшее чтение каждого файла (до READ_KEEP_PATHS путей) не трогается:
    активный файл модель продолжает править, а свёрнутое чтение перечитывает.
    Пороги (что считать раздутым, сколько свежих не трогать, потолок замены)
    расчётные от размера окна — см. свойства config._compact_*.
    """
    if not config.COMPACT_TOOL_OUTPUTS:
        return list(messages), 0
    keep = max(0, config._compact_keep_recent)
    floor = max(0, config._compact_min_chars)
    index = _call_index(messages)
    live_reads = _last_read_ids(messages)
    positions = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    targets = positions[:-keep] if keep else positions
    out = list(messages)
    compacted = 0
    for i in targets:
        msg = out[i]
        if msg.tool_call_id in live_reads:
            continue
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if len(text) <= floor or text.startswith(COMPACT_TAG):
            continue
        name, args = index.get(msg.tool_call_id, ("", {}))
        note = (f"{COMPACT_TAG} {_reference(name, args, msg)} · было {len(text)} симв. · "
                f"{COMPACT_REPEAT_HINT}")
        body = _excerpt(text, max(0, config._compact_excerpt_chars - len(note) - 1))
        out[i] = msg.model_copy(update={"content": f"{note}\n{body}" if body else note})
        compacted += 1
    return out, compacted


# ===== УДАЛЕНИЕ КОНТЕКСТА ПО ЗАПРОСУ МОДЕЛИ (drop_context) =====
# Двухфазная механика:
#   фаза 1 (инструмент drop_context): mark_for_drop помечает аргументы
#     tool_calls, чьи path/command/query совпадают с ref, ключом _drop=DROP_TAG;
#   фаза 2 (fit_window): drop_marked сворачивает помеченные вызовы и их
#     ToolMessage в короткую метку. Сворачивание идемпотентно.

def _tc_ref_values(tc: dict) -> List[str]:
    """Значения-ссылки в аргументах вызова: path/command/query и подобные."""
    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
    values = []
    for key in _REF_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            values.append(value.strip())
    return values


def _find_drop_refs(messages: Sequence[BaseMessage]) -> List[str]:
    """
    Находит ref из вызовов drop_context в истории.
    Возвращает список ref (в порядке появления, без дубликатов).
    """
    refs: List[str] = []
    seen: set = set()
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            if not isinstance(tc, dict):
                continue
            if tc.get("name") != "drop_context":
                continue
            args = tc.get("args")
            if not isinstance(args, dict):
                continue
            ref = str(args.get("ref", "")).strip()
            if ref and ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return refs


def mark_for_drop(messages: Sequence[BaseMessage], ref: str) -> Tuple[List[BaseMessage], int]:
    """
    Помечает tool_calls, чьи аргументы (path/command/query) содержат ref.
    Возвращает (новые сообщения, число помеченных вызовов).

    ref — подстрока: путь к файлу, команда, текст запроса. Совпадение —
    case-insensitive, по вхождению в любое из значений _REF_KEYS.
    Не трогает: HumanMessage, уже помеченные, вызовы без args.
    """
    ref_norm = str(ref or "").strip().lower()
    if not ref_norm:
        return list(messages), 0
    out: List[BaseMessage] = []
    marked = 0
    for msg in messages:
        if not isinstance(msg, AIMessage):
            out.append(msg)
            continue
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            out.append(msg)
            continue
        new_calls, changed = [], False
        for tc in calls:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            args = tc.get("args")
            if not isinstance(args, dict) or args.get(_DROP_ARG_KEY):
                new_calls.append(tc)
                continue
            refs = _tc_ref_values(tc)
            if any(ref_norm in r.lower() for r in refs):
                new_calls.append({**tc, "args": {**args, _DROP_ARG_KEY: DROP_TAG}})
                marked += 1
                changed = True
            else:
                new_calls.append(tc)
        out.append(msg.model_copy(update={"tool_calls": new_calls}) if changed else msg)
    return out, marked


def drop_marked(messages: Sequence[BaseMessage]) -> Tuple[List[BaseMessage], int]:
    """
    Сворачивает помеченные drop_context вызовы и их ToolMessage в короткую метку.
    Возвращает (новые сообщения, число освобождённых токенов, оценка).

    Идемпотентно: уже свёрнутое (content начинается с DROP_TAG) не трогает.
    Сворачивает:
      - аргументы tool_calls (payload-ключи) -> DROP_TAG + ссылка;
      - ToolMessage с tool_call_id помеченного вызова -> DROP_TAG + ссылка.
    Не трогает: HumanMessage, последний HumanMessage, пары без результата.
    """
    if not config.MODEL_CONTEXT_CONTROL:
        return list(messages), 0
    index = _call_index(messages)
    # tool_call_id -> (name, args) для помеченных
    marked_ids: Dict[str, tuple] = {}
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            if not isinstance(tc, dict):
                continue
            args = tc.get("args")
            if isinstance(args, dict) and args.get(_DROP_ARG_KEY):
                tid = tc.get("id")
                if tid:
                    marked_ids[tid] = (tc.get("name", ""), args)

    if not marked_ids:
        return list(messages), 0

    out: List[BaseMessage] = []
    freed = 0
    for msg in messages:
        # Сворачиваем ToolMessage помеченных вызовов
        if isinstance(msg, ToolMessage) and msg.tool_call_id in marked_ids:
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if text.startswith(DROP_TAG):
                out.append(msg)
                continue
            name, args = marked_ids[msg.tool_call_id]
            note = f"{DROP_TAG} {_reference(name, args, msg)}"
            freed += max(0, _approx_count([msg]) - _approx_count([
                msg.model_copy(update={"content": note})]))
            out.append(msg.model_copy(update={"content": note}))
            continue
        # Сворачиваем аргументы помеченных tool_calls в AIMessage
        if isinstance(msg, AIMessage):
            calls = getattr(msg, "tool_calls", None) or []
            if calls:
                new_calls, changed = [], False
                for tc in calls:
                    if not isinstance(tc, dict):
                        new_calls.append(tc)
                        continue
                    args = tc.get("args")
                    if isinstance(args, dict) and args.get(_DROP_ARG_KEY):
                        # Убираем payload-ключи, оставляем ссылку + пометку
                        slim = {k: v for k, v in args.items()
                                if k in _REF_KEYS or k == _DROP_ARG_KEY}
                        new_calls.append({**tc, "args": slim})
                        freed += max(0, _approx_count([
                            AIMessage(content="", tool_calls=[tc])]) -
                            _approx_count([
                                AIMessage(content="", tool_calls=[{**tc, "args": slim}])]))
                        changed = True
                    else:
                        new_calls.append(tc)
                if changed:
                    out.append(msg.model_copy(update={"tool_calls": new_calls}))
                    continue
        out.append(msg)
    return out, freed


# Пометка вместо тела аргумента: по префиксу узнаём уже обрезанный вызов.
# Формулировка обязана НЕ быть похожей на содержимое файла: модель видит этот текст в
# собственной истории и может вернуть его как аргумент write_file/edit_file — тогда
# заглушка физически попала бы в файл (реальный инцидент). Поэтому тег начинается с
# [CONTEXT-TRIM], предупреждение стоит в начале строки (срез идёт с конца), а
# file_tools отказывается писать payload, который таким тегом начинается.
TRIM_TAG = "[CONTEXT-TRIM]"
# Прежний тег: такие пометки уже лежат в сохранённых чекпоинтах — узнаём и их
LEGACY_TRIM_TAGS = ("[аргумент свёрнут",)
# Сколько последних записей (по путям) не сворачивать вовсе — см. _last_payload_calls
LIVE_KEEP_PATHS = 2
# Ключи аргументов, несущие тело (файл, фрагмент правки), а не идентификатор
_PAYLOAD_KEYS = ("content", "new_text", "old_text", "text", "body", "append")


def _already_trimmed(value: str) -> bool:
    """Значение уже свёрнуто (новым или прежним тегом) — повторный проход не трогаем."""
    return value.startswith(TRIM_TAG) or value.startswith(LEGACY_TRIM_TAGS)


def _result_of(messages: Sequence[BaseMessage]) -> Dict[str, BaseMessage]:
    """tool_call_id -> сообщение с результатом (последнее по этому id)."""
    out: Dict[str, BaseMessage] = {}
    for m in messages:
        if isinstance(m, ToolMessage):
            out[m.tool_call_id] = m
    return out


def _call_succeeded(res: Any) -> bool:
    """Сворачиваем только явно успешные вызовы: результат помечен ✅, как в _is_ok."""
    text = res.content if isinstance(res.content, str) else str(res.content)
    return "✅" in text


def _args_path(tc: Any) -> str:
    """path/dir из tool_call — по нему решаем, какое тело ещё нужно модели."""
    args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
    if not isinstance(args, dict):
        return ""
    return str(args.get("path") or args.get("dir") or "")


def _last_payload_calls(messages: Sequence[BaseMessage],
                        results: Dict[str, BaseMessage],
                        max_paths: int = LIVE_KEEP_PATHS) -> Dict[str, int]:
    """path -> позиция последнего успешного вызова с большим телом аргумента.

    Такие тела не сворачиваем: файл, в который только что писали, модель чаще всего
    продолжает править и склонна повторить именно его вызов дословно. Ограничиваем
    список последними LIVE_KEEP_PATHS путей, иначе тело каждой из двадцати записей
    осталось бы в окне и трим перестал бы экономить контекст.
    """
    last: Dict[str, int] = {}
    for i, msg in enumerate(messages):
        for tc in getattr(msg, "tool_calls", None) or []:
            if not isinstance(tc, dict):
                continue
            args = tc.get("args")
            if not isinstance(args, dict):
                continue
            path = str(args.get("path") or args.get("dir") or "")
            if not path:
                continue
            big = any(isinstance(args.get(k), str) and len(args[k]) > config._trim_min_chars
                      for k in _PAYLOAD_KEYS)
            res = results.get(tc.get("id"))
            if big and res is not None and _call_succeeded(res):
                last[path] = i           # идём слева направо — остаётся последняя позиция
    recent = sorted(last.items(), key=lambda kv: kv[1], reverse=True)[:max(0, max_paths)]
    return dict(recent)


def _trim_args(args: dict, note_limit: int) -> Tuple[dict, int]:
    """Меняет payload-значения на пометку, идентификаторы (path/command/...) сохраняет.

    Порядок слов важен: note_limit режет строку с конца, поэтому «это НЕ содержимое
    файла» должно стоять в первых символах.
    """
    path = args.get("path") or args.get("dir") or ""
    new, cut = {}, 0
    for key, value in args.items():
        if (key in _PAYLOAD_KEYS and isinstance(value, str)
                and len(value) > config._trim_min_chars
                and not _already_trimmed(value)):
            cut += 1
            note = (f"{TRIM_TAG} НЕ содержимое файла: «{key}» {len(value)} симв. уже выполнен"
                    + (f', текст в "{path}", перечитай read_file' if path
                       else ", не повторяй этот вызов"))
            new[key] = (note[:max(0, note_limit - 1)] + "]")[:note_limit]
        else:
            new[key] = value
    return new, cut


def _trim_call_args(messages: List[BaseMessage], budget: int = 0) -> Tuple[List[BaseMessage], int]:
    """
    Сворачивает тело аргументов (текст файла, фрагмент правки) у старых успешных
    вызовов инструментов: после записи тела в окне остаётся только путь и размер.
    id/name/type и порядок вызовов не меняются, поэтому пары tool_calls/результат
    и валидность запроса остаются целыми. Не трогаются вызовы без результата,
    неудачные, последние (расчётные от бюджета) и последняя запись в каждый файл
    (_last_payload_calls): её тело ещё нужно, и его модель склонна повторить.
    Возвращает число изменённых сообщений.
    """
    if not config.TRIM_CALL_ARGS:
        return list(messages), 0
    keep = max(0, config._trim_keep_recent)
    results = _result_of(messages)
    live = _last_payload_calls(messages, results)
    positions = [i for i, m in enumerate(messages)
                 if isinstance(m, AIMessage) and (getattr(m, "tool_calls", None) or [])]
    stale = positions[:-keep] if keep else positions
    # Пометка должна целиком уместить предупреждение, путь и инструкцию перечитать
    limit = max(140, config._trim_excerpt_chars)

    out = list(messages)
    trimmed = 0
    for i in stale:
        msg = out[i]
        calls, changed = [], False
        for tc in msg.tool_calls:
            if not isinstance(tc, dict):
                try:
                    tc = dict(tc)
                except Exception:
                    calls.append(tc)
                    continue
            args = tc.get("args")
            res = results.get(tc.get("id"))
            if not isinstance(args, dict) or res is None or not _call_succeeded(res):
                calls.append(tc)
                continue
            if live.get(_args_path(tc)) == i:
                calls.append(tc)            # свежайшее тело этого файла оставляем целым
                continue
            new_args, cut = _trim_args(args, limit)
            if cut:
                calls.append({**tc, "args": new_args})
                changed = True
            else:
                calls.append(tc)
        if changed:
            out[i] = msg.model_copy(update={"tool_calls": calls})
            trimmed += 1
    return out, trimmed


def _breakdown(messages: List[BaseMessage], tools: Optional[list] = None) -> Dict[str, int]:
    """Из чего сложено окно: тело выводов и аргументы вызовов считаются раздельно."""
    parts = {"human": 0, "ai_text": 0, "call_args": 0, "tool_out": 0, "schemas": 0}
    for m in messages:
        if isinstance(m, ToolMessage):
            parts["tool_out"] += _approx_count([m])
        elif isinstance(m, HumanMessage):
            parts["human"] += _approx_count([m])
        elif isinstance(m, AIMessage):
            calls = getattr(m, "tool_calls", None) or []
            if not calls:
                parts["ai_text"] += _approx_count([m])
                continue
            bare = m.model_copy(update={"tool_calls": [], "invalid_tool_calls": []})
            text = _approx_count([bare])
            parts["ai_text"] += text
            parts["call_args"] += max(0, _approx_count([m]) - text)
        else:
            parts["ai_text"] += _approx_count([m])
    if tools:
        parts["schemas"] = _approx_count([], tools)
    parts["total"] = sum(parts.values())
    return parts


def _compress_old_tool_outputs(messages: List[BaseMessage], budget: int = 0) -> Tuple[List[BaseMessage], int]:
    """Заменяет тело старых выводов инструментов маркером, не трогая структуру диалога."""
    keep = max(0, config._keep_recent_tool_outputs)
    positions = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    targets = positions[:-keep] if keep else positions
    out = list(messages)
    compressed = 0
    for i in targets:
        msg = out[i]
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if len(text) <= 120 or text.startswith((COMPACT_TAG, COMPRESS_TAG)):
            continue
        out[i] = msg.model_copy(update={"content": (
            f"{COMPRESS_TAG}: {len(text)} симв.] {COMPACT_REPEAT_HINT}.")})
        compressed += 1
    return out, compressed


def _is_system_note(msg: Any) -> bool:
    """
    Служебная реплика детектора/остановки: HumanMessage, начинающийся с «[СИСТЕМА]».

    Такие сообщения — единственный канал, которым агент сообщает модели «ты зациклился,
    смени подход». Их нельзя вытеснять: при заполненном окне подсказка исчезала раньше,
    чем модель успевала её учесть (реальный инцидент: 500+ компактов, детектор молчит).
    """
    if not isinstance(msg, HumanMessage):
        return False
    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    return text.lstrip().startswith("[СИСТЕМА]")


def _call_ids(msg: Any) -> list:
    ids = []
    for tc in getattr(msg, "tool_calls", None) or []:
        tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
        if tid:
            ids.append(tid)
    return ids


def _tool_call_ids_all(msg: Any) -> list:
    """Все id tool_calls AIMessage, включая пустые (None/'') — для строгой проверки."""
    ids = []
    for tc in getattr(msg, "tool_calls", None) or []:
        tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
        ids.append(tid)
    return ids


def _sanitize(window: List[BaseMessage], protected: Any = None) -> List[BaseMessage]:
    """
    Убирает из окна сообщения, которые по отдельности делают запрос невалидным:
    - не-сообщения (напр. просочившийся маркер) и ToolMessage без tool_call_id;
    - ToolMessage без своего AIMessage с tool_calls;
    - AIMessage с tool_calls, для которых не осталось всех результатов;
    - AIMessage с tool_call без id (нельзя соотнести с результатом — провайдер
      отвечает 422 «every assistant function call must have a result in history»).
    Защищённое сообщение (последний запрос пользователя) не удаляется.

    Удаления каскадируют: если AIMessage с вызовами [A, B] удалён (ответ B
    вытеснен), его оставшийся ответ ToolMessage(A) становится сиротой; если
    удалён ToolMessage(B) (его родитель срезан max_count), AIMessage с вызовом
    B теряет ответ и тоже должен уйти — вместе с остальными своими ответами.
    Поэтому фильтруем до неподвижной точки, пересчитывая множества после
    каждого прохода: однопроходная версия оставляла осиротевшие ToolMessage
    (parents/answered считались до удаления) и API отвечал 400.
    """
    # Не-сообщения невалидны для API всегда.
    window = [m for m in window if isinstance(m, BaseMessage)]
    while True:
        # Ведущие ToolMessage невалидны всегда: их родитель срезан началом окна.
        while window and isinstance(window[0], ToolMessage) and window[0] is not protected:
            window = window[1:]

        answered = {m.tool_call_id for m in window
                    if isinstance(m, ToolMessage) and m.tool_call_id}
        parents = set()
        for m in window:
            if _has_tool_calls(m):
                parents.update(tid for tid in _tool_call_ids_all(m) if tid)

        out = []
        for m in window:
            if m is not protected:
                if isinstance(m, ToolMessage):
                    if not m.tool_call_id or m.tool_call_id not in parents:
                        continue
                elif isinstance(m, AIMessage) and _has_tool_calls(m):
                    ids = _tool_call_ids_all(m)
                    if any(not tid for tid in ids):
                        continue      # вызов без id — API сочтёт его без результата
                    if not all(tid in answered for tid in ids):
                        continue
            out.append(m)

        if len(out) == len(window):
            return out
        window = out


def repair_missing_tool_results(messages: List[BaseMessage]) -> Tuple[List[BaseMessage], int]:
    """
    Гарантирует инвариант OpenAI-совместимого API: у каждого assistant tool_call
    есть парный результат, СТОЯЩИЙ ПОСЛЕ этого вызова. Страховка от 422 «every
    assistant function call must have a result in history» — чинит историю прямо
    перед отправкой.

    - выкидывает не-сообщения;
    - у AIMessage убирает tool_calls без id (их нельзя связать с результатом);
    - на каждый вызов, для которого ПОСЛЕ него нет свободного ToolMessage с тем же
      id (нет вовсе, стоит раньше, или id уже «использован» предыдущим дублем),
      дописывает ToolMessage-заглушку «прервано выполнение» сразу после вызова.

    Позиционная проверка важна: GigaChat сопоставляет результат с вызовом по
    порядку в истории, поэтому множество id без учёта позиции (старая версия)
    оставляло «ответ» до вызова или дубликат id без результата — и снова 422.

    Возвращает (исправленный список, число добавленных заглушек).
    """
    result_positions: dict = {}
    for i, m in enumerate(messages):
        if isinstance(m, ToolMessage) and getattr(m, "tool_call_id", None):
            result_positions.setdefault(m.tool_call_id, []).append(i)
    used = set()  # позиции ToolMessage, уже сопоставленные с вызовом
    out: List[BaseMessage] = []
    added = 0
    for i, m in enumerate(messages):
        if not isinstance(m, BaseMessage):
            continue
        if isinstance(m, AIMessage) and (getattr(m, "tool_calls", None) or []):
            clean_calls = []
            for tc in m.tool_calls:
                tid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if tid:
                    clean_calls.append((tc, tid))
            if len(clean_calls) != len(m.tool_calls):
                m = m.model_copy(update={"tool_calls": [tc for tc, _ in clean_calls]})
            out.append(m)
            stubs = []
            for tc, tid in clean_calls:
                pos = next((p for p in result_positions.get(tid, [])
                            if p > i and p not in used), None)
                if pos is not None:
                    used.add(pos)
                    continue
                name = (tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")) or ""
                stubs.append(ToolMessage(
                    content="⚠️ Прервано выполнение: результат не получен",
                    tool_call_id=tid, name=name))
                added += 1
            out.extend(stubs)
            continue
        out.append(m)
    return out, added


def group_tool_results(messages: Sequence[BaseMessage],
                       stub_text: str = "⚠️ Прервано выполнение: результат не получен"
                       ) -> Tuple[List[BaseMessage], int]:
    """
    Гарантирует СМЕЖНОСТЬ пары «вызов → результат»: ToolMessage должен стоять
    НЕПОСРЕДСТВЕННО после своего assistant tool_call. GigaChat сопоставляет пару
    по позиции и отвечает 422 «every assistant function call must have a result
    in history» даже тогда, когда результат в истории ЕСТЬ, но стоит позже —
    после реплик пользователя (такое оставляют прерванные ходы и заглушки,
    дописанные в конец состояния). Проверки «результат где-то после» этот случай
    не видят — поэтому нужен именно перенос.

    - не-сообщения выбрасываются;
    - у AIMessage снимаются tool_calls без id (их нельзя связать с результатом);
    - каждый ToolMessage переносится к своему вызову; id потребляются по порядку,
      поэтому дубликаты id безопасны (второй дубль достанется следующему вызову
      с тем же id или будет выброшен как сирота);
    - ToolMessage без вызова в списке (родитель вытеснен) — выбрасывается;
    - вызов вовсе без результата получает заглушку сразу после себя.

    Идемпотентно: повторный запуск не меняет уже смежный список (и не создаёт
    новых заглушек). Возвращает (исправленный список, сколько сообщений
    перенесено/добавлено/убрано).
    """
    msgs = [m for m in messages if isinstance(m, BaseMessage)]
    results: dict = {}
    for m in msgs:
        if isinstance(m, ToolMessage) and getattr(m, "tool_call_id", None):
            results.setdefault(m.tool_call_id, []).append(m)
    used: set = set()          # id() уже сопоставленных ToolMessage
    out: List[BaseMessage] = []
    added = 0
    for m in msgs:
        if isinstance(m, ToolMessage):
            continue           # результат встанет непосредственно после вызова
        calls = []
        if isinstance(m, AIMessage):
            raw = getattr(m, "tool_calls", None) or []
            calls = [(tc, tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None))
                     for tc in raw]
            calls = [(tc, tid) for tc, tid in calls if tid]
            if len(calls) != len(raw):
                m = m.model_copy(update={"tool_calls": [tc for tc, _ in calls]})
        out.append(m)
        for tc, tid in calls:
            pool = results.get(tid, [])
            idx = next((k for k, t in enumerate(pool) if id(t) not in used), None)
            if idx is not None:
                used.add(id(pool[idx]))
                out.append(pool[idx])
                continue
            name = (tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")) or ""
            out.append(ToolMessage(content=stub_text, tool_call_id=tid, name=name))
            added += 1
    orig_pos = {id(m): i for i, m in enumerate(msgs) if isinstance(m, ToolMessage)}
    kept_pos = {id(m): i for i, m in enumerate(out)
                if isinstance(m, ToolMessage) and id(m) in orig_pos}
    moved = sum(1 for mid, i in kept_pos.items() if orig_pos[mid] != i)
    dropped = sum(1 for m in msgs
                  if isinstance(m, ToolMessage) and id(m) not in kept_pos)
    return out, moved + added + dropped


def strip_all_tool_calls(messages: List[BaseMessage]) -> List[BaseMessage]:
    """
    Жёсткое восстановление от 422: снимает tool_calls у всех AIMessage (сообщение
    становится обычным текстом — результат ему не нужен) и убирает ToolMessage
    (без родителя они сами невалидны). Теряет структуру вызовов, но оживляет
    мёртвый тред. Применяется только как последняя попытка после неудачного ремонта.
    """
    out: List[BaseMessage] = []
    for m in messages:
        if not isinstance(m, BaseMessage):
            continue
        if isinstance(m, ToolMessage):
            continue
        if isinstance(m, AIMessage) and (getattr(m, "tool_calls", None) or []):
            out.append(m.model_copy(update={"tool_calls": [], "invalid_tool_calls": []}))
            continue
        out.append(m)
    return out


def fit_window(messages: Sequence[BaseMessage], budget: int,
               max_count: Optional[int] = None,
               tools: Optional[list] = None,
               capacity: Optional[int] = None) -> Tuple[List[BaseMessage], Dict[str, int]]:
    """
    Возвращает (окно, статистику). Окно вписывается в budget токенов (жёсткий
    потолок вытеснения), max_count ограничивает число сообщений сверху (расчётный
    дефолт — 10% бюджета, см. config._keep_last_messages).

    capacity — ёмкость диалога для порога COMPACT_START_PERCENT
    (MAX_CONTEXT − system − safety, см. capacity_for). По умолчанию равна budget,
    что сохраняет прежнее поведение.

    Ступени делятся на два класса:
    - «предупредительные» (микро-компакт выводов, обрезка аргументов записи)
      включаются, когда окно заполнено больше чем на COMPACT_START_PERCENT
      ОТ ЁМКОСТИ (capacity), а не от урезанного бюджета вытеснения — поэтому
      компакт не запускается раньше времени при незагруженном окне;
    - аварийные (сжатие старых выводов, вытеснение сообщений) срабатывают
      независимо от порога — только при реальной нехватке бюджета (budget).
    """
    # Не-сообщения (маркер compact и т.п.) не должны попадать в оценку токенов
    # и в запрос к API (иначе 422/400).
    messages = [m for m in messages if isinstance(m, BaseMessage)]
    total = len(messages)
    tail = list(messages)
    if max_count and total > max_count:
        tail = tail[-max_count:]
    tail, clipped = _clip_tool_outputs(tail)

    # Удаление по запросу модели (drop_context): модель вызвала инструмент,
    # теперь fit_window находит ref в истории, помечает и сворачивает.
    # Работает независимо от порога заполнения: модель явно попросила удалить.
    dropped_by_model = 0
    if config.MODEL_CONTEXT_CONTROL:
        drop_refs = _find_drop_refs(messages)
        if drop_refs:
            for ref in drop_refs:
                tail, _ = mark_for_drop(tail, ref)
            tail, dropped_by_model = drop_marked(tail)

    # Последний запрос пользователя должен остаться в контексте
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    if last_human is not None and not any(m is last_human for m in tail):
        tail = [last_human] + tail
    tail = _sanitize(tail, last_human)

    # Калибровка снимается один раз, дальше только аддитивные суммы (линейно по размеру)
    schema = _approx_count([], tools) if tools else 0
    per = [_approx_count([m]) for m in tail]
    approx = schema + sum(per)
    calibrated = count_tokens(tail, tools)
    factor = calibrated / approx if approx else 1.0
    limit = budget / factor if factor > 0 else budget

    # «Предупредительные» ступени: только когда окно уже заметно заполнено.
    # Доля считается от ЁМКОСТИ диалога (capacity = MAX_CONTEXT − system − safety),
    # а не от бюджета вытеснения (budget): порог не должен зависеть от резерва под
    # ответ, иначе компакт включается раньше 70% заполнения окна.
    #
    # Ёмкость задана в РЕАЛЬНЫХ (калиброванных) токенах, как и `calibrated` ниже —
    # порог срабатывает ровно там, где индикатор показывает «ёмкость N%». Раньше
    # сравнивалась СЫРАЯ оценка с ёмкостью, поделённой на factor: при factor>1
    # микро-компакт опаздывал на (factor−1)·100% ёмкости (индикатор «ёмкость 75%»,
    # а триггер «70% ёмкости» ещё молчал).
    cap = int(capacity) if capacity else budget
    compacted = 0
    trimmed = 0
    if calibrated > cap * max(0.0, min(1.0, config.COMPACT_START_PERCENT / 100.0)):
        tail, compacted = _micro_compact(tail, budget)
        tail, trimmed = _trim_call_args(tail, budget)
        per = [_approx_count([m]) for m in tail]
        approx = schema + sum(per)

    # Ступень 1: сжать старые выводы инструментов, прежде чем выбрасывать сообщения
    compressed = 0
    if approx > limit:
        tail, compressed = _compress_old_tool_outputs(tail, budget)
        per = [_approx_count([m]) for m in tail]
        approx = schema + sum(per)

    # Ступень 2: вытеснять самые старые сообщения, пока бюджет не будет выполнен
    dropped = 0
    if approx > limit:
        keep = [True] * len(tail)
        for i, m in enumerate(tail):
            if approx <= limit or len(tail) - dropped <= 1:
                break
            if m is last_human or _is_system_note(m):
                continue
            approx -= per[i]
            keep[i] = False
            dropped += 1
        tail = [m for m, k in zip(tail, keep) if k]
        tail = _sanitize(tail, last_human)

    # Смежность результатов: GigaChat требует, чтобы ToolMessage стоял
    # НЕПОСРЕДСТВЕННО после своего вызова. Прерванные ходы оставляли «ответ»
    # далеко позади вызова (заглушки дописывались в конец состояния) — API
    # отвечал 422, хотя формально результат был. Перестройка здесь покрывает
    # и живой запрос, и персист сжатого окна (_compact_state_messages).
    tail, grouped = group_tool_results(tail)

    tokens = int((schema + sum(_approx_count([m]) for m in tail)) * factor)
    stats = {
        "total": total,
        "kept": len(tail),
        "tokens": tokens,
        "clipped": clipped,
        "compacted": compacted,
        "trimmed": trimmed,
        "compressed": compressed,
        "dropped": dropped,
        "dropped_by_model": dropped_by_model,
        "grouped": grouped,
        "parts": _breakdown(tail, tools),
        "capacity": cap,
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
    """Сколько токенов остаётся на окно диалога при данном системном блоке.

    Это ЖЁСТКИЙ потолок (для вытеснения): учитывает резерв под ответ модели
    (MAX_TOKENS_RESPONSE) и запас на погрешность. Для порога микро-компакта
    используется capacity_for — он от резерва под ответ не зависит.
    """
    limit = config.MAX_CONTEXT if max_context is None else max_context
    return max(512, limit - system_tokens - config.MAX_TOKENS - config._ctx_safety)


def capacity_for(system_tokens: int, max_context: Optional[int] = None) -> int:
    """Ёмкость диалога для порога COMPACT_START_PERCENT.

    MAX_CONTEXT − системный блок − CONTEXT_SAFETY. В отличие от budget_for,
    НЕ вычитает MAX_TOKENS_RESPONSE и не умножается на BUDGET_FACTOR: момент
    старта компакта не должен зависеть от резерва под ответ (который бывает
    несоразмерно большим) и от дрейфа калибровки. Так «70%» означает 70% от
    реально доступной диалогу части окна, а не от урезанного бюджета.
    """
    limit = config.MAX_CONTEXT if max_context is None else max_context
    return max(512, limit - system_tokens - config._ctx_safety)


# ===== ИНДИКАТОР ЗАПОЛНЕНИЯ ОКНА =====

def fill_percent(used: int, limit: int) -> int:
    """Процент заполнения от реального лимита окна модели."""
    if not limit or limit <= 0:
        return 0
    return int(round(100 * max(0, int(used)) / int(limit)))


def format_bar(pct: int, width: int = 0) -> str:
    """Полоса заполнения; ширина берётся из CTX_BAR_WIDTH."""
    width = width or max(8, config.CTX_BAR_WIDTH)
    filled = max(0, min(width, int(round(width * min(max(0, pct), 100) / 100))))
    return "█" * filled + "░" * (width - filled)


def _k(value: float) -> str:
    value = int(value)
    return f"{value / 1000:.1f}k" if value >= 1000 else str(value)


def request_tokens(info: Dict[str, Any]) -> int:
    """Размер запроса для индикатора заполнения: системный блок + окно диалога
    (калиброванная оценка). `real` (факт input_tokens API) НЕ используется для
    процента — провайдер (GigaChat) шлёт его с разбросом 489…18k по шагам одного
    хода, из-за чего процент скачет 2%→0% при растущем окне. `real` остаётся в
    CTX_INFO для калибровки бюджета (_calibrate_budget читает его напрямую)."""
    return int(info.get("tokens", 0)) + int(info.get("system", 0))


def describe_fill(info: Dict[str, Any], limit: int = 0) -> str:
    """
    Одна строка индикатора: насколько заполнено окно и из чего оно сложилось.
    Фактический input_tokens из ответа модели точнее оценки, поэтому при наличии
    используется он; оценка помечается префиксом ~.
    """
    limit = int(limit or config.MAX_CONTEXT)
    used = request_tokens(info)
    pct = fill_percent(used, limit)
    parts = info.get("parts") or {}
    seg = [f"[CTX {pct}%] {format_bar(pct)}", f"{_k(used)}/{_k(limit)}"]
    if info.get("real"):
        seg.append(f"API {_k(int(info["real"]))}")
    # Ёмкость диалога — база порога COMPACT_START_PERCENT: [CTX %] считается от
    # лимита модели (как близко к ошибке API), а ёмкость NN% — от доступной
    # диалогу части окна (MAX_CONTEXT − system − safety), к которой привязан порог
    # микро-компакта. Обе цифры нужны: первая — риск ошибки API, вторая — когда
    # начнётся/уже идёт сжатие.
    capacity = int(info.get("capacity") or info.get("budget") or 0)
    cap_pct = 0
    if capacity > 0:
        # `tokens` уже включает схемы инструментов (см. request_tokens) —
        # повторно их не прибавляем, иначе процент мог показывать >100%.
        cap_pct = fill_percent(int(info.get("tokens", 0)), capacity)
        seg.append(f"ёмкость {cap_pct}%")
    for key, label in (("system", "система"), ("schemas", "схемы"),
                       ("call_args", "аргументы"), ("tool_out", "выводы"),
                       ("ai_text", "модель"), ("human", "постановка")):
        value = int(info.get(key, 0) if key == "system" else parts.get(key, 0))
        if value:
            seg.append(f"{label} {_k(value)}")
    if info.get("kept") is not None:
        seg.append(f"окно {info['kept']}/{info['total']}")
    for key, label in (("clipped", "срезано"), ("compacted", "компакт"),
                       ("trimmed", "обрезано"), ("compressed", "сжато"),
                       ("dropped", "вытеснено")):
        if info.get(key):
            seg.append(f"{label} {info[key]}")
    line = " · ".join(seg)
    # ‼ — только реальный предел: вытеснение сообщений или запрос упёрся в окно
    # модели. Раньше сюда попадал «бюджет >100%», из-за чего маркер висел всегда.
    if info.get("dropped") or pct >= 100:
        return line + "  ‼ окно на пределе"
    # ⚠ — предупреждение о приближении к лимиту модели либо к порогу ёмкости,
    # с которого начнётся микро-компакт.
    if pct >= config.CTX_WARN_PERCENT or cap_pct >= config.COMPACT_START_PERCENT:
        return line + "  ⚠ близко к пределу"
    return line


