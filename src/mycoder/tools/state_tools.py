"""
Инструменты управления контекстом агента: состояние проекта (уровень 1)
и план текущей задачи (уровень 2). Реализуют правило "план умирает с пунктом".
"""
from langchain_core.tools import tool

from ..config import config
from ..utils.project_state import (
    ProjectState, load_plan, save_plan, clear_plan, STATUSES,
)


def _parse_steps(steps: str) -> list:
    return [s.strip() for s in str(steps).splitlines() if s.strip()][:config.PLAN_MAX_LINES]


def _auto_structure() -> str:
    """Автогенерация раздела «структура» из карты репозитория (RepoMap).

    Вызывается, только если модель передала пустой structure: тогда раздел
    заполняется детерминированно (папки + ключевые символы), и PROJECT_STATE.md
    и карта не расходятся. Любая ошибка — пустая строка: инициализация
    состояния не должна падать из-за парсера.
    """
    if not getattr(config, "REPO_MAP_ENABLED", False):
        return ""
    try:
        from ..utils import repo_map as repomap
        data = repomap.build(max_files=config.REPO_MAP_MAX_FILES)
        return repomap.summarize_for_state(data, max_bytes=config.STATE_MAX_BYTES // 2)
    except Exception:
        return ""


@tool
def init_project_state(goals: str, structure: str, roadmap: str = "") -> str:
    """
    Инициализация состояния проекта (уровень 1). Вызывать ОДНОКРАТНО, если PROJECT_STATE.md ещё нет.
    roadmap — строки вида "id | название | статус" (статус: в работе/выполнено/отменено/отложено).
    """
    if ProjectState.exists():
        return "❌ Состояние уже существует. Правь разделы через update_state_section / set_item_status."
    st = ProjectState()
    st.goals = goals
    # Пустой structure дополняем из карты: модель часто инициализирует состояние
    # «на глаз», а дерево папок и ключевые символы дешевле взять из RepoMap.
    st.structure = structure or _auto_structure()
    for line in roadmap.splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2:
            status = parts[2] if len(parts) >= 3 and parts[2] in STATUSES else "отложено"
            st.add_item(parts[0], parts[1], status)
    st.save()
    warn = ""
    if st.size_bytes() > config.STATE_MAX_BYTES:
        over = st.size_bytes() - config.STATE_MAX_BYTES
        warn = (f" ⚠️ размер {st.size_bytes()}Б > лимита {config.STATE_MAX_BYTES}Б (+{over}Б): "
                f"подрежь цели/структуру через update_state_section (подробный разбор — в "
                f"план пункта), артефакт уходит в контекст целиком.")
    return f"✅ PROJECT_STATE.md создан: {len(st.roadmap)} пунктов, {st.size_bytes()} байт.{warn}"


@tool
def read_project_state() -> str:
    """Прочитать состояние проекта целиком (цели, структура, дорожная карта)."""
    st = ProjectState.load()
    if not ProjectState.exists():
        return "❌ PROJECT_STATE.md отсутствует. Вызови init_project_state."
    return st.render()


@tool
def get_roadmap_item(item_id: str) -> str:
    """Выборка факта из состояния по ключу: статус/результат/решение пункта дорожной карты."""
    it = ProjectState.load().get_item(item_id)
    if not it:
        return f"❌ Пункт '{item_id}' не найден в дорожной карте."
    return (f"Пункт {it['id']}: {it['title']}\n"
            f"- статус: {it['status']}\n- результат: {it['result'] or '—'}\n"
            f"- решение: {it['decision'] or '—'}")


@tool
def update_state_section(section: str, content: str) -> str:
    """
    Точечно переписать раздел состояния: section = 'цели' | 'структура'.
    Если затронут активный пункт — пересобери его план (start_item) по правилу перехода.
    """
    st = ProjectState.load()
    if not st.update_section(section, content):
        return "❌ Неизвестный раздел. Допустимы: 'цели', 'структура'."
    size = st.size_bytes()
    if size > config.STATE_MAX_BYTES:
        # Не пишем и не режем: oversized-раздел отклоняется с точным таргетом.
        # Иначе файл раздувается (to_context_block льёт его в контекст целиком) и
        # размытое «сократи» провоцирует повтор того же вызова → карусель.
        overflow = size - config.STATE_MAX_BYTES
        allowed = max(0, len(content.encode("utf-8")) - overflow)
        return (f"❌ Раздел '{section}' НЕ записан: состояние выросло бы до {size}Б "
                f"> лимита {config.STATE_MAX_BYTES}Б. Сократи content минимум на "
                f"{overflow}Б (раздел ≤ {allowed}Б ≈ {allowed // 2} символов кириллицы). "
                f"Подробный разбор держи в плане пункта (start_item) или в поле 'решение' "
                f"(set_item_status/close_item); в состояние — только краткая сводка.")
    st.save()
    return f"✅ Раздел '{section}' обновлён, {size}Б."


@tool
def set_item_status(item_id: str, status: str, result: str = "", decision: str = "") -> str:
    """Записать пункту статус/результат/решение. status: в работе/выполнено/отменено/отложено."""
    if status not in STATUSES:
        return f"❌ Недопустимый статус '{status}'. Нужно одно из: {', '.join(STATUSES)}."
    st = ProjectState.load()
    if not st.set_item_status(item_id, status, result, decision):
        return f"❌ Пункт '{item_id}' не найден."
    st.save()
    return f"✅ Пункт {item_id}: статус='{status}'."


@tool
def start_item(item_id: str, steps: str) -> str:
    """
    Начать пункт дорожной карты (вход во внутренний цикл): ставит статус 'в работе'
    и создаёт план текущей задачи. steps — по строке на шаг (5–10).
    """
    st = ProjectState.load()
    it = st.get_item(item_id)
    if not it:
        return f"❌ Пункт '{item_id}' не найден. Сначала добавь его в дорожную карту."
    plan_steps = _parse_steps(steps)
    if not plan_steps:
        return "❌ Пустой план. Передай шаги построчно."
    st.set_item_status(item_id, "в работе")
    st.save()
    save_plan({"item_id": str(item_id), "steps": plan_steps})
    return f"✅ Пункт {item_id} 'в работе', план: {len(plan_steps)} шагов(а)."


@tool
def complete_plan_step(step: str) -> str:
    """Отметить шаг плана выполненным (удаляет из плана). Когда план пуст — закрой пункт close_item."""
    plan = load_plan()
    if not plan.get("steps"):
        return "⚠️ Активного плана нет. Сначала start_item."
    target = step.strip().lower()
    for i, s in enumerate(plan["steps"]):
        if s.strip().lower() == target or target in s.strip().lower():
            plan["steps"].pop(i)
            save_plan(plan)
            left = len(plan["steps"])
            hint = " План пуст — можно close_item." if left == 0 else f" Осталось шагов: {left}."
            return f"✅ Шаг выполнен.{hint}"
    return f"❌ Шаг '{step}' не найден в плане."


@tool
def close_item(item_id: str, result: str, decision: str = "", confirm: bool = False) -> str:
    """
    Ребро возврата: закрыть пункт. План должен быть пуст (иначе отказ).
    Пишет статус 'выполнено' + результат + решение в состояние и удаляет план/историю задачи.
    При CLOSE_REQUIRES_CONFIRM=true требует confirm=True (подтверждение человека).
    """
    st = ProjectState.load()
    it = st.get_item(item_id)
    if not it:
        return f"❌ Пункт '{item_id}' не найден."

    plan = load_plan()
    if str(plan.get("item_id")) == str(item_id) and plan.get("steps"):
        return (f"❌ Нельзя закрыть: у пункта {item_id} ещё {len(plan['steps'])} "
                f"невыполненных шагов(а). Заверши их или отмени пункт.")

    if config.CLOSE_REQUIRES_CONFIRM and not confirm:
        draft = (f"Черновик закрытия пункта {item_id}: статус='выполнено', "
                 f"результат='{result}', решение='{decision or '—'}'. "
                 f"Подтверди (confirm=True) или откажи.")
        return f"⏸️ Требуется подтверждение. {draft}"

    st.set_item_status(item_id, "выполнено", result, decision)
    st.save()
    if str(plan.get("item_id")) == str(item_id):
        clear_plan()
    return f"✅ Пункт {item_id} закрыт: результат и решение записаны, план удалён."
