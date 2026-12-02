"""
Состояние проекта (уровень 1 контекста) и план текущей задачи (уровень 2).

PROJECT_STATE.md — единственный артефакт состояния, живёт ВНЕ контекста агента
(.mycoder/PROJECT_STATE.md). Структура:
  ## Цели
  ## Структура
  ## Дорожная карта   (таблица: id | название | статус | результат | решение)

План текущей задачи — в отдельном sidecar-файле active_plan.json, существует
только пока активен пункт дорожной карты. При закрытии пункта план удаляется.
"""
import json
from typing import List, Optional

from ..config import config

STATUSES = ("в работе", "выполнено", "отменено", "отложено")

_HEADER = "# PROJECT STATE\n\n"
_GOALS = "## Цели\n"
_STRUCT = "## Структура\n"
_ROAD = "## Дорожная карта\n"
_TABLE_HEAD = "| id | название | статус | результат | решение |\n|----|----------|--------|-----------|---------|"


def _cell(text: str) -> str:
    """Экранирование трубы и переносов внутри ячейки таблицы."""
    return str(text).replace("|", "/").replace("\r", " ").replace("\n", " ").strip()


class ProjectState:
    def __init__(self, goals: str = "", structure: str = "", roadmap: Optional[List[dict]] = None):
        self.goals = goals
        self.structure = structure
        self.roadmap = roadmap or []  # список dict: id,title,status,result,decision

    # ---------- доступ к файлу ----------
    @classmethod
    def load(cls) -> "ProjectState":
        p = config.PROJECT_STATE_FILE
        if not p.exists():
            return cls()
        return cls._parse(p.read_text(encoding="utf-8"))

    def save(self) -> None:
        config.PROJECT_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.PROJECT_STATE_FILE.write_text(self.render(), encoding="utf-8")

    @staticmethod
    def exists() -> bool:
        return config.PROJECT_STATE_FILE.exists()

    # ---------- сериализация ----------
    def render(self) -> str:
        lines = [_HEADER, _GOALS, self.goals.strip() or "(не заданы)", "",
                 _STRUCT, self.structure.strip() or "(не задана)", "", _ROAD, _TABLE_HEAD]
        for it in self.roadmap:
            lines.append("| {id} | {t} | {s} | {r} | {d} |".format(
                id=_cell(it.get("id", "")), t=_cell(it.get("title", "")),
                s=_cell(it.get("status", "отложено")), r=_cell(it.get("result", "")),
                d=_cell(it.get("decision", ""))))
        return "\n".join(lines) + "\n"

    @classmethod
    def _parse(cls, text: str) -> "ProjectState":
        def section(marker: str, nxt: str) -> str:
            start = text.find(marker)
            if start < 0:
                return ""
            start += len(marker)
            end = text.find(nxt, start)
            return (text[start:] if end < 0 else text[start:end]).strip()

        goals = section(_GOALS, _STRUCT)
        structure = section(_STRUCT, _ROAD)
        roadmap = []
        block = text[text.find(_ROAD):] if _ROAD in text else ""
        for line in block.splitlines():
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 5 or cells[0] in ("id", "") or set(cells[0]) <= set("-: "):
                continue
            roadmap.append({"id": cells[0], "title": cells[1], "status": cells[2],
                            "result": cells[3], "decision": cells[4]})
        return cls(goals, structure, roadmap)

    # ---------- операции ----------
    def get_item(self, item_id: str) -> Optional[dict]:
        for it in self.roadmap:
            if str(it.get("id")) == str(item_id):
                return it
        return None

    def add_item(self, item_id: str, title: str, status: str = "отложено") -> None:
        it = self.get_item(item_id)
        if it:
            it["title"] = title
            it["status"] = status
        else:
            self.roadmap.append({"id": str(item_id), "title": title,
                                 "status": status, "result": "", "decision": ""})

    def set_item_status(self, item_id: str, status: str, result: str = "", decision: str = "") -> bool:
        it = self.get_item(item_id)
        if not it:
            return False
        it["status"] = status
        if result:
            it["result"] = result
        if decision:
            it["decision"] = decision
        return True

    def update_section(self, name: str, content: str) -> bool:
        key = name.strip().lower()
        if key in ("цели", "goals", "цель"):
            self.goals = content
            return True
        if key in ("структура", "structure"):
            self.structure = content
            return True
        return False

    def size_bytes(self) -> int:
        return len(self.render().encode("utf-8"))

    def to_context_block(self) -> str:
        """Весь артефакт состояния для вставки в контекст (уровень 1, всегда целиком)."""
        return self.render()


# ===== Уровень 2: план текущей задачи (sidecar) =====
def _empty_plan() -> dict:
    return {"item_id": "", "steps": []}


def load_plan() -> dict:
    p = config.PLAN_FILE
    if not p.exists():
        return _empty_plan()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or "steps" not in d:
            return _empty_plan()
        return d
    except Exception:
        return _empty_plan()


def save_plan(plan: dict) -> None:
    config.PLAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.PLAN_FILE.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_plan() -> None:
    try:
        if config.PLAN_FILE.exists():
            config.PLAN_FILE.unlink()
    except Exception:
        pass


def plan_to_context_block() -> str:
    """Блок плана для вставки в контекст (уровень 2, только при активной задаче)."""
    plan = load_plan()
    if not plan.get("steps"):
        return ""
    head = f"## План текущей задачи (пункт {plan.get('item_id','?')})\n"
    body = "\n".join(f"- [ ] {s}" for s in plan["steps"])
    return head + body
