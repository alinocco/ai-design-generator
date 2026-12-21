"""Оркестратор: ведёт ProjectState по версиям и решает, кого из агентов звать.

    бриф ──► Аналитик брифа ──► ограничения ─┐
                                              ├─► Планировщик (солвер) ─► Критик ─► версия N
    правка ─► Агент правок ──► ограничения ──┘        ▲  только затронутые комнаты

LLM участвует только в переводе текста в ограничения. Расстановку, проверку и решение,
какие комнаты пересчитать, делает код — поэтому ошибку модели видно в списке ограничений,
а не в «кривой» мебели.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..catalog import CATALOG
from ..geometry.validate import Issue, validate_plan
from ..schemas import (
    Comment,
    Constraint,
    ConstraintSource,
    Plan,
    ProjectState,
    Rule,
    Stage,
)
from ..solver import generate_layout
from ..store import VersionStore
from .brief_analyst import analyze_brief
from .drafts import merge_constraints
from .edit_agent import EditResult, parse_edit
from .llm import LLMClient, Usage


@dataclass
class Turn:
    state: ProjectState
    reply: str
    changed: bool = True
    rooms: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class Orchestrator:
    def __init__(
        self,
        llm: LLMClient | None,
        store: VersionStore | None = None,
        *,
        time_limit: float = 5.0,
    ):
        self.llm = llm
        self.store = store
        self.time_limit = time_limit

    @property
    def log(self):
        return self.llm.log if self.llm else []

    # --- новый проект ---------------------------------------------------------------
    def start(self, plan: Plan, brief_text: str, project_id: str) -> Turn:
        if self.llm is None:
            raise ValueError("Для текста настройте LLM")
        n0 = len(self.log)
        state = ProjectState(
            project_id=project_id,
            plan=plan,
            stage=Stage.plan_confirmed,
            note="план и бриф",
        )
        plan_errors = [i for i in validate_plan(plan) if i.level == "error"]
        br = analyze_brief(self.llm, plan, brief_text)
        state.brief, state.constraints = br.brief, br.constraints
        res = generate_layout(
            plan, state.brief, state.constraints, time_limit=self.time_limit
        )
        state.layout, state.stage = res.layout, Stage.layout
        reply = _summary(
            res, [r.id for r in plan.rooms], prefix="Расставил мебель по брифу."
        )
        self._save(state, n0)
        warnings = list(br.warnings)
        if plan_errors:
            warnings.append(
                f"в плане {len(plan_errors)} ошибок валидатора (aidesign validate): "
                + ", ".join(sorted({i.code for i in plan_errors}))
            )
        return Turn(
            state,
            reply,
            True,
            [r.id for r in plan.rooms],
            res.issues,
            warnings,
            Usage.of(self.log[n0:]),
        )

    # --- правка к текущей версии ------------------------------------------------------
    def comment(
        self, state: ProjectState, text: str, target: str | None = None
    ) -> Turn:
        if self.llm is None:
            raise ValueError("Для текста настройте LLM")
        n0 = len(self.log)
        cid = f"cm{len(state.comments) + 1}"
        ed = parse_edit(self.llm, state, text, comment_id=cid, target=target)
        if (
            ed.intent == "question"
            and not target
            and "?" not in text
            and any(w in text.lower().split() for w in ("оставь", "закрепи"))
        ):
            from .local_text import parse_local

            try:
                local = parse_local(state, text)
            except ValueError:
                local = None
            if (
                local
                and not local.move
                and local.constraints
                and all(c.rule == Rule.keep for c in local.constraints)
            ):
                ed = local
        return self.apply(state, ed, text, target, n0)

    def apply(
        self, state: ProjectState, ed: EditResult, text: str, target=None, n0=None
    ) -> Turn:
        """Общий путь для формы и LLM. Сначала пробная версия, затем проверка."""
        cid = f"cm{len(state.comments) + 1}"
        if n0 is None:
            n0 = len(self.log)
        usage = Usage.of(self.log[n0:])
        if ed.warnings and ed.intent == "change":
            return Turn(
                state,
                "Не все части правки понятны. Уточните запрос.",
                False,
                [],
                [],
                ed.warnings,
                usage,
            )
        if ed.intent != "change" or not ed.rooms:
            reply = (
                "Уточните комнату или предмет."
                if ed.warnings
                else ed.reply or "Изменений не потребовалось."
            )
            return Turn(state, reply, False, [], [], ed.warnings, usage)

        new = state.next_version(f"правка {cid}: {text.strip()[:80]}")
        new.constraints, dropped = merge_constraints(
            list(state.constraints), ed.constraints
        )
        new.comments.append(
            Comment(
                id=cid,
                stage=Stage.layout,
                text=text.strip(),
                target=target,
                parsed_to=[c.id for c in ed.constraints],
            )
        )
        warnings = list(ed.warnings) + list(ed.notes)
        if dropped:
            warnings.append("отменены прежние правила: " + ", ".join(dropped))

        before = {i.id: i for i in state.layout.items}
        for c in ed.constraints:
            if (
                c.room is None
                and c.rule == Rule.exclude
                and len({i.room for i in before.values() if i.type == c.subject}) > 1
            ):
                return Turn(state, f"Уточните комнату для {c.subject}.", False)
        if (
            len({before[k].room for k in ed.move if k in before}) > 1
            and len({before[k].type for k in ed.move if k in before}) == 1
        ):
            return Turn(state, "Несколько похожих предметов. Выберите комнату.", False)
        locked = {c.subject for c in new.constraints if c.rule == Rule.keep}
        for mid in ed.move:
            if mid not in before or mid in locked:
                return Turn(
                    state,
                    f"{mid} отсутствует или закреплён. Сначала снимите фиксацию.",
                    False,
                )
        for c in ed.constraints:
            if c.rule == Rule.exclude and any(
                i.id in locked and i.type == c.subject and c.room in (None, i.room)
                for i in before.values()
            ):
                return Turn(
                    state, f"{c.subject} закреплён. Сначала снимите фиксацию.", False
                )
        if not ed.move and all(c.rule == Rule.keep for c in ed.constraints):
            if not ed.constraints or not locked <= before.keys():
                return Turn(state, "Не найден предмет для фиксации.", False)
            self._save(new, n0)
            return Turn(
                new,
                "Положение закреплено.",
                True,
                ed.rooms,
                warnings=warnings,
                usage=usage,
            )
        res = self._relayout(new, ed.rooms, ed.move, cid, warnings)
        after = {i.id: i for i in res.layout.items}
        problems = [i.message for i in res.issues if i.level == "error"]
        from .audit import inspect_state, category

        previous_conflicts = {
            (i.code, i.object_id)
            for i in inspect_state(state)
            if category(i) == "Конфликт"
        }
        problems.extend(
            i.message
            for i in res.issues
            if i.level != "error"
            and category(i) == "Конфликт"
            and (i.code, i.object_id) not in previous_conflicts
        )
        for mid in ed.move:
            if (
                mid not in after
                or after[mid].type != before[mid].type
                or not _moved(before[mid], after[mid])
            ):
                problems.append(f"Нет другого места для {mid}.")
        for c in ed.constraints:
            if c.rule in (
                Rule.near,
                Rule.min_clearance,
                Rule.against_wall,
                Rule.require,
            ):
                if not any(
                    i.type == c.subject and c.room in (None, i.room)
                    for i in after.values()
                ):
                    problems.append(f"Не удалось разместить {c.subject}.")
                if (
                    any(
                        i.id in locked
                        and i.type == c.subject
                        and c.room in (None, i.room)
                        for i in before.values()
                    )
                    and c.rule != Rule.require
                ):
                    problems.append(f"{c.subject} закреплён.")
        for room, missing in res.unplaced.items():
            for key in missing:
                if f"{room}_{key}" in before:
                    problems.append(
                        f"Перестал помещаться обязательный предмет {room}_{key}."
                    )
        for room in ed.rooms:
            if any(
                r.room_id == room and r.status not in ("OPTIMAL", "FEASIBLE")
                for r in res.rooms
            ):
                problems.append(f"Не удалось рассчитать комнату {room}.")
        if not problems and before == after and new.constraints == state.constraints:
            return Turn(state, "Правка не изменила расстановку.", False)
        if problems:
            return Turn(
                state,
                f"Правка не применена, остаётся версия {state.version}. "
                + " ".join(dict.fromkeys(problems)),
                False,
                [],
                res.issues,
                ed.warnings,
                usage,
            )
        warnings += [f"Убран {i.id}" for i in before.values() if i.id not in after]
        warnings += [f"Добавлен {key}" for key in after if key not in before]
        warnings += [
            f"Изменён {key}"
            for key in after
            if key in before and before[key] != after[key]
        ]

        new.layout, new.stage = res.layout, Stage.layout
        reply = _summary(res, ed.rooms, prefix=ed.reply)
        self._save(new, n0)
        return Turn(
            new, reply, True, ed.rooms, res.issues, warnings, Usage.of(self.log[n0:])
        )

    def unlock(self, state, target):
        new = state.next_version(f"Снята фиксация {target}")
        new.constraints = [
            c
            for c in new.constraints
            if not (
                c.rule == Rule.keep
                and c.subject == target
                and c.source == ConstraintSource.user
            )
        ]
        if len(new.constraints) == len(state.constraints):
            return Turn(state, "Нет пользовательской фиксации.", False)
        self._save(new, len(self.log))
        return Turn(new, new.note, True)

    def _relayout(
        self,
        state: ProjectState,
        rooms: list[str],
        move: list[str],
        cid: str,
        warnings: list[str],
    ):
        prev = state.layout
        items = {i.id: i for i in (prev.items if prev else [])}
        excluded = {
            (c.subject, c.room) for c in state.constraints if c.rule == Rule.exclude
        }
        # «перенеси шкаф»: остальное в его комнате фиксируем на время пересчёта
        transient: list[Constraint] = []
        moved_rooms = {items[m].room for m in move}
        if (
            cid
            and all(
                c.rule == Rule.exclude for c in state.constraints if c.comment_id == cid
            )
            and not move
        ):
            moved_rooms.update(rooms)
        for it in items.values():
            if (
                it.room not in moved_rooms
                or it.id in move
                or any(it.id.startswith(m + "_") for m in move)
            ):
                continue
            if (it.type, None) in excluded or (it.type, it.room) in excluded:
                continue
            if any(it.id.startswith(j + "_") for j in items if j != it.id):
                continue  # пристройку (тумбочку) держит основной предмет
            transient.append(
                Constraint(
                    id=f"{cid}_tmp_{it.id}",
                    kind="hard",
                    rule=Rule.keep,
                    subject=it.id,
                    source=ConstraintSource.system,
                )
            )
        res = generate_layout(
            state.plan,
            state.brief,
            state.constraints + transient,
            previous=prev,
            rooms=rooms,
            time_limit=self.time_limit,
            move=move,
        )
        after = {i.id: i for i in res.layout.items}
        stuck = [m for m in move if not _moved(items[m], after.get(m))]
        if stuck:
            warnings.append("не нашлось другого места для: " + ", ".join(stuck))
        unplaced_moved = [
            m
            for m in move
            if m not in after
            and items[m].type
            not in {c.subject for c in state.constraints if c.rule == Rule.exclude}
        ]
        if unplaced_moved:
            warnings.append(
                "на новом месте не поместилось: " + ", ".join(unplaced_moved)
            )
        return res

    def _save(self, state: ProjectState, n0: int):
        if not self.store:
            return
        self.store.save(state)
        if not self.log[n0:]:
            return
        log = Path(self.store.root) / state.project_id / "llm_log.jsonl"
        with log.open("a", encoding="utf-8") as f:
            for call in self.log[n0:]:
                rec = asdict(call) | {"version": state.version}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _moved(a, b) -> bool:
    return (
        b is None
        or abs(a.x - b.x) > 100
        or abs(a.y - b.y) > 100
        or a.rotation != b.rotation
    )


_KEY_NAMES = {
    "bath": "ванна или душ",
    "bed": "кровать",
}  # ключи запросов, не типы каталога


# Замечания самой расстановки (Критик). Остальное в res.issues — нормоконтроль.
CRITIC_CODES = {"item_outside_room", "items_overlap", "blocks_door", "no_passage"}


def _summary(res, rooms: list[str], prefix: str = "") -> str:
    from .audit import category

    parts = [prefix.strip()] if prefix.strip() else []
    for room_id, keys in res.unplaced.items():
        names = [
            _KEY_NAMES.get(k) or (CATALOG[k].name_ru.lower() if k in CATALOG else k)
            for k in keys
        ]
        parts.append(f"В {room_id} не поместилось: {', '.join(names)}.")
    critic = [i for i in res.issues if i.code in CRITIC_CODES]
    norms = [i for i in res.issues if i.code not in CRITIC_CODES and i.code != "not_placed"]
    errors = [i for i in critic if i.level == "error"]
    if errors:
        parts.append(f"Критик нашёл ошибки: {len(errors)}.")
    warns = [i for i in critic if i.level != "error"]
    if warns:
        parts.append("Замечания Критика: " + " ".join(i.message for i in warns[:3]))
    # нормоконтроль: конфликты называем, «нет данных» и «проверить вручную» — одной строкой
    conflicts = [i for i in norms if category(i) == "Конфликт"]
    if conflicts:
        parts.append("Нормоконтроль: " + " ".join(i.message for i in conflicts[:2]))
    rest = len(norms) - len(conflicts)
    if rest:
        head = f"Ещё {rest}" if conflicts else f"Нормоконтроль: {rest}"
        parts.append(f"{head} пунктов требуют данных или ручной проверки "
                     "(вкладка «Проверки» или aidesign validate).")
    return " ".join(parts)
