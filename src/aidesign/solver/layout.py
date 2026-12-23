"""Расстановка по всей квартире: программа каждой комнаты → солвер → проверка Критиком."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..catalog import CATALOG, HOME_ROOMS, Request, program_for
from ..geometry.clearance import WET_PASSAGE_MM, WET_ROOMS, check_layout
from ..geometry.core import room_area_m2
from ..geometry.validate import Issue
from ..schemas import Brief, Constraint, ConstraintSource, Item, Layout, Plan, Rule
from .room import RoomResult, solve_room


@dataclass
class LayoutResult:
    layout: Layout
    rooms: list[RoomResult] = field(default_factory=list)
    issues: list[Issue] = field(
        default_factory=list
    )  # от Критика (геометрия) и от солвера

    @property
    def unplaced(self) -> dict[str, list[str]]:
        return {r.room_id: r.unplaced for r in self.rooms if r.unplaced}


def _room_constraints(constraints: list[Constraint], room_id: str) -> list[Constraint]:
    return [c for c in constraints if c.room in (None, room_id)]


def _requirements(
    plan: Plan, constraints: list[Constraint]
) -> dict[str, list[Constraint]]:
    """Правила require → комната, куда добавить предмет.

    Без указанной комнаты берём самую большую комнату подходящего типа (HOME_ROOMS)."""
    out: dict[str, list[Constraint]] = {}
    for c in constraints:
        if c.rule != Rule.require:
            continue
        room_id = c.room
        if room_id is None:
            for rt in HOME_ROOMS.get(c.subject, ()):
                cands = [r for r in plan.rooms if r.type == rt]
                if cands:
                    room_id = max(cands, key=room_area_m2).id
                    break
        if room_id is not None:
            out.setdefault(room_id, []).append(c)
    return out


def _apply_requirements(
    requests: list[Request], reqs: list[Constraint]
) -> list[Request]:
    requests = list(requests)
    for c in reqs:
        if c.subject not in CATALOG:
            continue
        hit = next((r for r in requests if c.subject in r.alternatives), None)
        if hit is None:
            requests.append(
                Request(
                    (c.subject,),
                    required=c.kind == "hard",
                    weight=int(300 * (c.weight or 1)),
                    key=c.subject,
                )
            )
        else:
            # «нужна именно ванна» — выбранный тип становится первым и единственным
            if len(hit.alternatives) > 1:
                hit.alternatives = (c.subject,)
            if c.kind == "hard":
                hit.required = True
            else:
                hit.weight = max(hit.weight, int(300 * (c.weight or 1)))
    return requests


def generate_layout(
    plan: Plan,
    brief: Brief | None = None,
    constraints: list[Constraint] | None = None,
    previous: Layout | None = None,
    rooms: list[str] | None = None,
    variant: str = "A",
    seed: int = 0,
    time_limit: float = 5.0,
    critic_rounds: int = 2,
    move: list[str] | None = None,
) -> LayoutResult:
    """Расставить мебель.

    rooms — пересчитать только эти комнаты (частичная перегенерация после правки);
    остальные берутся из previous без изменений. Ограничение keep фиксирует предмет на месте.
    move — id предметов из previous, которые надо поставить на новое место.
    """
    constraints = constraints or []
    remote = bool(brief and brief.occupants.remote_work)
    adults = brief.occupants.adults if brief else 2
    keep_ids = {c.subject for c in constraints if c.rule == Rule.keep}

    required_by_room = _requirements(plan, constraints)
    prev_by_id = {i.id: i for i in (previous.items if previous else [])}
    avoid_by_room: dict[str, list[Item]] = {}
    for mid in move or []:
        if mid in prev_by_id:
            avoid_by_room.setdefault(prev_by_id[mid].room, []).append(prev_by_id[mid])

    items: list[Item] = []
    results: list[RoomResult] = []
    jobs = {}  # room_id → (requests, constraints, fixed)
    for room in plan.rooms:
        prev_items = [
            i for i in (previous.items if previous else []) if i.room == room.id
        ]
        if rooms is not None and room.id not in rooms:
            items.extend(prev_items)
            continue
        # вместе с предметом остаются его пристройки (кровать → тумбочки)
        fixed = [
            i
            for i in prev_items
            if i.id in keep_ids or any(i.id.startswith(k + "_") for k in keep_ids)
        ]
        fixed_keys = {i.id.removeprefix(f"{room.id}_") for i in fixed}
        requests = _apply_requirements(
            program_for(room.type, room_area_m2(room), remote, adults),
            required_by_room.get(room.id, []),
        )
        excluded = {
            c.subject
            for c in _room_constraints(constraints, room.id)
            if c.rule == Rule.exclude
        }
        requests = [
            r
            for r in requests
            if r.key not in fixed_keys
            and not any(i.type in r.alternatives for i in fixed)
            and not set(r.alternatives) <= excluded
        ]
        if not requests:
            items.extend(fixed)
            continue
        jobs[room.id] = (requests, _room_constraints(constraints, room.id), fixed)
        rr = solve_room(
            plan,
            room.id,
            requests,
            jobs[room.id][1],
            fixed=fixed,
            time_limit=time_limit,
            seed=seed,
            avoid=avoid_by_room.get(room.id),
        )
        results.append(rr)
        items.extend(fixed + rr.items)

    layout = Layout(variant=variant, items=items)
    issues = check_layout(plan, layout)

    # Критик → Планировщик: где к предмету нет прохода, пересчитываем комнату с увеличенной
    # зоной обслуживания этого типа. Новый вариант берём, только если он не хуже.
    for _ in range(critic_rounds):
        flagged: dict[str, set[str]] = {}
        by_id = {i.id: i for i in layout.items}
        for iss in issues:
            if iss.code == "no_passage" and iss.object_id in by_id:
                it = by_id[iss.object_id]
                if it.room in jobs and it.type in CATALOG:
                    flagged.setdefault(it.room, set()).add(it.type)
        if not flagged:
            break
        changed = False
        for room_id, types in flagged.items():
            requests, cons, fixed = jobs[room_id]
            passage = (
                WET_PASSAGE_MM
                if plan.room(room_id).type in WET_ROOMS
                else plan.passage_mm
            )
            have = {
                c.subject: c.params.get("mm", 0)
                for c in cons
                if c.rule == Rule.min_clearance
            }
            extra = [
                Constraint(
                    id=f"critic_{room_id}_{t}",
                    kind="hard",
                    rule=Rule.min_clearance,
                    subject=t,
                    room=room_id,
                    source=ConstraintSource.system,
                    params={
                        "mm": int(max(have.get(t, CATALOG[t].clear_front), 0) + passage)
                    },
                )
                for t in sorted(types)
            ]
            new_cons = [
                c
                for c in cons
                if not (c.rule == Rule.min_clearance and c.subject in types)
            ]
            new_cons += extra
            old = next(r for r in results if r.room_id == room_id)
            rr = solve_room(
                plan,
                room_id,
                requests,
                new_cons,
                fixed=fixed,
                time_limit=time_limit,
                seed=seed,
                avoid=avoid_by_room.get(room_id),
            )
            if not set(rr.unplaced) <= set(old.unplaced) or rr.status not in (
                "OPTIMAL",
                "FEASIBLE",
            ):
                continue
            trial = Layout(
                variant=variant,
                items=[i for i in layout.items if i.room != room_id] + fixed + rr.items,
            )
            trial_issues = check_layout(plan, trial)
            n_old = sum(1 for i in issues if i.object_id in {x.id for x in old.items})
            n_new = sum(
                1 for i in trial_issues if i.object_id in {x.id for x in rr.items}
            )
            if n_new < n_old and sum(i.level == "error" for i in trial_issues) <= sum(
                i.level == "error" for i in issues
            ):
                rr.notes.append(
                    "пересчитано после замечания Критика: " + ", ".join(sorted(types))
                )
                results[results.index(old)] = rr
                jobs[room_id] = (requests, new_cons, fixed)
                layout, issues, changed = trial, trial_issues, True
        if not changed:
            break

    # Если увеличение отступа не помогло, пробуем иную позицию недоступного
    # предмета и альтернативный прибор из той же программы (ванна / душ).
    if critic_rounds:
        for index, old in enumerate(results):
            rid = old.room_id
            blocked = {i.object_id for i in issues if i.code == "no_passage"}
            stuck = [i for i in old.items if i.id in blocked]
            if not stuck:
                continue
            reqs, cons, fixed = jobs[rid]
            attempts = [(cons, stuck)]
            for req in reqs:
                if len(req.alternatives) > 1 and req.key == "bath":
                    for it in old.items:
                        if it.type in req.alternatives and not any(
                            c.rule == Rule.require and c.subject == it.type
                            for c in cons
                        ):
                            skip = Constraint(
                                id="retry",
                                kind="hard",
                                subject=it.type,
                                rule=Rule.exclude,
                                room=rid,
                                source=ConstraintSource.system,
                            )
                            attempts.append((cons + [skip], []))
            for rules, skip_items in attempts:
                rr = solve_room(
                    plan,
                    rid,
                    reqs,
                    rules,
                    fixed=fixed,
                    time_limit=time_limit,
                    seed=seed,
                    avoid=avoid_by_room.get(rid, []) + skip_items,
                )
                if rr.status not in ("OPTIMAL", "FEASIBLE") or not set(
                    rr.unplaced
                ) <= set(old.unplaced):
                    continue
                candidate = Layout(
                    items=[i for i in layout.items if i.room != rid] + fixed + rr.items,
                    variant=variant,
                )
                trial = check_layout(plan, candidate)
                if any(i.level == "error" for i in trial) or len(trial) >= len(issues):
                    continue
                rr.notes.append("Критик нашёл вариант с лучшим проходом")
                results[index], layout, issues, old = rr, candidate, trial, rr
                if not any(i.id in {q.object_id for q in trial} for i in rr.items):
                    break
    # Последний шаг: пробуем освобождать пол только за счёт необязательных
    # комплектов. Сравнение локальное, обязательные и закреплённые не трогаем.
    for rr in results if critic_rounds else []:
        rid = rr.room_id
        reqs, cons, fixed = jobs[rid]
        protected = {c.subject for c in cons if c.rule in (Rule.require, Rule.keep)}
        protected.update(i.id for i in avoid_by_room.get(rid, []))

        def cost(furniture, fixed=fixed):
            local = check_layout(plan, Layout(items=fixed + furniture))
            return (sum(i.level == "error" for i in local), len(local))

        current = cost(rr.items)
        if current == (0, 0):
            continue
        while current != (0, 0):
            best, chosen = current, None
            for req in sorted(reqs, key=lambda x: x.weight):
                if req.required:
                    continue
                key = f"{rid}_{req.key}"
                group = [
                    i for i in rr.items if i.id == key or i.id.startswith(key + "_")
                ]
                if not group or any(
                    i.type in protected or i.id in protected for i in group
                ):
                    continue
                trial_items = [i for i in rr.items if i not in group]
                candidate = cost(trial_items)
                if candidate < best:
                    best, chosen = candidate, group
            if not chosen:
                break
            rr.notes.append("Ради прохода снят необязательный комплект " + chosen[0].id)
            rr.items = [i for i in rr.items if i not in chosen]
            layout.items = [i for i in layout.items if i not in chosen]
            current = best
    # Финальная попытка на более мелкой сетке в малых комнатах.
    # Не уменьшаем отступы. Сравниваем доступность и комплектность.
    if critic_rounds:
        for index, old in enumerate(results):
            rid = old.room_id
            reqs, _, fixed = jobs[rid]
            cons = _room_constraints(constraints, rid)

            def grade(rr, fixed=fixed):
                local = check_layout(plan, Layout(items=fixed + rr.items))
                return (
                    sum(i.level == "error" for i in local),
                    len(rr.unplaced),
                    sum(i.code == "no_passage" for i in local),
                    -len(rr.items),
                )

            best = grade(old)
            if not any(best[:3]):
                continue
            wet = plan.room(rid).type in WET_ROOMS
            grids = (20, 10, 25) if wet and room_area_m2(plan.room(rid)) < 12 else (25,)
            for j, g in enumerate(grids):
                rr = solve_room(
                    plan,
                    rid,
                    reqs,
                    cons,
                    fixed=fixed,
                    time_limit=time_limit,
                    seed=seed + j + 1,
                    avoid=avoid_by_room.get(rid),
                    grid=g,
                    compact=j != 1,
                )
                if rr.status not in ("OPTIMAL", "FEASIBLE") or not set(
                    rr.unplaced
                ) <= set(old.unplaced):
                    continue
                quality = grade(rr)
                if quality >= best or quality[2] > best[2]:
                    continue
                best = quality
                layout.items = (
                    [i for i in layout.items if i.room != rid] + fixed + rr.items
                )
                results[index] = old = rr
                rr.notes.append(f"Критик подобрал вариант с шагом {g} мм")
                if not any(best[:3]):
                    break
    if critic_rounds:
        from .access import repair

        for rr in results:
            rid = rr.room_id
            if plan.room(rid).type not in WET_ROOMS:
                continue
            reqs, _, fixed = jobs[rid]
            if not rr.unplaced and not check_layout(
                plan, Layout(items=fixed + rr.items)
            ):
                continue
            cons = _room_constraints(constraints, rid)
            # Сначала пробуем сохранить все предметы и исходный каталог.
            # Если не помещается обязательный прибор, допускаем отказ от
            # необязательного, не запрошенного пользователем, как у Критика выше.
            groups = [reqs]
            if rr.unplaced:
                groups.append(
                    [
                        q
                        for q in reqs
                        if q.required
                        or any(
                            c.rule == Rule.require and c.subject in q.alternatives
                            for c in cons
                        )
                    ]
                )
            for group in groups:
                for compact in (False, True):
                    trial = repair(
                        plan,
                        rid,
                        group,
                        rr,
                        fixed,
                        cons,
                        avoid_by_room.get(rid),
                        compact,
                    )
                    if trial:
                        break
                if trial:
                    removed = {i.id for i in rr.items} - {i.id for i in trial}
                    if removed:
                        rr.notes.append(
                            "Ради обязательного комплекта убраны "
                            + ", ".join(sorted(removed))
                        )
                    rr.notes.append(
                        "Проверен маршрут от двери после перебора положений у стен"
                    )
                    rr.items = trial
                    rr.status = "FEASIBLE"
                    rr.unplaced = []
                    layout.items = (
                        [i for i in layout.items if i.room != rid] + fixed + trial
                    )
                    break
    issues = check_layout(plan, layout)
    for rr in results:
        for key in rr.unplaced:
            issues.append(
                Issue(
                    code="not_placed",
                    level="warning",
                    object_id=rr.room_id,
                    message=f"В комнате {rr.room_id} не поместилось: {key}.",
                )
            )
    if previous and rooms is not None:
        layout.unplaced = {k: v for k, v in previous.unplaced.items() if k not in rooms}
    layout.unplaced.update({rr.room_id: rr.unplaced for rr in results if rr.unplaced})
    from ..agents.norms import review

    issues.extend(review(plan, layout, constraints))
    return LayoutResult(layout=layout, rooms=results, issues=issues)
