"""Предварительный контроль проекта. Планы этажей должны быть совмещены в мм."""

from shapely.geometry import Point
from shapely.ops import unary_union

from ..catalog import CATALOG, COMPACT_SIZES
from ..geometry.core import item_polygon, opening_polygon, room_polygon
from ..geometry.validate import Issue
from ..schemas import Layout, Plan, Rule
from ..schemas import RoomType as RT

WET = {RT.bathroom, RT.toilet}
RESIDENTIAL = {RT.living, RT.bedroom}
KITCHENS = {RT.kitchen, RT.kitchen_living}


def review(plan: Plan, layout: Layout, constraints=()) -> list[Issue]:
    from .standards import screen

    findings = screen(plan, layout)

    def flag(code, obj, message, level="warning"):
        findings.append(Issue(code=code, level=level, object_id=obj, message=message))

    for o in plan.openings:
        if o.kind in ("entrance", "door") and not o.swing:
            flag(
                "missing_swing",
                o.id,
                f"{o.id} — не задано открывание. Проверен только подход при расчёте.",
            )
    lower = [(r, room_polygon(r)) for r in plan.below_rooms if room_polygon(r).is_valid]
    if len(lower) != len(plan.below_rooms):
        flag(
            "invalid_below",
            None,
            "Некорректный контур нижнего этажа исключён из проверки.",
        )
    coverage = unary_union([p for r, p in lower if r.type != RT.other])
    if not lower:
        flag(
            "unknown_below",
            None,
            "Нет совмещённого плана снизу. Проверка СП 54.13330.2022, пп. 7.20–7.21 неполная.",
        )
    if any(w.structural == "unknown" for w in plan.walls):
        flag(
            "unknown_structure",
            None,
            "Несущая способность части стен неизвестна. Изменение проёмов требует обследования.",
        )
    if any(
        r.type in KITCHENS
        and not r.electric_stove
        and not r.burners
        and not any(
            f.kind == "gas" and room_polygon(r).distance(Point(f.at)) <= 300
            for f in plan.fixtures
        )
        for r in plan.rooms
    ):
        flag(
            "unknown_gas",
            None,
            "Газ на плане не обозначен. Тип плиты нужно подтвердить.",
        )

    def check_below(obj, shape, wet, washer=False):
        if lower and shape.difference(coverage).area > 1:
            flag(
                "partial_below",
                obj,
                f"{obj} частично вне размеченных зон нижнего этажа.",
            )
        for room, poly in lower:
            area = shape.intersection(poly).area
            if area <= 1:
                continue
            if room.type == RT.kitchen_living:
                flag(
                    "mixed_below",
                    obj,
                    f"{obj} над кухней-гостиной {room.id}. Уточните границы зон.",
                )
            elif room.type in RESIDENTIAL or (wet and room.type == RT.kitchen):
                clause = "7.20" if wet or washer else "7.21"
                flag(
                    "floor_conflict",
                    obj,
                    f"{obj} над «{room.display_name}» ({room.id}), пересечение {area / 1e6:.3f} м². Проверьте п. {clause} СП 54.13330.2022.",
                    "error",
                )

    for r in plan.rooms:
        poly = room_polygon(r)
        if r.type in WET | KITCHENS:
            if not any(
                f.kind == "vent"
                and poly.distance(Point(f.at)) <= 300
                and not f.inferred
                for f in plan.fixtures
            ):
                flag(
                    "verify_vent",
                    r.id,
                    f"{r.display_name} ({r.id}) — уточните расположение вентканала.",
                )
            if r.type != RT.kitchen_living:
                check_below(r.id, poly, r.type in WET)
            else:
                flag(
                    "mixed_zone",
                    r.id,
                    "В кухне-гостиной по этажам проверяется только проекция гарнитура.",
                )
            if r.type in KITCHENS and (
                r.burners
                or any(  # noqa: SIM102
                    f.kind == "gas" and poly.distance(Point(f.at)) <= 300
                    for f in plan.fixtures
                )
            ):
                if r.type == RT.kitchen_living or any(
                    o.kind == "passage"
                    and poly.intersects(opening_polygon(plan, o).buffer(80))
                    for o in plan.openings
                ):
                    flag(
                        "gas_open",
                        r.id,
                        "Газ и открытая кухня. Проверьте изоляцию и вентиляцию со специалистом.",
                    )
    from ..geometry.clearance import open_access, room_doors
    from ..solver.room import _blocked_geometry
    from shapely import affinity
    from shapely.geometry import box

    for rid in sorted({i.room for i in layout.items}):
        if not room_doors(plan, rid) and not open_access(plan, layout, rid):
            flag(
                "unknown_entry",
                rid,
                f"{rid} — доступ через соседнее помещение не подтверждён. Уточните проём и расстановку.",
            )
        poly = room_polygon(plan.room(rid))
        _, approach = _blocked_geometry(plan, rid, poly)
        for it in (i for i in layout.items if i.room == rid):
            if item_polygon(it).intersection(approach).area > 1000:
                flag("blocked_approach", it.id, f"{it.id} занимает часть зоны входа.")
    for it in layout.items:
        room = plan.room(it.room)
        if (it.w, it.d) in COMPACT_SIZES.get(it.type, ()):
            flag(
                "compact_size",
                it.id,
                f"{it.id} — компактная раковина {it.w:g} × {it.d:g} мм. Проверьте модель прибора и подключение.",
            )
        if room.type in WET and it.type in CATALOG and CATALOG[it.type].clear_front:
            depth = CATALOG[it.type].clear_front
            zone = affinity.translate(
                affinity.rotate(
                    box(-it.w / 2, it.d / 2, it.w / 2, it.d / 2 + depth),
                    it.rotation,
                    origin=(0, 0),
                ),
                it.x,
                it.y,
            )
            if zone.difference(room_polygon(room)).area > 1000 or any(
                zone.intersection(item_polygon(other)).area > 1000
                for other in layout.items
                if other.room == it.room and it.id != other.id
            ):
                flag(
                    "front_blocked",
                    it.id,
                    f"Перед {it.id} недостаточно свободного места для обслуживания ({depth} мм).",
                )
        poly = room_polygon(room)
        foot = item_polygon(it)
        spec = CATALOG.get(it.type)
        if it.type == "washer":
            check_below(it.id, foot, False, washer=True)
        if it.type == "kitchen_run" and room.type != RT.kitchen:
            check_below(it.id, foot, False)
        if spec and spec.plumbing:
            risers = [
                f
                for f in plan.fixtures
                if f.kind in ("water_riser", "sewer_riser")
                and poly.distance(Point(f.at)) <= 300
            ]
            if not any(not f.inferred for f in risers):
                flag(
                    "verify_riser",
                    it.id,
                    f"{it.id} — нет подтверждённого стояка рядом с помещением.",
                )
        for f in plan.fixtures:
            if (
                not f.inferred
                and foot.intersection(Point(f.at).buffer(180, cap_style=3)).area > 1
            ):
                flag(
                    "fixture_blocked",
                    it.id,
                    f"{it.id} перекрывает зону {f.id}.",
                    "error",
                )
    for c in constraints:
        if c.kind != "hard":
            continue
        hits = [
            i
            for i in layout.items
            if c.subject in (i.type, i.id) and c.room in (None, i.room)
        ]
        if (c.rule in (Rule.require, Rule.keep) and not hits) or (
            c.rule == Rule.exclude and hits
        ):
            flag(
                "rule_conflict",
                c.id,
                f"Не выполнено правило {c.id} ({c.rule.value}, {c.subject}).",
                "error",
            )
        if c.rule == Rule.min_clearance:
            for it in hits:
                mm = float(c.params.get("mm", 0))
                front = box(-it.w / 2, it.d / 2, it.w / 2, it.d / 2 + mm)
                zone = affinity.translate(
                    affinity.rotate(front, it.rotation, origin=(0, 0)), it.x, it.y
                )
                if zone.difference(room_polygon(plan.room(it.room))).area > 1 or any(
                    zone.intersection(item_polygon(other)).area > 1
                    for other in layout.items
                    if other.id != it.id
                ):
                    flag(
                        "clearance_conflict",
                        it.id,
                        f"Перед {it.id} не обеспечено {mm:.0f} мм.",
                        "error",
                    )
        if c.rule == Rule.near and c.target == "window":
            for it in hits:
                windows = [
                    o
                    for o in plan.openings
                    if o.kind == "window"
                    and room_polygon(plan.room(it.room))
                    .buffer(300)
                    .intersects(opening_polygon(plan, o))
                ]
                if not any(
                    abs(it.x - (o.a[0] + o.b[0]) / 2)
                    + abs(it.y - (o.a[1] + o.b[1]) / 2)
                    <= 1200
                    for o in windows
                ):
                    flag(
                        "window_conflict",
                        it.id,
                        f"{it.id} нельзя поставить у окна в этой комнате.",
                        "error",
                    )
    return findings
