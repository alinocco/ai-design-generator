"""One assessment for Studio and exported checks. Unverified is a separate outcome."""

from ..geometry.clearance import WET_PASSAGE_MM, WET_ROOMS, check_layout, room_doors
from ..geometry.core import room_area_m2
from ..geometry.validate import Issue, validate_plan
from .norms import review

CONFLICT = {
    "no_passage",
    "not_placed",
    "gas_location",
    "gas_volume",
    "area_min",
    "light_ratio",
    "low_ceiling",
    "narrow_corridor",
    "gas_open",
    "area_mismatch",
    "room_into_walls",
    "front_blocked",
    "stove_conflict",
    "blocked_approach",
    "insufficient_beds",
    "wall_collision",
    "riser_distance",
}
UNKNOWN = {
    "unknown_below",
    "partial_below",
    "mixed_below",
    "unknown_structure",
    "unknown_gas",
    "verify_vent",
    "verify_riser",
    "no_riser",
    "missing_swing",
    "door_no_swing",
    "daylight_unknown",
    "light_area_unknown",
    "gas_volume_unknown",
    "gas_air",
    "mixed_zone",
    "zone_area",
    "height_unknown",
    "unknown_entry",
    "climate_unknown",
    "corridor_irregular",
    "no_entrance",
    "sleepers_unknown",
    "invalid_below",
    "missing_layout",
}
TIPS = {
    "no_passage": "Проверьте положение двери, переставьте предмет или снимите необязательную мебель.",
    "not_placed": "Проверьте размеры и назначение комнаты, попробуйте другой комплект.",
    "area_min": "Сверьте контур и число спальных мест с обмером.",
    "floor_conflict": "Проверьте совмещение этажей. Требуется отдельное решение по размещению зоны.",
    "room_into_walls": "Исправьте границы комнаты в исходном плане.",
    "unknown_below": "Загрузите совмещённую разметку нижнего этажа в миллиметрах.",
    "unknown_entry": "Разметьте проём или уточните общую открытую границу.",
    "light_area_unknown": "Введите суммарную площадь световых проёмов в параметрах проекта.",
    "height_unknown": "Введите высоту от чистого пола до потолка.",
    "missing_swing": "Укажите петлю и сторону открывания в поле swing.",
    "gas_volume_unknown": "Подтвердите границы кухни, высоту потолка и параметры плиты.",
    "blocked_approach": "Освободите прямоугольник перед дверью.",
    "front_blocked": "Освободите зону перед прибором.",
}


def category(issue):
    if issue.level == "error" or issue.code in CONFLICT:
        return "Конфликт"
    return "Нет данных" if issue.code in UNKNOWN else "Проверить вручную"


def inspect_state(state):
    p = state.plan
    issues = validate_plan(p)
    if any(i.code == "room_invalid" for i in issues):
        return issues
    if state.layout is None:
        return issues + [
            Issue(
                code="missing_layout",
                level="warning",
                message="Расстановка не рассчитана.",
            )
        ]
    layout = state.layout
    issues.extend(check_layout(p, layout))
    issues.extend(review(p, layout, state.constraints))
    for rid, keys in layout.unplaced.items():
        issues.append(
            Issue(
                level="warning",
                code="not_placed",
                object_id=rid,
                message=f"{rid} — не поместились обязательные предметы: {', '.join(keys)}.",
            )
        )
    seen = set()
    unique = []
    for i in issues:
        key = (
            (i.object_id, "swing")
            if i.code in ("door_no_swing", "missing_swing")
            else (i.object_id, i.code, i.message)
        )
        if key not in seen:
            unique.append(i)
            seen.add(key)
    return unique


def report_for(state, issues=None):
    if issues is None:
        issues = inspect_state(state)
    rooms = []
    for r in state.plan.rooms:
        items = (
            [i for i in state.layout.items if i.room == r.id] if state.layout else []
        )
        ids = {i.id for i in items}
        doors = room_doors(state.plan, r.id)
        blocked = [
            i.object_id for i in issues if i.code == "no_passage" and i.object_id in ids
        ]
        status = (
            "Нет предметов"
            if not items
            else "Не проверено"
            if not doors
            and any(i.code == "unknown_entry" and i.object_id == r.id for i in issues)
            else "Через соседнее помещение"
            if not doors
            else "Нет прохода"
            if blocked
            else "Доступны"
        )
        rooms.append(
            {
                "Комната": f"{r.display_name} · {r.id}",
                "м²": round(room_area_m2(r), 2),
                "Порог, мм": int(
                    WET_PASSAGE_MM if r.type in WET_ROOMS else state.plan.passage_mm
                ),
                "Предметов": len(items),
                "Подход от двери": status,
                "Проблемные объекты": ", ".join(blocked),
            }
        )
    return {
        "project": state.project_id,
        "version": state.version,
        "draft": any(category(i) == "Конфликт" for i in issues),
        "incomplete": any(category(i) == "Нет данных" for i in issues),
        "scope": "Учебная проверка одной квартиры. Не является разрешением на перепланировку.",
        "counts": {
            k: sum(category(i) == k for i in issues)
            for k in ("Конфликт", "Нет данных", "Проверить вручную")
        },
        "rooms": rooms,
        "issues": [
            dict(
                i.model_dump(), category=category(i), action=TIPS.get(i.code, i.message)
            )
            for i in issues
        ],
    }
