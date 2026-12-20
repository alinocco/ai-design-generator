"""Screening for an ordinary single-level flat, without sloped ceilings."""

from shapely.geometry import Point

from ..geometry.core import opening_polygon, room_area_m2, room_polygon
from ..geometry.validate import Issue
from ..schemas import RoomType as RT

SP = "СП 54.13330.2022"
GAS = "СП 402.1325800.2018"


def screen(plan, layout):
    issues = []
    if not plan.ceiling_mm:
        issues.append(
            Issue(
                code="height_unknown",
                level="warning",
                message=f"Высота помещений не задана. {SP}, п. 5.12.",
            )
        )
    elif plan.climate == "unknown" and 2500 <= plan.ceiling_mm < 2700:
        issues.append(
            Issue(
                code="climate_unknown",
                level="warning",
                message=f"Уточните климатический подрайон для порога 2500 или 2700 мм. {SP}, п. 5.12.",
            )
        )
    count = sum(
        r.type in (RT.bedroom, RT.living, RT.kitchen_living) for r in plan.rooms
    )
    for r in plan.rooms:
        poly = room_polygon(r)
        area = room_area_m2(r)

        def warn(code, message, r=r):
            issues.append(
                Issue(
                    level="warning",
                    code=code,
                    object_id=r.id,
                    message=f"{r.display_name} ({r.id}) · {message}",
                )
            )

        if r.type in (RT.corridor, RT.hall):
            if plan.ceiling_mm and plan.ceiling_mm < 2100:
                warn(
                    "low_ceiling",
                    f"Высота {plan.ceiling_mm} мм ниже 2100 мм. {SP}, п. 5.12.",
                )
            bounds = poly.minimum_rotated_rectangle
            if (
                bounds.geom_type == "Polygon"
                and abs(bounds.area - poly.area) < 0.01 * poly.area
            ):
                width = min(
                    Point(a).distance(Point(b))
                    for a, b in zip(
                        bounds.exterior.coords, list(bounds.exterior.coords)[1:]
                    )
                )
                if width < plan.passage_mm:
                    warn(
                        "narrow_corridor",
                        f"Поперечник около {width:.0f} мм при проектном пороге {plan.passage_mm} мм. Проверьте узкое место.",
                    )
            else:
                warn(
                    "corridor_irregular",
                    "Сложный контур. Проверьте ширину в сужениях вручную.",
                )
        if r.type not in (RT.living, RT.bedroom, RT.kitchen, RT.kitchen_living):
            continue
        if r.type == RT.bedroom:
            if not r.sleepers:
                warn(
                    "sleepers_unknown",
                    "Проверьте число спальных мест. Оценка площади сделана по типу кровати.",
                )
            elif (
                layout.items
                and sum(
                    {"bed_single": 1, "bed_double": 2}.get(i.type, 0)
                    for i in layout.items
                    if i.room == r.id
                )
                < r.sleepers
            ):
                warn(
                    "insufficient_beds",
                    f"Недостаточно мест для сна. Задано {r.sleepers}.",
                )
        beds = r.sleepers or (
            2
            if any(i.type == "bed_double" and i.room == r.id for i in layout.items)
            else 1
        )
        minimum = {
            RT.living: 14 if count == 1 else 16,
            RT.bedroom: 10 if beds == 2 else 8,
            RT.kitchen: 5 if count == 1 else 8,
        }.get(r.type)
        if minimum and area + 1e-6 < minimum:
            warn(
                "area_min",
                f"{area:.2f} м² при ориентире {minimum} м². Уточните назначение и расчётное число жильцов. {SP}, п. 5.11.",
            )
        if r.type == RT.kitchen_living:
            warn(
                "zone_area",
                "Границы общей комнаты и кухни не разделены. Проверьте площади отдельно по п. 5.11 "
                + SP
                + ".",
            )
        wins = [
            o
            for o in plan.openings
            if o.kind == "window"
            and poly.intersects(opening_polygon(plan, o).buffer(80))
        ]
        if not wins:
            warn(
                "daylight_unknown",
                f"Не отмечено окно. Проверьте разметку и естественное освещение. {SP}, п. 7.12.",
            )
        elif r.type != RT.kitchen_living:
            if r.light_area_m2 is None:
                warn(
                    "light_area_unknown",
                    f"Задайте суммарную площадь световых проёмов для проверки по п. 7.13 {SP}.",
                )
            elif not area / 8 <= r.light_area_m2 <= area / 5.5:
                warn(
                    "light_ratio",
                    f"Световые проёмы {r.light_area_m2:g} м² вне диапазона {area / 8:.2f}–{area / 5.5:.2f} м². Требуется светотехническая проверка. {SP}, п. 7.13.",
                )
        limit_h = 2700 if plan.climate == "cold" else 2500
        if plan.ceiling_mm and plan.ceiling_mm < limit_h:
            warn(
                "low_ceiling",
                f"Высота {plan.ceiling_mm} мм ниже {limit_h} мм. Сверьте климатический подрайон. {SP}, п. 5.12.",
            )
        gas_mark = any(
            f.kind == "gas" and poly.distance(Point(f.at)) <= 300 for f in plan.fixtures
        )
        if r.electric_stove and (gas_mark or r.burners):
            warn(
                "stove_conflict",
                "Указана электрическая плита, но также есть сведения о газе. Сверьте исходные данные.",
            )
        if not gas_mark and not r.burners:
            continue
        if r.type != RT.kitchen:
            warn(
                "gas_location",
                f"Уточните изоляцию и назначение помещения с газом. {GAS}, п. 5.16.",
            )
        if not wins or r.air_inlet is not True:
            warn("gas_air", f"Проверьте окно, проветривание и вытяжку. {GAS}, п. 5.1.")
        if not r.burners or not plan.ceiling_mm or r.type != RT.kitchen:
            warn(
                "gas_volume_unknown",
                f"Нужны число горелок, высота и границы отдельной кухни. {GAS}, п. 5.1.",
            )
        else:
            volume = area * plan.ceiling_mm / 1000
            limit = {2: 8, 3: 12, 4: 15}[r.burners]
            if volume < limit or plan.ceiling_mm < 2200:
                warn(
                    "gas_volume",
                    f"Объём {volume:.1f} м³, высота {plan.ceiling_mm} мм. Сравните с {limit} м³ и 2200 мм для плиты на {r.burners} горелки. {GAS}, п. 5.1.",
                )
    return issues
