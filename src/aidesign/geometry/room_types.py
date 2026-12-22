"""Тип помещения по геометрии — пока нет VLM.

Правила грубые, но дают расстановке осмысленную программу комнаты:
- без окна и у входной двери → прихожая;
- без окна, до 2,5 м² → кладовая/туалет (кладовая, если есть санузел крупнее);
- без окна, до 9 м² → санузел; без окна и больше → коридор, если помещение узкое (уже 1,6 м)
  или вытянутое (длина больше 2,6 ширины), иначе спальня: широкая квадратная «тёмная» комната —
  это почти всегда жилая, у которой окно не распознано (уверенность ниже, 0.3);
- кухня уже известна (две подписи-зоны в одном помещении → кухня-гостиная): остальные
  комнаты с окном — спальни (при отдельной кухне самая большая — гостиная);
- с окном: самое большое → гостиная (кухня-гостиная, если отдельной кухни не нашлось),
  самое маленькое из 5–13 м² при трёх и более комнатах с окном → кухня, остальные → спальни;
- с окном, но меньше 7 м² → лоджия (если узкая) или «другое»: жилой такая комната не бывает.

Уверенность ставим 0.4: пользователь видит тип на экране подтверждения и исправляет.
"""

from __future__ import annotations

from ..schemas import OpeningKind, Plan, RoomType
from .core import opening_polygon, room_area_m2, room_polygon


def _narrow(poly) -> bool:
    rect = poly.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    sides = sorted({round(((xs[i + 1] - xs[i]) ** 2 + (ys[i + 1] - ys[i]) ** 2) ** 0.5) for i in range(4)})
    short, long_ = sides[0], sides[-1]
    # уже 1,6 м: в помещении нет точки дальше 0,8 м от стен. Так узнаётся и Г-образный
    # коридор, у которого описанная рамка почти квадратная
    return poly.buffer(-800).is_empty or long_ > 2.6 * max(short, 1)


def infer_room_types(plan: Plan, only_unknown: bool = True) -> Plan:
    polys = {r.id: room_polygon(r) for r in plan.rooms}
    windows = [opening_polygon(plan, o).buffer(80) for o in plan.openings if o.kind == OpeningKind.window]
    entrance = [opening_polygon(plan, o).buffer(80) for o in plan.openings if o.kind == OpeningKind.entrance]
    targets = [r for r in plan.rooms if not only_unknown or r.type == RoomType.other]
    if not targets:
        return plan

    def has(rid, zones):
        return any(polys[rid].intersects(z) for z in zones)

    lit = sorted([r for r in targets if has(r.id, windows)], key=room_area_m2)
    # жилая комната меньше 7 м² не бывает (спальня по нормам от 8): светлый узкий кусок —
    # лоджия, остальное — обрывок помещения, тип оставляем на подтверждение пользователю
    for r in [x for x in lit if room_area_m2(x) < 7]:
        r.type = RoomType.balcony if _narrow(polys[r.id]) else RoomType.other
        r.confidence = min(r.confidence, 0.3)
        lit.remove(r)
    dark = [r for r in targets if not has(r.id, windows)]

    for r in dark:
        a = room_area_m2(r)
        if has(r.id, entrance):
            r.type = RoomType.hall
        elif a <= 2.5:
            r.type = RoomType.storage if any(room_area_m2(x) > 2.5 and x in dark for x in dark) else RoomType.toilet
        elif a <= 9:
            r.type = RoomType.bathroom
        elif _narrow(polys[r.id]):
            r.type = RoomType.corridor
        else:
            r.type = RoomType.bedroom
            r.confidence = min(r.confidence, 0.3)
        r.confidence = min(r.confidence, 0.4)

    # кухня уже известна (например, по зонам открытой планировки): остальные светлые — жилые
    known = {r.type for r in plan.rooms if r not in targets}
    if RoomType.kitchen_living in known or RoomType.kitchen in known:
        for r in lit:
            r.type = RoomType.living if (RoomType.kitchen in known and r is lit[-1]
                                         and len(lit) >= 2) else RoomType.bedroom
            r.confidence = min(r.confidence, 0.4)
        return plan

    kitchen = None
    if len(lit) >= 3:
        kitchen = next((r for r in lit if 5 <= room_area_m2(r) <= 13), None)
    for r in lit:
        if r is lit[-1]:
            r.type = RoomType.living if kitchen else RoomType.kitchen_living
        elif r is kitchen:
            r.type = RoomType.kitchen
        else:
            r.type = RoomType.bedroom
        r.confidence = min(r.confidence, 0.4)
    return plan
