"""Зонировщик: делит открытую кухню-гостиную на кухонную, обеденную и гостиную зоны.

Солвер расставляет мебель внутри комнаты, но не знает, где в ней «кухня», а где «гостиная»,
поэтому ТВ оказывался вплотную к гарнитуру, а диван — в ряд с холодильником. Зонировщик
отдаёт солверу полосы вдоль одной оси комнаты:

    кухня  [край у кухонного якоря … граница]
    обеденная зона  [граница ± 1,2 м]
    гостиная  [граница … дальний край]

Кухонный якорь — вентканал (найден по плите или задан в плане); если его нет — стояк или стена
у санузла (там вода и канализация); если нет и этого — конец комнаты дальше от окон
(у окон удобнее сидеть). Ось — длинная сторона комнаты: кухня в одном конце, гостиная в другом.
Если якорь посередине длинной стороны, а комната достаточно глубокая, делим поперёк.

Зоны — мягкие правила: солвер платит штраф за предмет вне своей зоны (`solver/room.py`).
"""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import Point, box

from ..schemas import FixtureKind, OpeningKind, Plan, Room, RoomType
from .core import opening_polygon, room_polygon

KITCHEN_DEPTH = (3300, 4500)  # гарнитур 2,4–3,6 м с холодильником вдоль оси  # глубина кухонной зоны вдоль оси, мм
LIVING_MIN = 3200  # гостиной нужно место под диван и ТВ напротив (1,8 м + мебель + отступ)
DINING_HALF = 1200

# какой предмет в какой зоне
ZONE_OF = {
    "kitchen_run": "kitchen",
    "fridge": "kitchen",
    "kitchen_corner": "kitchen",
    "kitchen_island": "kitchen",
    "bar_counter": "dining",
    "dining_table": "dining",
    "sofa": "living",
    "tv_stand": "living",
    "armchair": "living",
}


@dataclass
class Zone:
    kind: str  # kitchen | dining | living
    axis: str  # x | y
    lo: float  # мм по оси
    hi: float
    room: str

    def polygon(self, plan: Plan):
        r = room_polygon(plan.room(self.room))
        x0, y0, x1, y1 = r.bounds
        b = box(self.lo, y0, self.hi, y1) if self.axis == "x" else box(x0, self.lo, x1, self.hi)
        return r.intersection(b)


def _anchor(plan: Plan, room: Room):
    poly = room_polygon(room)
    near = poly.buffer(300)
    for f in plan.fixtures:
        if f.kind == FixtureKind.vent and near.contains(Point(f.at)):
            return Point(f.at), "вентканал"
    for f in plan.fixtures:
        if f.kind in (FixtureKind.water_riser, FixtureKind.sewer_riser) and near.contains(Point(f.at)):
            return Point(f.at), "стояк"
    wet = [room_polygon(r) for r in plan.rooms
           if r.id != room.id and r.type in (RoomType.bathroom, RoomType.toilet)]
    touching = [w for w in wet if w.distance(poly) < 400]
    if touching:
        shared = poly.exterior.intersection(touching[0].buffer(400))
        if not shared.is_empty:
            return shared.centroid, "стена у санузла"
    wins = [opening_polygon(plan, o) for o in plan.openings if o.kind == OpeningKind.window]
    wins = [w for w in wins if w.distance(poly) < 400]
    if wins:
        far = max(poly.exterior.coords, key=lambda c: min(w.distance(Point(c)) for w in wins))
        return Point(far), "дальше от окон"
    return None, ""


def room_zones(plan: Plan, room: Room) -> tuple[list[Zone], str]:
    """Зоны кухни-гостиной и пояснение, откуда взята кухня. Для других типов — пусто."""
    if room.type != RoomType.kitchen_living:
        return [], ""
    poly = room_polygon(room)
    anchor, why = _anchor(plan, room)
    if anchor is None:
        return [], ""
    x0, y0, x1, y1 = poly.bounds
    w, h = x1 - x0, y1 - y0
    axes = ["x", "y"] if w >= h else ["y", "x"]
    for axis in axes:
        lo, hi = (x0, x1) if axis == "x" else (y0, y1)
        pos = anchor.x if axis == "x" else anchor.y
        extent = hi - lo
        t = (pos - lo) / extent
        if axis == axes[0] and 0.4 < t < 0.6:
            continue  # якорь посередине длинной стороны: пробуем делить поперёк
        depth = min(max(0.45 * extent, KITCHEN_DEPTH[0]), KITCHEN_DEPTH[1])
        if extent - depth < LIVING_MIN:
            continue
        if t <= 0.5:
            split = lo + depth
            kitchen, living = (lo, split), (split, hi)
        else:
            split = hi - depth
            kitchen, living = (split, hi), (lo, split)
        return [
            Zone("kitchen", axis, *kitchen, room.id),
            Zone("dining", axis, split - DINING_HALF, split + DINING_HALF, room.id),
            Zone("living", axis, *living, room.id),
        ], why
    # якорь посередине длинной стороны, а поперёк гостиная не помещается: кухня вокруг якоря,
    # гостиная — в большей из оставшихся частей (меньшая часть обычно прихожая или проход)
    axis = axes[0]
    lo, hi = (x0, x1) if axis == "x" else (y0, y1)
    pos = anchor.x if axis == "x" else anchor.y
    depth = KITCHEN_DEPTH[0]
    k0, k1 = max(lo, pos - depth / 2), min(hi, pos + depth / 2)
    if hi - k1 >= k0 - lo and hi - k1 >= LIVING_MIN:
        split, living = k1, (k1, hi)
    elif k0 - lo >= LIVING_MIN:
        split, living = k0, (lo, k0)
    else:
        return [], ""
    return [
        Zone("kitchen", axis, k0, k1, room.id),
        Zone("dining", axis, split - DINING_HALF, split + DINING_HALF, room.id),
        Zone("living", axis, *living, room.id),
    ], why
