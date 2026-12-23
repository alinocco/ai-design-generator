"""Декоратор: наполняет готовую расстановку тем, что делает квартиру жилой.

Солвер ставит «большую» мебель с зонами обслуживания и проходами. Декоратор работает после
него и ничего не двигает: добавляет предметы, которые зависят от уже стоящих, — только туда,
где свободно (внутри комнаты, не на мебели и не в створке двери):

- у обеденного стола — стулья по длинным сторонам и с торцов, над ним — подвесной светильник;
- у барной стойки — барные стулья, у рабочего стола — офисное кресло;
- перед диваном — журнальный столик на ковре, у торца — торшер, над спинкой — картина;
- у кровати — ковёр, над изголовьем — картина;
- на окнах жилых комнат — шторы; над тумбой ТВ — телевизор на стене;
- в свободном углу гостиной и спальни — растение; в прихожей — зеркало, в санузле — полотенцесушитель;
- в каждой комнате — потолочный светильник.

Результат — список словарей в формате просмотрщика 3D (`render/viewer.py`): тип из библиотеки
моделей, центр, размеры (мм), поворот по часовой стрелке и свойства. В расстановку (Layout)
декор не записывается: он полностью выводится из плана и мебели, поэтому всегда согласован
с текущей версией и не мешает Критику.
"""

from __future__ import annotations

import math

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from ..schemas import OpeningKind, Plan, RoomType
from ..schemas.layout import Item, Layout
from .core import door_swing, item_polygon, opening_polygon, room_polygon

LIVING = {RoomType.living, RoomType.kitchen_living}
SLEEP = {RoomType.bedroom}
CURTAINS = LIVING | SLEEP | {RoomType.kitchen}
# направление «лицом к» → поворот (лицевая сторона предмета смотрит в +y при повороте 0)
ROT_BY_DIR = {(0, 1): 0, (-1, 0): 90, (0, -1): 180, (1, 0): 270}


def world(it: Item, u: float, v: float) -> tuple[float, float]:
    """Точка в системе предмета (u вдоль, v вглубь от спинки) → план."""
    q = affinity.rotate(Point(u, v), it.rotation, origin=(it.w / 2, it.d / 2))
    return q.x + it.x - it.w / 2, q.y + it.y - it.d / 2


def front_dir(rot: int) -> tuple[int, int]:
    return {0: (0, 1), 90: (-1, 0), 180: (0, -1), 270: (1, 0)}[rot]


def rect(cx: float, cy: float, w: float, d: float, rot: int) -> Polygon:
    fw, fd = (w, d) if rot in (0, 180) else (d, w)
    return box(cx - fw / 2, cy - fd / 2, cx + fw / 2, cy + fd / 2)


def _dir_to_rot(dx: float, dy: float) -> int:
    best = max(ROT_BY_DIR, key=lambda k: k[0] * dx + k[1] * dy)
    return ROT_BY_DIR[best]


class _Room:
    def __init__(self, plan: Plan, room, items: list[Item], swings):
        self.room = room
        self.poly = room_polygon(room)
        self.items = [i for i in items if i.room == room.id]
        self.taken = [item_polygon(i) for i in self.items] + [s for s in swings if s.intersects(self.poly)]

    def free(self, poly: Polygon, ignore=()) -> bool:
        if not self.poly.buffer(10).contains(poly):
            return False
        return not any(t.intersects(poly) and t.intersection(poly).area > 1 for t in self.taken
                       if not any(t.equals(g) for g in ignore))

    def take(self, poly: Polygon):
        self.taken.append(poly)


def _item(t: str, cx, cy, w, d, rot, room, color=None, **props) -> dict:
    out = {"type": t, "cx": round(cx), "cy": round(cy), "w": round(w), "d": round(d), "rot": rot, "room": room}
    if color:
        out["color"] = color
    out.update(props)
    return out


def _chairs(R: _Room, it: Item, out: list):
    """Стулья по длинным сторонам стола (по одному на 600 мм) и с торцов."""
    tp = item_polygon(it)
    x0, y0, x1, y1 = tp.bounds
    cw, cd, gap = 450, 480, 140
    long_x = (x1 - x0) >= (y1 - y0)
    sides = []
    L = (x1 - x0) if long_x else (y1 - y0)
    n = max(1, int(L // 600))
    for k in range(n):
        t = (k + 0.5) / n
        if long_x:
            x = x0 + t * (x1 - x0)
            sides += [((x, y0 - gap - cd / 2 + 120), (0, 1)), ((x, y1 + gap + cd / 2 - 120), (0, -1))]
        else:
            y = y0 + t * (y1 - y0)
            sides += [((x0 - gap - cd / 2 + 120, y), (1, 0)), ((x1 + gap + cd / 2 - 120, y), (-1, 0))]
    if long_x:
        sides += [((x0 - gap - cd / 2 + 120, (y0 + y1) / 2), (1, 0)), ((x1 + gap + cd / 2 - 120, (y0 + y1) / 2), (-1, 0))]
    else:
        sides += [(((x0 + x1) / 2, y0 - gap - cd / 2 + 120), (0, 1)), (((x0 + x1) / 2, y1 + gap + cd / 2 - 120), (0, -1))]
    for (cx, cy), dvec in sides:
        rot = _dir_to_rot(*dvec)
        poly = rect(cx, cy, cw, cd, rot)
        # стул задвинут под стол на 120 мм — со столом пересекается, с остальным нет
        if R.free(poly.difference(tp)) and R.poly.contains(poly):
            out.append(_item("chair", cx, cy, cw, cd, rot, R.room.id, "#9fb3a0"))
            R.take(poly.difference(tp))


def _wall_item(R: _Room, it: Item, t: str, w: float, d: float, color=None, **props) -> dict:
    """Предмет на стене за спинкой it (картина над диваном, ТВ над тумбой)."""
    cx, cy = world(it, it.w / 2, d / 2)
    return _item(t, cx, cy, w, d, it.rotation, R.room.id, color, **props)


def _corner_plant(R: _Room, out: list):
    poly = R.poly
    coords = list(poly.exterior.coords)[:-1]
    cands = []
    for i, (x, y) in enumerate(coords):
        px, py = coords[i - 1]
        nx_, ny_ = coords[(i + 1) % len(coords)]
        # выпуклый угол комнаты (внутренний для помещения): ставим растение внутрь на 350 мм
        a = (px - x, py - y)
        b = (nx_ - x, ny_ - y)
        la, lb = math.hypot(*a), math.hypot(*b)
        if la < 600 or lb < 600:
            continue
        c = (x + a[0] / la * 350 + b[0] / lb * 350, y + a[1] / la * 350 + b[1] / lb * 350)
        if poly.contains(Point(c)):
            cands.append(c)
    for c in cands:
        p = Point(c).buffer(260)
        if R.free(p):
            out.append(_item("plant", c[0], c[1], 520, 520, 0, R.room.id, "#a9c39b"))
            R.take(p)
            return


def decorate(plan: Plan, layout: Layout) -> list[dict]:
    """Декор для всей квартиры (см. описание модуля)."""
    swings = [s for op in plan.openings if (s := door_swing(plan, op)) is not None]
    out: list[dict] = []
    rooms = {r.id: _Room(plan, r, layout.items, swings) for r in plan.rooms}
    for R in rooms.values():
        t = R.room.type
        for it in R.items:
            if it.type == "dining_table":
                _chairs(R, it, out)
                out.append(_item("pendant", it.x, it.y, 400, 400, 0, R.room.id, h=1900))
            elif it.type == "bar_counter":
                fx, fy = front_dir(it.rotation)
                for k in (0.25, 0.75) if max(it.w, it.d) > 1000 else (0.5,):
                    for sgn in (1, -1):  # с любой свободной стороны стойки
                        cx, cy = world(it, it.w * k, it.d / 2 + sgn * (it.d / 2 + 260))
                        p = Point(cx, cy).buffer(210)
                        if R.free(p):
                            out.append(_item("barstool", cx, cy, 420, 420, 0, R.room.id, "#6b5d4c"))
                            R.take(p)
                            break
            elif it.type == "desk":
                cx, cy = world(it, it.w / 2, it.d + 250)
                rot = (it.rotation + 180) % 360  # кресло лицом к столу
                p = rect(cx, cy, 620, 620, rot)
                if R.free(p):
                    out.append(_item("officechair", cx, cy, 620, 620, rot, R.room.id, "#4a4f55"))
                    R.take(p)
            elif it.type == "sofa":
                # журнальный столик в 400 мм перед диваном, под ним и диваном — ковёр
                tw, td = min(1200, it.w * 0.55), 600
                cx, cy = world(it, it.w / 2, it.d + 400 + td / 2)
                tp = rect(cx, cy, tw, td, it.rotation)
                if R.free(tp):
                    out.append(_item("coffeetable", cx, cy, tw, td, it.rotation, R.room.id, "#e8dccb"))
                    R.take(tp)
                rw, rd = it.w + 400, 400 + td + 700
                rx, ry = world(it, it.w / 2, it.d - 250 + rd / 2)
                rp = rect(rx, ry, rw, rd, it.rotation)
                if R.poly.contains(rp):
                    out.insert(0, _item("rug", rx, ry, rw, rd, it.rotation, R.room.id, "#d9cbb8"))
                for u in (-260, it.w + 260):  # торшер у торца дивана
                    cx, cy = world(it, u, it.d / 2)
                    p = Point(cx, cy).buffer(230)
                    if R.free(p):
                        out.append(_item("floorlamp", cx, cy, 450, 450, 0, R.room.id, "#3d3a34"))
                        R.take(p)
                        break
                out.append(_wall_item(R, it, "art", min(1200, it.w * 0.5), 40, None, ht=800, y0=1150,
                                      frame="#2b2724", c2="#b7c4b0"))
            elif it.type == "tv_stand":
                out.append(_wall_item(R, it, "tv", min(0.9 * it.w, 1450), 80, "#1d1d1f"))
            elif it.type in ("bed_double", "bed_single"):
                rw, rd = it.w + 1000, it.d * 0.7
                rx, ry = world(it, it.w / 2, it.d * 0.62)
                rp = rect(rx, ry, rw, rd, it.rotation)
                if R.poly.contains(rp):
                    out.insert(0, _item("rug", rx, ry, rw, rd, it.rotation, R.room.id, "#e2d6c6"))
                out.append(_wall_item(R, it, "art", min(1100, it.w * 0.7), 40, None, ht=700, y0=1250,
                                      frame="#d8c3a5", c2="#c9d6df"))
        if t in LIVING | SLEEP:
            _corner_plant(R, out)
        if t == RoomType.hall:
            _hall_mirror(plan, R, out)
        if t in (RoomType.bathroom, RoomType.toilet):
            _towel_rail(plan, R, out)
        # потолочный светильник в каждой комнате от 2 м²
        if R.poly.area > 2e6:
            c = R.poly.representative_point() if not R.poly.contains(R.poly.centroid) else R.poly.centroid
            out.append(_item("ceiling", c.x, c.y, 500, 500, 0, R.room.id))
    for o in plan.openings:
        if o.kind != OpeningKind.window:
            continue
        _curtain(plan, rooms, o, out)
    return out


def _inward(plan: Plan, R: _Room, a, b):
    L = math.dist(a, b)
    nx_, ny_ = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    if not R.poly.contains(Point(mid[0] + nx_ * 400, mid[1] + ny_ * 400)):
        nx_, ny_ = -nx_, -ny_
    return nx_, ny_, mid


def _curtain(plan: Plan, rooms: dict, o, out: list):
    op = opening_polygon(plan, o)
    host = next((R for R in rooms.values() if R.room.type in CURTAINS and R.poly.buffer(300).intersects(op)), None)
    if host is None:
        return
    nx_, ny_, mid = _inward(plan, host, o.a, o.b)
    L = math.dist(o.a, o.b)
    # штора — в комнате у стены: от оси проёма на половину толщины стены и ещё 80 мм
    half = op.area / L / 2 if L else 100
    cx, cy = mid[0] + nx_ * (half + 80), mid[1] + ny_ * (half + 80)
    rot = _dir_to_rot(nx_, ny_)
    out.append(_item("curtain", cx, cy, L + 400, 150, rot, host.room.id, "#e9e2d6", sheer=True, open=0.18))


def _free_wall_spot(R: _Room, length: float, depth: float, avoid_windows: list):
    """Свободный участок стены комнаты под настенный предмет."""
    coords = list(R.poly.exterior.coords)
    for i in range(len(coords) - 1):
        a, b = coords[i], coords[i + 1]
        seg = math.dist(a, b)
        if seg < length + 200:
            continue
        nx_, ny_, mid = _inward(None, R, a, b)
        cx, cy = mid[0] + nx_ * depth / 2, mid[1] + ny_ * depth / 2
        rot = _dir_to_rot(nx_, ny_)
        p = rect(cx, cy, length, depth + 150, rot)
        line = LineString([a, b])
        if any(w.distance(line) < 50 and w.intersects(line.buffer(200)) for w in avoid_windows):
            continue
        if R.free(p):
            return cx, cy, rot
    return None


def _hall_mirror(plan: Plan, R: _Room, out: list):
    spot = _free_wall_spot(R, 600, 30, [])
    if spot:
        out.append(_item("mirror", spot[0], spot[1], 600, 30, spot[2], R.room.id, ht=1400, y0=500))


def _towel_rail(plan: Plan, R: _Room, out: list):
    spot = _free_wall_spot(R, 500, 80, [])
    if spot:
        out.append(_item("towelrail", spot[0], spot[1], 500, 80, spot[2], R.room.id, "#c7ccd1", ht=1000, y0=600))


def taken_area(items: list[dict]) -> float:
    """Для отладки: суммарная площадь напольного декора, м²."""
    return unary_union([rect(i["cx"], i["cy"], i["w"], i["d"], i["rot"]) for i in items
                        if i["type"] not in ("rug", "art", "tv", "curtain", "pendant", "ceiling", "mirror", "towelrail")]).area / 1e6
