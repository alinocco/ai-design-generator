"""Расстановка мебели в одной комнате: модель CP-SAT (OR-Tools).

Модель:
- комната и всё, куда ставить нельзя (зоны открывания дверей, подходы к проёмам,
  стояки), растрируются на сетку с шагом `grid` мм; запрещённые клетки — неподвижные
  прямоугольники в ограничении NoOverlap2D;
- каждый вариант предмета (тип × размер × поворот) — опциональный прямоугольник
  «предмет + зона обслуживания»; из вариантов одного запроса выбирается не больше одного;
- «спинкой к стене» — дизъюнкция по подходящим отрезкам границы комнаты;
- сантехника — жёстко в радиусе от стояка (если стояк в комнате есть);
- «у окна» — мягкое пожелание: штраф за расстояние до ближайшего окна.

Цель: поставить все обязательные предметы, затем как можно больше необязательных
(с весами), затем по возможности крупные варианты и мягкие пожелания.
LLM в модели не участвует: она формирует запросы и ограничения, координаты считает солвер.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import shapely
from ortools.sat.python import cp_model
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from ..catalog import CATALOG, Request, Spec
from ..geometry.zoning import ZONE_OF, room_zones
from ..geometry.core import (
    door_swing,
    item_polygon,
    opening_polygon,
    room_polygon,
    walls_geometry,
)
from ..schemas import Constraint, FixtureKind, Item, OpeningKind, Plan, Rule

REQUIRED_WEIGHT = 10_000
DEFAULT_RISER_RADIUS = 1500
APPROACH_DEPTH = 600  # свободная зона перед любым проёмом внутри комнаты


@dataclass
class RoomResult:
    room_id: str
    items: list[Item] = field(default_factory=list)
    unplaced: list[str] = field(default_factory=list)  # ключи обязательных запросов
    status: str = ""
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class _Option:
    req: Request
    spec: Spec
    size: tuple[int, int]
    size_rank: int
    rot: int
    p: cp_model.IntVar
    x: cp_model.IntVar
    y: cp_model.IntVar
    ext: tuple[int, int]  # размеры прямоугольника с зоной обслуживания, в клетках
    foot_off: tuple[int, int]
    foot: tuple[int, int]
    attach: tuple = ()  # пристроенные предметы этого варианта
    alt_rank: int = 0


# --- правила здравого смысла ---------------------------------------------------------
# Вытяжка: короб от зонта до вентканала длиннее ~1 м и с поворотами плохо тянет,
# поэтому ближайшая точка гарнитура — не дальше VENT_RADIUS от вентканала (метрика L∞).
VENT_RADIUS = 1000
# Правила мягкие, но дорогие: штраф меньше веса обязательного предмета (его лучше поставить
# подальше, чем не поставить вовсе) и больше веса любого необязательного.
VENT_PENALTY = 3000
ZONE_PENALTY = 900  # предмет вне своей зоны кухни-гостиной: дороже бонуса «диван напротив ТВ»
ZONE_GAP = 600  # гостиная мебель не ближе к границе кухонной зоны
FROM_WALL = {"kitchen_run"}  # должны начинаться от стены (торец в угол)
FROM_WALL_BONUS = 600
KITCHEN_EXTRAS = {"kitchen_corner", "bar_counter", "kitchen_island", "fridge"}
NO_FRIDGE_PENALTY = 2000  # гарнитур без холодильника — только если с ним совсем не встаёт
WORKTOP_BONUS = 30  # за каждые 100 мм длины гарнитура и угловой секции: больше рабочих поверхностей
WINDOW_PENALTY = 1500
# Допуск спинки от опорной стены. Опорные стены берутся по свободному полу, поэтому
# допуск не нужен; 100 мм сужали проход к унитазу в тесных санузлах ResPlan.
WALL_TOL = 0
VENTED = {"kitchen_run"}
# Высокое у стены не закрывает окно; изголовье кровати под окном тоже неудобно.
NOT_BY_WINDOW = {"wardrobe", "hall_wardrobe", "bookcase", "fridge", "bed_double", "bed_single"}
# Пары «лицом друг к другу»: диван напротив ТВ, на расстоянии 1,8–4,5 м, со сдвигом до 0,4 м.
FACING = [("sofa", "tv_stand", 1800, 4500, 400, 400)]  # (кто, на что, мин, макс, сдвиг, бонус)
# Пары «рядом»: обеденный стол у гарнитура в кухне-гостиной (L1 между центрами).
CLOSE = [("dining_table", "kitchen_run", 2600, 120), ("fridge", "kitchen_run", 1800, 300)]  # (кто, к чему, макс. мм, бонус)
OPPOSITE = {0: 180, 180: 0, 90: 270, 270: 90}


def _footprint_mm(size: tuple[int, int], rot: int) -> tuple[int, int]:
    w, d = size
    return (w, d) if rot in (0, 180) else (d, w)


def _blocked_geometry(plan: Plan, room_id: str, room: Polygon):
    """Что занято в комнате: (жёстко — створки дверей и стояки; подходы к проёмам).

    В подходы нельзя ставить предметы, но зона обслуживания может на них заходить:
    это тот же свободный пол."""
    parts, approach = [], []
    if plan.source.kind == "recognized":
        parts.append(walls_geometry(plan).intersection(room))
    for o in plan.openings:
        zone = opening_polygon(plan, o).buffer(60)
        if not room.intersects(zone):
            continue
        if o.kind == OpeningKind.window:
            continue
        swing = door_swing(plan, o)
        if swing is not None and swing.intersects(room):
            parts.append(swing)
        # подход: прямоугольник внутрь комнаты на ширину проёма
        ax, ay = o.a
        bx, by = o.b
        L = math.dist(o.a, o.b) or 1
        nx, ny = -(by - ay) / L, (bx - ax) / L
        for s in (1, -1):
            depth = APPROACH_DEPTH + 150
            quad = Polygon(
                [
                    (ax, ay),
                    (bx, by),
                    (bx + nx * s * depth, by + ny * s * depth),
                    (ax + nx * s * depth, ay + ny * s * depth),
                ]
            )
            approach.append(quad.intersection(room))
    for f in plan.fixtures:
        # угаданный стояк (inferred) — лишь ориентир для радиуса сантехники, место не занимает
        if not getattr(f, "inferred", False) and room.buffer(200).contains(Point(f.at)):
            parts.append(Point(f.at).buffer(180, cap_style=3))
    hard = unary_union(parts) if parts else Polygon()
    appr = unary_union(approach) if approach else Polygon()
    return hard, appr


def _blocked_rects(allowed: Polygon, x0: int, y0: int, nx: int, ny: int, g: int):
    """Клетки сетки вне разрешённой области → прямоугольники (в клетках)."""
    xs = (np.arange(nx) + x0) * g
    ys = (np.arange(ny) + y0) * g
    X, Y = np.meshgrid(xs, ys)
    inset = 2
    ok = np.ones_like(X, dtype=bool)
    for dx, dy in (
        (inset, inset),
        (g - inset, inset),
        (inset, g - inset),
        (g - inset, g - inset),
        (g / 2, g / 2),
    ):
        ok &= shapely.contains_xy(allowed, X + dx, Y + dy)
    rects = []
    # горизонтальные пробеги запрещённых клеток, затем склейка по вертикали
    runs_prev: dict[tuple[int, int], list[int]] = {}
    for j in range(ny):
        row = ~ok[j]
        runs = []
        i = 0
        while i < nx:
            if row[i]:
                s = i
                while i < nx and row[i]:
                    i += 1
                runs.append((s, i))
            else:
                i += 1
        cur: dict[tuple[int, int], list[int]] = {}
        for r in runs:
            if r in runs_prev:
                rec = runs_prev[r]
                rec[3] = j + 1
                cur[r] = rec
            else:
                rec = [r[0], j, r[1], j + 1]
                rects.append(rec)
                cur[r] = rec
        runs_prev = cur
    return [(a + x0, b + y0, c - a, d - b) for a, b, c, d in rects]  # x, y, w, h


def _wall_edges(room: Polygon, min_len: float = 300.0):
    """Почти осевые отрезки границы (допуск 2%) и сторона, где внутренность комнаты."""
    out = {
        0: [],
        90: [],
        180: [],
        270: [],
    }  # поворот предмета, спинка которого ляжет на отрезок
    coords = list(room.exterior.coords)
    for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dx >= min_len and dy <= max(20.0, 0.02 * dx):  # горизонтальный
            y = (y1 + y2) / 2
            xa, xb = sorted((x1, x2))
            mx = (xa + xb) / 2
            if room.contains(Point(mx, y + 30)):
                out[0].append(("h", max(y1, y2), xa, xb))  # внутри ниже → спинка вверху
            elif room.contains(Point(mx, y - 30)):
                out[180].append(("h", min(y1, y2), xa, xb))
        elif dy >= min_len and dx <= max(20.0, 0.02 * dy):  # вертикальный
            x = (x1 + x2) / 2
            ya, yb = sorted((y1, y2))
            my = (ya + yb) / 2
            if room.contains(Point(x - 30, my)):
                out[90].append(
                    ("v", min(x1, x2), ya, yb)
                )  # внутри левее → спинка справа
            elif room.contains(Point(x + 30, my)):
                out[270].append(("v", max(x1, x2), ya, yb))
    return out


def _cut_windows(edges, plan: Plan, room: Polygon, margin: float = 150.0):
    """Те же отрезки стен, но без участков с окнами (плюс запас margin с каждой стороны)."""
    wins = []
    for o in plan.openings:
        if o.kind != OpeningKind.window:
            continue
        poly = opening_polygon(plan, o)
        if room.buffer(400).intersects(poly):
            wins.append(poly.bounds)
    if not wins:
        return edges
    out = {}
    for rot, lst in edges.items():
        res = []
        for kind, c, a, b in lst:
            spans = []
            for x0, y0, x1, y1 in wins:
                if kind == "h" and y0 - 400 <= c <= y1 + 400:
                    spans.append((x0 - margin, x1 + margin))
                elif kind == "v" and x0 - 400 <= c <= x1 + 400:
                    spans.append((y0 - margin, y1 + margin))
            pieces = [(a, b)]
            for s0, s1 in spans:
                nxt = []
                for p0, p1 in pieces:
                    if s1 <= p0 or s0 >= p1:
                        nxt.append((p0, p1))
                        continue
                    if s0 > p0:
                        nxt.append((p0, s0))
                    if s1 < p1:
                        nxt.append((s1, p1))
                pieces = nxt
            res += [(kind, c, p0, p1) for p0, p1 in pieces if p1 - p0 >= 300]
        out[rot] = res
    return out


def _corner_joint(run, leg):
    """Варианты стыка угловой секции с торцом гарнитура: списки равенств (в клетках).

    Угол принадлежит секции: гарнитур начинается сразу за её глубиной.
    Поворот 0 — спинка у верхней стены, 90 — у правой, 180 — у нижней, 270 — у левой.
    """
    fx, fy, (fw, fh) = run.x, run.y, run.ext
    lx, ly, (lw, lh) = leg.x, leg.y, leg.ext
    r, q = run.rot, leg.rot
    out = []
    if r in (0, 180):
        top = (ly, fy) if r == 0 else (ly + lh, fy + fh)  # секция у той же стены, что гарнитур
        if q == 270:
            out.append([top, (lx + lw, fx)])
        if q == 90:
            out.append([top, (lx, fx + fw)])
    else:
        side = (lx + lw, fx + fw) if r == 90 else (lx, fx)
        if q == 0:
            out.append([side, (ly + lh, fy)])
        if q == 180:
            out.append([side, (ly, fy + fh)])
    return out


def _bar_joint(run, bar):
    """Барная стойка от стены сразу за торцом гарнитура, поперёк — в комнату.

    Поперёк из самого торца нельзя: там зона обслуживания гарнитура.
    """
    fx, fy, (fw, fh) = run.x, run.y, run.ext
    bx, by, (bw, bh) = bar.x, bar.y, bar.ext
    r, vertical = run.rot, bar.rot in (90, 270)
    if r in (0, 180) and vertical:
        wall = (by, fy) if r == 0 else (by + bh, fy + fh)
        return [[wall, (bx + bw, fx)], [wall, (bx, fx + fw)]]
    if r in (90, 270) and not vertical:
        wall = (bx + bw, fx + fw) if r == 90 else (bx, fx)
        return [[wall, (by + bh, fy)], [wall, (by, fy + fh)]]
    return []


def solve_room(
    plan: Plan,
    room_id: str,
    requests: list[Request],
    constraints: list[Constraint] | None = None,
    fixed: list[Item] | None = None,
    grid: int | None = None,
    time_limit: float = 5.0,
    seed: int = 0,
    avoid: list[Item] | None = None,
    compact: bool = False,
    floor_edges: bool = True,
    lite: bool = False,
) -> RoomResult:
    """avoid — прежние положения предметов, которые пользователь просил переставить:
    предмет того же типа не может снова накрыть центр старого места."""
    t0 = time.perf_counter()
    res = RoomResult(room_id=room_id)
    constraints = constraints or []
    fixed = fixed or []
    room = room_polygon(plan.room(room_id))
    if not room.is_valid or room.area < 1e6:
        res.status = "skipped"
        res.unplaced = [r.key for r in requests if r.required]
        return res
    if (
        grid is None
    ):  # в санузлах счёт идёт на сантиметры: шаг 50 мм съедает до 10 см ширины
        grid = 25 if room.area < 8e6 else 50

    # ограничения агентов → параметры модели
    excluded = {c.subject for c in constraints if c.rule == Rule.exclude}
    riser_r: dict[str, int] = {}
    clear_override: dict[str, int] = {}
    hard_wall: set[str] = set()
    near: list[tuple[str, str, str]] = []  # (тип, цель, hard|soft)
    for c in constraints:
        if c.rule == Rule.within_riser_radius:
            riser_r[c.subject] = int(c.params.get("mm", DEFAULT_RISER_RADIUS))
        elif c.rule == Rule.min_clearance:
            clear_override[c.subject] = max(
                clear_override.get(c.subject, 0), int(c.params.get("mm", 0))
            )
        elif c.rule == Rule.against_wall and c.kind == "hard":
            hard_wall.add(c.subject)
        elif c.rule == Rule.near and c.target:
            near.append((c.subject, c.target, c.kind))
        elif c.rule not in (
            Rule.exclude,
            Rule.not_in_swing,
            Rule.keep,
            Rule.in_room,
            Rule.require,
            Rule.facing,
        ):
            res.notes.append(
                f"ограничение {c.id} ({c.rule.value}) солвер пока не учитывает"
            )

    hard, appr = _blocked_geometry(plan, room_id, room)
    for it in fixed:
        hard = hard.union(item_polygon(it))
    free_hard = room.difference(hard)
    # Offset the raster inset so an edge cannot intrude into the door approach.
    free_all = free_hard.difference(appr.buffer(1.999999, join_style=2))
    minx, miny, maxx, maxy = room.bounds
    gx0, gy0 = math.floor(minx / grid), math.floor(miny / grid)
    gx1, gy1 = math.ceil(maxx / grid), math.ceil(maxy / grid)
    nx, ny = gx1 - gx0, gy1 - gy0
    shapely.prepare(free_hard)
    shapely.prepare(free_all)
    rects = _blocked_rects(free_all, gx0, gy0, nx, ny, grid)
    rects_hard = _blocked_rects(free_hard, gx0, gy0, nx, ny, grid)
    # опорные стены — по свободному полу (контур минус стены): у распознанных планов контур
    # комнаты может заходить в толстую стену на десятки сантиметров
    floor = room.difference(walls_geometry(plan)) if floor_edges else room
    if floor.geom_type != "Polygon":
        parts = [g for g in getattr(floor, "geoms", []) if g.geom_type == "Polygon"]
        floor = max(parts, key=lambda g: g.area) if parts else room
    if floor.is_empty or floor.area < 0.5 * room.area:
        floor = room
    edges = _wall_edges(floor.simplify(20))
    edges_no_window = _cut_windows(edges, plan, room)

    windows = [
        o
        for o in plan.openings
        if o.kind == OpeningKind.window
        and room.buffer(300).intersects(opening_polygon(plan, o))
    ]
    risers = [
        f
        for f in plan.fixtures
        if f.kind in (FixtureKind.water_riser, FixtureKind.sewer_riser)
        and room.buffer(300).contains(Point(f.at))
    ]
    fixtures_by_id = {f.id: f for f in plan.fixtures}
    vents = [
        f
        for f in plan.fixtures
        if f.kind == FixtureKind.vent and room.buffer(300).contains(Point(f.at))
    ]
    centers: dict[int, tuple] = {}  # id(опции) → (2·cx, 2·cy) в полуклетках
    # зоны кухни-гостиной от Зонировщика: предмет вне своей зоны — штраф
    zones, zones_why = room_zones(plan, plan.room(room_id))
    zone_by_kind = {z.kind: z for z in zones}
    off_zone: list = []
    flush: list = []  # (тип, «у этой стены», координата начала, начало отрезка, конец)
    flush_vars: list = []
    fridge_opts: list = []  # варианты «холодильник есть»: пристроенный к гарнитуру или отдельный

    lower = [
        room_polygon(r) for r in plan.below_rooms if r.type in ("bedroom", "living")
    ]
    envelope = room.envelope
    forbidden = (
        _blocked_rects(
            envelope.buffer(grid).difference(unary_union(lower)), gx0, gy0, nx, ny, grid
        )
        if lower
        else []
    )

    m = cp_model.CpModel()
    # Отдельные прямоугольники для корпусов и свободного места.
    # Зоны подхода могут совпасть, но корпус не занимает подход к двери.
    wet = plan.room(room_id).type in ("bathroom", "toilet")
    service = []
    bodies = []
    xs_iv, ys_iv = [], []
    for x, y, w, h in rects:
        xs_iv.append(m.NewFixedSizeIntervalVar(x, w, f"bx{x}_{y}"))
        ys_iv.append(m.NewFixedSizeIntervalVar(y, h, f"by{x}_{y}"))
    hard_iv = [
        (m.NewFixedSizeIntervalVar(x, w, ""), m.NewFixedSizeIntervalVar(y, h, ""))
        for (x, y, w, h) in rects_hard
    ]

    options: list[_Option] = []
    objective = []
    far_from_vent: list = []
    at_window_vars: list = []
    by_req: dict[str, list[_Option]] = {}
    for req in requests:
        alts = [a for a in req.alternatives if a not in excluded]
        for alt_rank, alt in enumerate(alts):
            spec = CATALOG[alt]
            cf = max(spec.clear_front, clear_override.get(alt, 0))
            ca = spec.clear_around
            wall = spec.against_wall or alt in hard_wall
            attach = tuple(a for a in spec.attach if a[0] not in excluded)
            variants = []  # (размер с пристройками, ранг, пристройки, сам размер)
            for rank, size in enumerate(spec.sizes):
                if attach:
                    extra = sum(
                        aw * (2 if side == "both" else 1) for _, aw, _, side in attach
                    )
                    variants.append(((size[0] + extra, size[1]), rank, attach, size))
                variants.append(
                    (size, rank + (len(spec.sizes) if attach else 0), (), size)
                )
            for size, rank, att, own in variants:
                if lite and alt == "kitchen_run" and own[0] > 3000:
                    continue  # облегчённый режим для огромных комнат: модель как раньше
                for rot in (0, 90, 180, 270):
                    fw_mm, fh_mm = _footprint_mm(size, rot)
                    fw, fh = math.ceil(fw_mm / grid), math.ceil(fh_mm / grid)
                    if fw > nx or fh > ny:
                        continue
                    # (отрезок, у окна ли): высокое может встать и у окна, но со штрафом
                    cand_edges = (
                        [(e, False) for e in edges_no_window[rot]] + [(e, True) for e in edges[rot]]
                        if wall and alt in NOT_BY_WINDOW
                        else [(e, False) for e in edges[rot]] if wall else []
                    )
                    if wall and not cand_edges:
                        continue

                    def margins(c_f, c_a):
                        l = r = t = b = c_a
                        if rot == 0:
                            b += c_f
                        elif rot == 180:
                            t += c_f
                        elif rot == 90:
                            l += c_f
                        else:
                            r += c_f
                        return l, r, t, b

                    full_m = margins(math.ceil(cf / grid), math.ceil(ca / grid))
                    half_m = margins(math.ceil(cf / 2 / grid), math.ceil(ca / 2 / grid))
                    if (fw + full_m[0] + full_m[1] > nx) or (
                        fh + full_m[2] + full_m[3] > ny
                    ):
                        continue
                    tag = f"{req.key}_{alt}_{rank}_{rot}"
                    p = m.NewBoolVar(f"p_{tag}")
                    fx = m.NewIntVar(gx0 + full_m[0], gx1 - fw - full_m[1], f"x_{tag}")
                    fy = m.NewIntVar(gy0 + full_m[2], gy1 - fh - full_m[3], f"y_{tag}")
                    x, y = fx, fy
                    opt = _Option(
                        req,
                        spec,
                        own,
                        rank,
                        rot,
                        p,
                        x,
                        y,
                        (fw, fh),
                        (0, 0),
                        (fw, fh),
                        attach=att,
                        alt_rank=alt_rank,
                    )
                    body = (
                        m.NewOptionalFixedSizeIntervalVar(fx, fw, p, ""),
                        m.NewOptionalFixedSizeIntervalVar(fy, fh, p, ""),
                    )
                    bodies.append((req.key, body))

                    def expanded(margins, fx=fx, fy=fy, fw=fw, fh=fh, p=p):
                        left, right, top, bottom = margins
                        return (
                            m.NewOptionalFixedSizeIntervalVar(
                                fx - left, fw + left + right, p, ""
                            ),
                            m.NewOptionalFixedSizeIntervalVar(
                                fy - top, fh + top + bottom, p, ""
                            ),
                        )

                    zone = expanded(full_m)
                    if hard_iv and any(full_m):
                        m.AddNoOverlap2D(
                            [a for a, _ in hard_iv] + [zone[0]],
                            [c for _, c in hard_iv] + [zone[1]],
                        )
                    actual = body if wet else expanded(half_m)
                    xs_iv.append(actual[0])
                    ys_iv.append(actual[1])
                    service.append((req.key, zone, alt in clear_override))

                    if wall:
                        bs = []
                        for (kind, c, a, b), at_window in cand_edges:
                            if kind == "h":
                                lo, hi = math.ceil(a / grid), math.floor(b / grid) - fw
                                if hi < lo:
                                    continue
                                bvar = m.NewBoolVar("")
                                # «у стены» с допуском WALL_TOL: контур распознанной комнаты
                                # может на несколько сантиметров заходить в стену
                                if rot == 0:
                                    m.Add(fy >= math.ceil(c / grid)).OnlyEnforceIf(bvar)
                                    m.Add(fy <= math.ceil((c + WALL_TOL) / grid)).OnlyEnforceIf(bvar)
                                else:
                                    m.Add(fy + fh <= math.floor(c / grid)).OnlyEnforceIf(bvar)
                                    m.Add(
                                        fy + fh >= math.floor((c - WALL_TOL) / grid)
                                    ).OnlyEnforceIf(bvar)
                                m.Add(fx >= lo).OnlyEnforceIf(bvar)
                                m.Add(fx <= hi).OnlyEnforceIf(bvar)
                                if alt in FROM_WALL and not lite:
                                    flush.append((alt, bvar, fx, lo, hi))
                            else:
                                lo, hi = math.ceil(a / grid), math.floor(b / grid) - fh
                                if hi < lo:
                                    continue
                                bvar = m.NewBoolVar("")
                                if rot == 270:
                                    m.Add(fx >= math.ceil(c / grid)).OnlyEnforceIf(bvar)
                                    m.Add(fx <= math.ceil((c + WALL_TOL) / grid)).OnlyEnforceIf(bvar)
                                else:
                                    m.Add(fx + fw <= math.floor(c / grid)).OnlyEnforceIf(bvar)
                                    m.Add(
                                        fx + fw >= math.floor((c - WALL_TOL) / grid)
                                    ).OnlyEnforceIf(bvar)
                                m.Add(fy >= lo).OnlyEnforceIf(bvar)
                                m.Add(fy <= hi).OnlyEnforceIf(bvar)
                                if alt in FROM_WALL and not lite:
                                    flush.append((alt, bvar, fy, lo, hi))
                            bs.append(bvar)
                            if at_window:
                                objective.append(-WINDOW_PENALTY * bvar)
                                at_window_vars.append((req.key, bvar))
                        if not bs:
                            m.Add(p == 0)
                        else:
                            m.Add(sum(bs) == p)

                    for old in avoid or []:
                        if old.type != alt:
                            continue
                        ox, oy = (
                            old.x / grid,
                            old.y / grid,
                        )  # центр старого места, в клетках
                        outs = [m.NewBoolVar("") for _ in range(4)]
                        m.Add(fx > math.floor(ox)).OnlyEnforceIf(outs[0])
                        m.Add(fx + fw < math.ceil(ox)).OnlyEnforceIf(outs[1])
                        m.Add(fy > math.floor(oy)).OnlyEnforceIf(outs[2])
                        m.Add(fy + fh < math.ceil(oy)).OnlyEnforceIf(outs[3])
                        m.AddBoolOr(outs).OnlyEnforceIf(p)

                    # центр предмета в полуклетках: 2·cx = 2·fx + fw
                    cx2, cy2 = 2 * fx + fw, 2 * fy + fh
                    if spec.plumbing and risers:
                        # Ближайший из доступных стояков. Метрика L∞ как в исходной модели.
                        radius = 2 * riser_r.get(alt, DEFAULT_RISER_RADIUS)
                        choices = []
                        for riser in risers:
                            pick = m.NewBoolVar("")
                            choices.append(pick)
                            for center, coord in zip((cx2, cy2), riser.at):
                                m.Add(
                                    center * grid <= math.floor(2 * coord + radius)
                                ).OnlyEnforceIf(pick)
                                m.Add(
                                    center * grid >= math.ceil(2 * coord - radius)
                                ).OnlyEnforceIf(pick)
                        m.Add(sum(choices) == p)
                    if alt in VENTED and vents:
                        # ближайшая точка гарнитура — не дальше VENT_RADIUS от одного из каналов
                        picks = []
                        for v in vents:
                            pick = m.NewBoolVar("")
                            picks.append(pick)
                            vx, vy = v.at
                            # меряем от самого гарнитура, без пристроек: холодильник у канала
                            # вытяжке не помогает
                            lw = sum(aw for _, aw, _, side in att if side in ("left", "both"))
                            if rot in (0, 90):
                                lo = (fx if rot == 0 else fy) * grid + lw
                                hi = lo + own[0]
                            else:
                                hi = ((fx + fw) if rot == 180 else (fy + fh)) * grid - lw
                                lo = hi - own[0]
                            along, across = (vx, vy) if rot in (0, 180) else (vy, vx)
                            a0, a1 = (fy, fy + fh) if rot in (0, 180) else (fx, fx + fw)
                            m.Add(lo <= math.floor(along + VENT_RADIUS)).OnlyEnforceIf(pick)
                            m.Add(hi >= math.ceil(along - VENT_RADIUS)).OnlyEnforceIf(pick)
                            m.Add(a0 * grid <= math.floor(across + VENT_RADIUS)).OnlyEnforceIf(pick)
                            m.Add(a1 * grid >= math.ceil(across - VENT_RADIUS)).OnlyEnforceIf(pick)
                        far = m.NewBoolVar("")
                        m.Add(sum(picks) + far == p)
                        objective.append(-VENT_PENALTY * far)
                        far_from_vent.append((req.key, far))
                    if spec.plumbing:
                        for xx, yy, ww, hh in forbidden:
                            sides = [m.NewBoolVar("") for _ in range(4)]
                            for side, cond in zip(
                                sides,
                                (
                                    fx + fw <= xx,
                                    fx >= xx + ww,
                                    fy + fh <= yy,
                                    fy >= yy + hh,
                                ),
                            ):
                                m.Add(cond).OnlyEnforceIf(side)
                            m.AddBoolOr(sides).OnlyEnforceIf(p)

                    targets = []
                    if spec.near_window and windows:
                        targets.append(("window", "soft", 3))
                    for subj, tgt, kind in near:
                        if subj == alt:
                            targets.append((tgt, kind, 6))
                    for tgt, kind, wgt in targets:
                        pts = []
                        if tgt == "window":
                            pts = [
                                ((o.a[0] + o.b[0]) / 2, (o.a[1] + o.b[1]) / 2)
                                for o in windows
                            ]
                        elif tgt in fixtures_by_id:
                            pts = [fixtures_by_id[tgt].at]
                        if not pts:
                            if kind == "hard":
                                m.Add(p == 0)
                            continue
                        dists = []
                        for px, py in pts:
                            dx = m.NewIntVar(0, 4 * (nx + ny), "")
                            dy = m.NewIntVar(0, 4 * (nx + ny), "")
                            tx, ty = round(2 * px / grid), round(2 * py / grid)
                            m.AddAbsEquality(dx, cx2 - tx)
                            m.AddAbsEquality(dy, cy2 - ty)
                            dists.append(dx + dy)
                        dmin = m.NewIntVar(0, 8 * (nx + ny), "")
                        m.AddMinEquality(dmin, dists)
                        if kind == "hard":
                            m.Add(dmin <= 2 * math.ceil(1200 / grid)).OnlyEnforceIf(p)
                        else:
                            pen = m.NewIntVar(0, 8 * (nx + ny), "")
                            m.Add(pen == dmin).OnlyEnforceIf(p)
                            m.Add(pen == 0).OnlyEnforceIf(p.Not())
                            objective.append(-wgt * pen)

                    zone = zone_by_kind.get(ZONE_OF.get(alt, ""))
                    if zone is not None:
                        inside = m.NewBoolVar("")
                        m.AddImplication(inside, p)
                        if zone.kind in ("living", "kitchen"):
                            # гостиная мебель и гарнитур с холодильником — целиком в своей зоне;
                            # гостиная начинается на ZONE_GAP дальше границы, чтобы диван и ТВ
                            # не вставали вплотную к гарнитуру
                            a0, a1 = (fx, fx + fw) if zone.axis == "x" else (fy, fy + fh)
                            lo_, hi_ = zone.lo, zone.hi
                            if zone.kind == "living":
                                kz = zone_by_kind["kitchen"]
                                if kz.hi <= zone.lo + 1:
                                    lo_ += ZONE_GAP
                                else:
                                    hi_ -= ZONE_GAP
                            m.Add(a0 * grid >= math.floor(lo_)).OnlyEnforceIf(inside)
                            m.Add(a1 * grid <= math.ceil(hi_)).OnlyEnforceIf(inside)
                        else:
                            c2 = cx2 if zone.axis == "x" else cy2
                            m.Add(c2 * grid >= math.floor(2 * zone.lo)).OnlyEnforceIf(inside)
                            m.Add(c2 * grid <= math.ceil(2 * zone.hi)).OnlyEnforceIf(inside)
                        objective.append(ZONE_PENALTY * inside - ZONE_PENALTY * p)
                        off_zone.append((req.key, zone.kind, p, inside))
                    centers[id(opt)] = (cx2, cy2)
                    value = REQUIRED_WEIGHT if req.required else req.weight
                    objective.append(value * p)
                    if alt in ("kitchen_run", "kitchen_corner"):
                        objective.append(WORKTOP_BONUS * (own[0] // 100) * p)
                    if alt == "kitchen_run" and att:
                        fridge_opts.append(p)  # холодильник пристроен к гарнитуру
                    # предпочтения: первая альтернатива, комплект с пристройками, крупный размер
                    if compact:
                        # Меньшие габариты оставляют пространство для маршрута.
                        objective.append(-math.ceil(size[0] * size[1] / 10000) * p)
                        options.append(opt)
                        by_req.setdefault(req.key, []).append(opt)
                        continue
                    objective.append(
                        (
                            200 * (len(alts) - 1 - alt_rank)
                            + 80 * bool(att)
                            + 5 * (2 * len(spec.sizes) - rank)
                        )
                        * p
                    )
                    options.append(opt)
                    by_req.setdefault(req.key, []).append(opt)

    for key, opts in by_req.items():
        m.Add(sum(o.p for o in opts) <= 1)

    def opts_of(typ):
        return [o for o in options if o.spec.type == typ]

    facing = list(FACING) + [
        (c.subject, c.target, 1500, 5000, 500, 300)
        for c in constraints
        if c.rule == Rule.facing and c.target in CATALOG
    ]
    for a_typ, b_typ, dmin, dmax, shift, bonus in facing:
        pairs = []
        for a in opts_of(a_typ):
            for b in opts_of(b_typ):
                if b.rot != OPPOSITE[a.rot]:
                    continue
                (ax, ay), (bx, by) = centers[id(a)], centers[id(b)]
                f = m.NewBoolVar("")
                m.AddImplication(f, a.p)
                m.AddImplication(f, b.p)
                lo, hi, sh = (2 * math.ceil(v / grid) for v in (dmin, dmax, shift))
                # поворот 0 — спинка у верхней стены, «смотрит» вниз (+y); 90 — влево; 270 — вправо
                along, across = {0: (by - ay, bx - ax), 180: (ay - by, bx - ax),
                                 90: (ax - bx, by - ay), 270: (bx - ax, by - ay)}[a.rot]
                m.Add(along >= lo).OnlyEnforceIf(f)
                m.Add(along <= hi).OnlyEnforceIf(f)
                m.Add(across <= sh).OnlyEnforceIf(f)
                m.Add(across >= -sh).OnlyEnforceIf(f)
                pairs.append(f)
        if pairs:
            m.Add(sum(pairs) <= 1)
            objective.append(bonus * sum(pairs))
    # гарнитур начинается от стены: торец упирается в угол отрезка стены
    for _alt, bvar, coord, lo, hi in flush:
        f = m.NewBoolVar("")
        m.AddImplication(f, bvar)
        s_, e_ = m.NewBoolVar(""), m.NewBoolVar("")
        m.Add(coord == lo).OnlyEnforceIf(s_)
        m.Add(coord == hi).OnlyEnforceIf(e_)
        m.AddBoolOr([s_, e_]).OnlyEnforceIf(f)
        objective.append(FROM_WALL_BONUS * f)
        flush_vars.append(f)
    # холодильник один: пристроенный к гарнитуру или отдельный рядом (если у торца не помещается)
    if opts_of("kitchen_run"):
        has = fridge_opts + [o.p for o in opts_of("fridge")]
        m.Add(sum(has) <= 1)
        objective.append(NO_FRIDGE_PENALTY * sum(has))
    # угловая секция и барная стойка — только в сцепке с торцом гарнитура
    for typ, joint in (("kitchen_corner", _corner_joint), ("bar_counter", _bar_joint)):
        for o in opts_of(typ):
            js = []
            for run in opts_of("kitchen_run"):
                for conj in joint(run, o):
                    b = m.NewBoolVar("")
                    m.AddImplication(b, run.p)
                    m.AddImplication(b, o.p)
                    for lhs, rhs in conj:
                        m.Add(lhs == rhs).OnlyEnforceIf(b)
                    js.append(b)
            if js:
                m.AddBoolOr(js).OnlyEnforceIf(o.p)
            else:
                m.Add(o.p == 0)
    for a_typ, b_typ, dist, bonus in CLOSE:
        for a in opts_of(a_typ):
            for b in opts_of(b_typ):
                (ax, ay), (bx, by) = centers[id(a)], centers[id(b)]
                f = m.NewBoolVar("")
                m.AddImplication(f, a.p)
                m.AddImplication(f, b.p)
                dx = m.NewIntVar(-4 * (nx + ny), 4 * (nx + ny), "")
                dy = m.NewIntVar(-4 * (nx + ny), 4 * (nx + ny), "")
                m.Add(dx == ax - bx)
                m.Add(dy == ay - by)
                adx = m.NewIntVar(0, 4 * (nx + ny), "")
                ady = m.NewIntVar(0, 4 * (nx + ny), "")
                m.AddAbsEquality(adx, dx)
                m.AddAbsEquality(ady, dy)
                m.Add(adx + ady <= 2 * math.ceil(dist / grid)).OnlyEnforceIf(f)
                objective.append(bonus * f)
    if options:
        m.AddNoOverlap2D(xs_iv, ys_iv)
        for key in by_req:
            if not wet and not any(k == key and strict for k, _, strict in service):
                continue
            # Полный отступ этого запроса против физических габаритов остальных.
            check = [zone for k, zone, _ in service if k == key]
            check.extend(body for k, body in bodies if k != key)
            m.AddNoOverlap2D([x for x, _ in check], [y for _, y in check])
    m.Maximize(sum(objective))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = seed
    status = solver.Solve(m)
    res.status = solver.StatusName(status)
    res.seconds = time.perf_counter() - t0
    extras = [r for r in requests if r.key in KITCHEN_EXTRAS and not r.required]
    missing_required = status in (cp_model.OPTIMAL, cp_model.FEASIBLE) and any(
        r.required and not any(solver.Value(o.p) for o in by_req.get(r.key, [])) for r in requests)
    if extras and (status == cp_model.UNKNOWN or missing_required):
        # большая кухня-гостиная с углом, стойкой и островом может не решиться за лимит —
        # сначала гарантируем основное, дополнения отбрасываем
        res2 = solve_room(plan, room_id, [r for r in requests if r not in extras], constraints,
                          fixed, grid, time_limit, seed, avoid, compact, floor_edges,
                          lite=status == cp_model.UNKNOWN)
        res2.notes.append("без углового гарнитура, стойки и острова: не успели подобрать за лимит")
        return res2
    if status == cp_model.UNKNOWN and floor_edges and time.perf_counter() - t0 < 2 * time_limit:
        # опорные стены по свободному полу иногда делают тесный санузел слишком трудным
        # для лимита времени — тогда пробуем прежние стены по контуру комнаты
        return solve_room(plan, room_id, requests, constraints, fixed, grid, time_limit,
                          seed, avoid, compact, floor_edges=False)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        res.unplaced = [r.key for r in requests if r.required]
        return res

    placed_keys = set()
    for o in options:
        if not solver.Value(o.p):
            continue
        fx = (solver.Value(o.x) + o.foot_off[0]) * grid
        fy = (solver.Value(o.y) + o.foot_off[1]) * grid
        extra = sum(aw * (2 if side == "both" else 1) for _, aw, _, side in o.attach)
        full = (o.size[0] + extra, o.size[1])
        fw_mm, fh_mm = _footprint_mm(full, o.rot)
        cellw, cellh = o.foot[0] * grid, o.foot[1] * grid
        # прижимаем комплект спинкой к стене внутри своих клеток
        if o.rot == 0:
            cx, cy = fx + cellw / 2, fy + fh_mm / 2
        elif o.rot == 180:
            cx, cy = fx + cellw / 2, fy + cellh - fh_mm / 2
        elif o.rot == 270:
            cx, cy = fx + fw_mm / 2, fy + cellh / 2
        else:
            cx, cy = fx + cellw - fw_mm / 2, fy + cellh / 2
        res.items.extend(_split(room_id, o, cx, cy, full))
        placed_keys.add(o.req.key)
    res.unplaced = [r.key for r in requests if r.required and r.key not in placed_keys]
    if zones:
        res.notes.append("зоны: кухня — " + zones_why + "; гостиная — в другом конце комнаты")
    names = {"kitchen": "кухонной", "dining": "обеденной", "living": "гостиной"}
    for key, kind in sorted({(k, z) for k, z, p, v in off_zone
                             if solver.Value(p) and not solver.Value(v)}):
        res.notes.append(f"{key}: не поместился в {names[kind]} зоне")
    for key in sorted({k for k, v in far_from_vent if solver.Value(v)}):
        res.notes.append(f"{key}: рядом с вентканалом места нет — гарнитур дальше {VENT_RADIUS} мм")
    for key in sorted({k for k, v in at_window_vars if solver.Value(v)}):
        res.notes.append(f"{key}: у глухих стен места нет — стоит у окна")
    return res


def _split(
    room_id: str, o: _Option, cx: float, cy: float, full: tuple[int, int]
) -> list[Item]:
    """Комплект → основной предмет и пристройки, спинками к одной стене."""
    # локальные оси: u — вдоль стены (вправо при rotation=0), v — от стены
    ux, uy = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[o.rot]
    vx, vy = {0: (0, 1), 90: (-1, 0), 180: (0, -1), 270: (1, 0)}[o.rot]
    W, D = full
    back = -D / 2  # спинка комплекта в координате v

    def place(u_center, w, d, typ, key):
        v_center = back + d / 2
        return Item(
            id=f"{room_id}_{key}",
            type=typ,
            room=room_id,
            x=round(cx + ux * u_center + vx * v_center, 1),
            y=round(cy + uy * u_center + vy * v_center, 1),
            w=w,
            d=d,
            rotation=o.rot,
        )

    left_w = sum(aw for _, aw, _, side in o.attach if side in ("left", "both"))
    main_u = -W / 2 + left_w + o.size[0] / 2
    items = [place(main_u, o.size[0], o.size[1], o.spec.type, o.req.key)]
    u_left, u_right = -W / 2, -W / 2 + left_w + o.size[0]
    for n, (typ, aw, ad, side) in enumerate(o.attach):
        if side in ("left", "both"):
            items.append(place(u_left + aw / 2, aw, ad, typ, f"{o.req.key}_{typ}_l{n}"))
            u_left += aw
        if side in ("right", "both"):
            items.append(
                place(u_right + aw / 2, aw, ad, typ, f"{o.req.key}_{typ}_r{n}")
            )
            u_right += aw
    return items
