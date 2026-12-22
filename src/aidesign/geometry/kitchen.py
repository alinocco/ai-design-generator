"""Начинка гарнитура: где мойка, плита, рабочие поверхности и верхние шкафы.

Солвер ставит гарнитур прямоугольником. Здесь он делится на модули вдоль своей длины
(локальная ось u: от 0 до w в системе предмета, как в `render/scene.py`):

- плита — под вентканалом (туда же вытяжка), иначе в конце, дальнем от холодильника;
- мойка — между холодильником и плитой (рабочий треугольник «холодильник — мойка — плита»),
  а если рядом санузел или стояк — на стороне, ближней к ним;
- между мойкой и плитой рабочая поверхность не меньше 600 мм, у плиты с краю — не меньше 300;
- всё остальное — рабочие поверхности;
- верхние шкафы — по всей длине, кроме места над плитой (там вытяжка) и участков под окном.

Если на основной стороне мойка не помещается, она переходит на угловую секцию.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shapely import affinity
from shapely.geometry import Point

from ..schemas import FixtureKind, OpeningKind, Plan, RoomType
from ..schemas.layout import Item, Layout
from .core import opening_polygon, room_polygon

SINK, HOB = 600, 600
GAP_SINK_HOB = 600  # рабочая поверхность между мойкой и плитой
EDGE = 300  # от плиты до края или стены


@dataclass
class Module:
    kind: str  # sink | hob | worktop
    u0: float
    u1: float


@dataclass
class KitchenParts:
    modules: list[Module] = field(default_factory=list)
    upper: list[tuple[float, float]] = field(default_factory=list)  # верхние шкафы, u0–u1
    hood: tuple[float, float] | None = None  # вытяжка над плитой

    def worktop(self) -> float:
        return sum(m.u1 - m.u0 for m in self.modules if m.kind == "worktop")


def to_local(item: Item, x: float, y: float) -> tuple[float, float]:
    """Точка плана → координаты предмета (u вдоль, v вглубь от спинки)."""
    w, d = item.w, item.d
    p = affinity.translate(Point(x, y), -(item.x - w / 2), -(item.y - d / 2))
    p = affinity.rotate(p, -item.rotation, origin=(w / 2, d / 2))
    return p.x, p.y


def _wet_point(plan: Plan, room_id: str):
    near = room_polygon(plan.room(room_id)).buffer(300)
    for f in plan.fixtures:
        if f.kind in (FixtureKind.water_riser, FixtureKind.sewer_riser) and near.contains(Point(f.at)):
            return f.at
    poly = room_polygon(plan.room(room_id))
    for r in plan.rooms:
        if r.type in (RoomType.bathroom, RoomType.toilet) and room_polygon(r).distance(poly) < 400:
            c = poly.exterior.intersection(room_polygon(r).buffer(400)).centroid
            if not c.is_empty:
                return (c.x, c.y)
    return None


def _vent(plan: Plan, room_id: str):
    near = room_polygon(plan.room(room_id)).buffer(300)
    return next((f.at for f in plan.fixtures if f.kind == FixtureKind.vent and near.contains(Point(f.at))), None)


def _window_spans(plan: Plan, item: Item) -> list[tuple[float, float]]:
    """Участки u, где за спинкой предмета окно: там верхних шкафов нет."""
    out = []
    for o in plan.openings:
        if o.kind != OpeningKind.window:
            continue
        poly = opening_polygon(plan, o)
        pts = [to_local(item, x, y) for x, y in poly.exterior.coords]
        vs = [v for _, v in pts]
        if min(vs) > 400 or max(vs) < -400:  # окно не за спинкой
            continue
        us = [u for u, _ in pts]
        lo, hi = max(min(us), 0), min(max(us), item.w)
        if hi > lo:
            out.append((lo, hi))
    return out


def _subtract(span: tuple[float, float], holes: list[tuple[float, float]], min_len: float = 300):
    parts = [span]
    for h0, h1 in holes:
        nxt = []
        for a, b in parts:
            if h1 <= a or h0 >= b:
                nxt.append((a, b))
                continue
            if h0 - a >= min_len:
                nxt.append((a, h0))
            if b - h1 >= min_len:
                nxt.append((h1, b))
        parts = nxt
    return parts


def _layout_run(w: float, hob_at: float | None, sink_side: int, fridge_side: int):
    """Раскладка мойки и плиты на гарнитуре длиной w. sink_side: −1 мойка левее плиты, +1 правее."""
    sink, gap, edge = SINK, GAP_SINK_HOB, EDGE
    if w < SINK + HOB + GAP_SINK_HOB + 2 * EDGE:  # короткий: компактная мойка и меньше зазоры
        sink, gap, edge = 450, 300, 150
    if w < sink + HOB + gap + 2 * edge:
        return None
    if hob_at is None:  # плита в конце, дальнем от холодильника
        hob_at = edge if fridge_side > 0 else w - edge - HOB
    lo, hi = edge, w - edge - HOB
    h0 = min(max(hob_at, lo), hi)
    # для каждой стороны мойки плиту сдвигаем ровно настолько, чтобы мойка встала;
    # выбираем сторону с меньшим сдвигом плиты от вентканала (при равенстве — желаемую)
    cands = []
    for pref, side in enumerate((sink_side, -sink_side)):
        if side < 0:
            h = max(h0, gap + sink)
            if h <= hi:
                cands.append((abs(h - h0), pref, h, h - gap - sink))
        else:
            h = min(h0, w - HOB - gap - sink)
            if h >= lo:
                cands.append((abs(h - h0), pref, h, h + HOB + gap))
    if not cands:
        return None
    _, _, h0, s0 = min(cands)
    mods = [Module("hob", h0, h0 + HOB), Module("sink", s0, s0 + sink)]
    mods.sort(key=lambda m: m.u0)
    out, u = [], 0.0
    for m in mods:
        if m.u0 - u > 1:
            out.append(Module("worktop", u, m.u0))
        out.append(m)
        u = m.u1
    if w - u > 1:
        out.append(Module("worktop", u, w))
    return out


def kitchen_parts(plan: Plan, layout: Layout) -> dict[str, KitchenParts]:
    """Модули для каждого гарнитура и угловой секции раскладки."""
    out: dict[str, KitchenParts] = {}
    for run in [i for i in layout.items if i.type == "kitchen_run"]:
        others = [i for i in layout.items if i.room == run.room]
        fridge = next((i for i in others if i.type == "fridge"), None)
        fridge_side = 0
        if fridge is not None:
            fu, _ = to_local(run, fridge.x, fridge.y)
            fridge_side = -1 if fu < run.w / 2 else 1
        vent = _vent(plan, run.room)
        hob_at = None
        if vent is not None:
            vu, _ = to_local(run, *vent)
            hob_at = vu - HOB / 2
        wet = _wet_point(plan, run.room)
        if wet is not None:
            wu, _ = to_local(run, *wet)
            sink_side = -1 if wu < (hob_at if hob_at is not None else run.w / 2) else 1
        else:
            sink_side = fridge_side or -1  # треугольник: мойка между холодильником и плитой
        mods = _layout_run(run.w, hob_at, sink_side, fridge_side)
        corner = next((i for i in others if i.type == "kitchen_corner"), None)
        parts = KitchenParts()
        if mods is None:
            # мойка не помещается: на основной стороне только плита, мойка — на угловой секции
            h0 = min(max(hob_at if hob_at is not None else EDGE, 0), max(run.w - HOB, 0))
            mods = [Module("worktop", 0, h0), Module("hob", h0, h0 + HOB), Module("worktop", h0 + HOB, run.w)]
            mods = [m for m in mods if m.u1 - m.u0 > 1]
            if corner is not None:
                c = min(SINK, corner.w)
                out[corner.id] = KitchenParts(
                    modules=[m for m in (Module("worktop", 0, (corner.w - c) / 2),
                                         Module("sink", (corner.w - c) / 2, (corner.w + c) / 2),
                                         Module("worktop", (corner.w + c) / 2, corner.w)) if m.u1 - m.u0 > 1])
        parts.modules = mods
        hob = next((m for m in mods if m.kind == "hob"), None)
        holes = _window_spans(plan, run)
        if hob is not None:
            parts.hood = (hob.u0, hob.u1)
            holes = holes + [(hob.u0, hob.u1)]
        parts.upper = _subtract((0, run.w), holes)
        out[run.id] = parts
        if corner is not None and corner.id not in out:
            out[corner.id] = KitchenParts(modules=[Module("worktop", 0, corner.w)])
        if corner is not None:
            out[corner.id].upper = _subtract((0, corner.w), _window_spans(plan, corner))
    return out
