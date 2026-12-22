"""Обмерщик v0: распознавание маркетингового плана застройщика без обучения.

Рассчитан на «чистые» планы: стены залиты сплошным тёмным цветом (чёрным или
серым), двери нарисованы тонкими дугами, площади подписаны цифрами.

Конвейер:
 1. Маска стен — тёмные малонасыщенные пиксели основного «стенового» тона;
    морфологическое открытие убирает тонкие линии: дуги дверей, окна, мебель, текст.
 2. Векторизация — контуры маски → полигоны → отрезки стен (geometry.walls).
 3. Проёмы — от каждого свободного торца стены «смотрим» вдоль её оси: если на
    расстоянии 1,5–12 толщин стены есть другая стена, промежуток — проём.
    Тип проёма — по тонким линиям в пикселях вокруг: дуга → дверь (с открыванием),
    линии внутри наружной стены → окно, пусто → проём без двери.
 4. Помещения — связные области внутри контура квартиры после «заделки» проёмов.
 5. Масштаб — по площадям, прочитанным OCR: медиана sqrt(подпись / площадь в px²).
    Подписи — эталон, по которому мы проверяем, что геометрия распознана верно.

Всё, в чём конвейер не уверен, помечается confidence < 1, чтобы Валидатор и
пользователь видели спорные места.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from ..geometry.core import rect_along
from ..geometry.walls import _parts, polygons_to_segments
from ..schemas import (
    Fixture, FixtureKind, Opening, OpeningKind, Plan, PlanSource, Room, RoomType, Swing, Wall,
    WallPosition,
)

# площадь; «3.3 (1)» — площадь балкона с понижающим коэффициентом в скобках
NUM_RE = re.compile(r"^\s*(\d{1,3}(?:[.,]\d{1,2})?)\s*(?:м2|м²|m2)?\s*(\(\s*[\d.,]+\s*\))?\s*$")


@dataclass
class Recognition:
    plan: Plan
    image_size: tuple[int, int]
    mm_per_px: float | None
    labels: list[tuple[float, float, float]] = field(default_factory=list)  # x, y (px), м²
    wall_px: float = 0.0
    notes: list[str] = field(default_factory=list)


# --- 1. маска стен -------------------------------------------------------------------

def wall_mask(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Маска стен и оценка толщины стены в пикселях."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    dark = (sat < 60) & (val < 140)
    if dark.sum() == 0:
        raise ValueError("на картинке нет тёмных малонасыщенных пикселей — это не план?")
    # основной тон стен — самый частый уровень яркости среди тёмных пикселей
    hist = np.bincount(val[dark].ravel(), minlength=256)
    peak = int(np.argmax(hist))
    mask = (dark & (np.abs(val.astype(int) - peak) <= 28)).astype(np.uint8)

    # открытие маленьким ядром: тонкие линии (дуги дверей, окна, мебель, текст) уходят,
    # самые тонкие перегородки (~0,1 м) остаются
    k = max(3, int(round(0.004 * max(img.shape[:2]))) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))

    # оставить только крупные куски (стены квартиры), выкинуть компас, значки, текст
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        raise ValueError("стены не найдены")
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(areas.max() * 0.02, k * k * 16)
    mask = keep[lab].astype(np.uint8)
    # типичная толщина стены: для тонких вытянутых фигур площадь ≈ длина × t, периметр ≈ 2 × длина
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours)
    t = 2 * float(mask.sum()) / max(perim, 1.0)
    return mask, t


def mask_to_polygons(mask: np.ndarray, simplify_px: float) -> list[Polygon]:
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[Polygon] = []
    if hier is None:
        return polys
    hier = hier[0]
    for i, c in enumerate(contours):
        if hier[i][3] != -1 or len(c) < 3:
            continue  # внутренние контуры обработаем как дыры
        holes = []
        j = hier[i][2]
        while j != -1:
            if len(contours[j]) >= 3:
                holes.append(contours[j][:, 0, :].astype(float))
            j = hier[j][0]
        p = Polygon(c[:, 0, :].astype(float), holes).buffer(0)
        for part in _parts(p.simplify(simplify_px)):
            if part.area > 0:
                polys.append(part)
    return polys


# --- 3. проёмы -----------------------------------------------------------------------

@dataclass
class _Gap:
    a: tuple[float, float]
    b: tuple[float, float]
    t: float


def find_gaps(segs, walls_geom, t: float) -> list[_Gap]:
    """Промежутки между торцом стены и следующей стеной на её оси."""
    gaps: list[_Gap] = []
    rects = [rect_along(a, b, th) for a, b, th in segs]
    for idx, (a, b, th) in enumerate(segs):
        L = math.dist(a, b)
        if L < 1e-6:
            continue
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        others = unary_union([r for j, r in enumerate(rects) if j != idx])
        for end, sign in ((b, 1), (a, -1)):
            ax_dx, ax_dy = ux * sign, uy * sign
            # торец свободен, только если концевой кусок стены не лежит в другой стене
            # (на Т-стыке конец перегородки — на дальней грани перпендикулярной стены)
            cap_len = min(L, max(th, 0.5 * t))
            cap = rect_along((end[0] - ax_dx * cap_len, end[1] - ax_dy * cap_len), end, th * 0.8)
            if not others.is_empty and cap.intersection(others).area > 0.4 * cap.area:
                continue
            best = None
            # вдоль оси стены — окна и проёмы между двумя торцами;
            # поперёк — дверь, когда стена обрывается у самой двери, а косяк — соседняя стена
            for dx, dy, along in ((ax_dx, ax_dy, True), (-ax_dy, ax_dx, False), (ax_dy, -ax_dx, False)):
                if along:
                    origin = end
                else:  # поперечный луч выходит из боковой грани у самого торца
                    back = (end[0] - ax_dx * th / 2, end[1] - ax_dy * th / 2)
                    origin = (back[0] + dx * th / 2, back[1] + dy * th / 2)
                start = (origin[0] + dx * 1.0, origin[1] + dy * 1.0)
                far = (origin[0] + dx * 20 * t, origin[1] + dy * 20 * t)
                hit = LineString([start, far]).intersection(walls_geom)
                if hit.is_empty:
                    continue
                d = min(Point(start).distance(g) for g in getattr(hit, "geoms", [hit]))
                if d < (1.5 if along else 2.5) * t:
                    continue
                stop = (start[0] + dx * d, start[1] + dy * d)
                # напротив — торец стены на той же оси (окно, широкий проём)
                # или грань перпендикулярной стены (дверь у угла: не шире ~6 толщин)
                facing_end = along and any(
                    abs((sb[0] - sa[0]) * dy - (sb[1] - sa[1]) * dx) < 0.09 * math.dist(sa, sb)
                    and min(math.dist(stop, sa), math.dist(stop, sb)) <= max(t, sth)
                    for j, (sa, sb, sth) in enumerate(segs) if j != idx and math.dist(sa, sb) > 0
                )
                if not facing_end and d > 6 * t:
                    continue
                if best is None or d < best[0]:
                    best = (d, origin, stop)
            if best is not None:
                gaps.append(_Gap(a=best[1], b=best[2], t=th))
    # ложный проём: идёт вдоль стены в её толще или вплотную к ней
    near_walls = walls_geom.buffer(t * 0.5)
    gaps = [g for g in gaps
            if rect_along(g.a, g.b, g.t).intersection(near_walls).area
            <= 0.5 * rect_along(g.a, g.b, g.t).area]
    # дубли: два торца смотрят друг на друга
    uniq: list[_Gap] = []
    for g in gaps:
        mid = Point((g.a[0] + g.b[0]) / 2, (g.a[1] + g.b[1]) / 2)
        if any(Point((u.a[0] + u.b[0]) / 2, (u.a[1] + u.b[1]) / 2).distance(mid) < t for u in uniq):
            continue
        uniq.append(g)
    return uniq


def find_glazing(thin: np.ndarray, walls_px, t: float):
    """Остекление: длинные пары параллельных тонких линий (4–16 px между ними).

    Одиночная линия (край плиты, контур балкона) не считается: стеклопакет в чертеже всегда
    двойной. Полоса должна упираться в стены обоими концами и не идти вдоль стены — так
    отсекаются кровати, ванны и шкафы, тоже нарисованные двойными линиями.
    Возвращает полигоны полос остекления в пикселях.
    """
    L = max(int(4 * t), 20)
    bands = []  # по направлению отдельно: иначе угловое остекление без простенка сливается
    for horiz in (True, False):
        k = np.ones((1, L) if horiz else (L, 1), np.uint8)
        lines = cv2.morphologyEx(thin, cv2.MORPH_OPEN, k)
        if not lines.any():
            continue
        pair = np.zeros_like(lines)
        for d in range(4, 17):
            shifted = np.zeros_like(lines)
            if horiz:
                shifted[:-d] = lines[d:]
            else:
                shifted[:, :-d] = lines[:, d:]
            pair |= lines & shifted
        # закрашиваем полосу между линиями пары
        band = cv2.dilate(pair, np.ones((17, 1) if horiz else (1, 17), np.uint8), anchor=(0, 0))
        band = cv2.morphologyEx(band, cv2.MORPH_OPEN, k)
        bands += mask_to_polygons(band, simplify_px=1.0)
    near = walls_px.buffer(t * 0.75)
    cand = []  # (полоса, два торца)
    for p in bands:
        if p.area < 2 * t * t:
            continue
        rect = p.minimum_rotated_rectangle
        xs, ys = rect.exterior.coords.xy
        e = [((xs[i] + xs[i + 1]) / 2, (ys[i] + ys[i + 1]) / 2,
              math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1]))) for i in range(4)]
        ends = [Point(x, y) for x, y, _ in sorted(e, key=lambda v: v[2])[:2]]
        length = max(v[2] for v in e)
        if length < 3 * t or p.intersection(near).area > 0.5 * p.area:
            continue
        cand.append((p, ends))
    # угловое остекление — цепочка полос: торец может упираться в стену или в соседнюю
    # полосу; полоса держится, пока оба её торца на что-то опираются
    keep = list(range(len(cand)))
    changed = True
    while changed:
        changed = False
        for i in list(keep):
            others = [cand[j][0].buffer(t) for j in keep if j != i]
            if not all(near.contains(q) or any(o.contains(q) for o in others) for q in cand[i][1]):
                keep.remove(i)
                changed = True
    # замкнутая рамка (кровать, ковёр) тоже «опирается сама на себя»: цепочка остекления
    # должна стоять на стенах хотя бы двумя торцами
    groups: list[list[int]] = []
    for i in keep:
        hit = [gr for gr in groups if any(cand[i][0].buffer(t).intersects(cand[j][0]) for j in gr)]
        merged = [i] + [j for gr in hit for j in gr]
        groups = [gr for gr in groups if gr not in hit] + [merged]
    keep = [cand[i][0] for gr in groups
            if sum(near.contains(q) for i in gr for q in cand[i][1]) >= 2 for i in gr]
    return unary_union(keep) if keep else Polygon()


def _balcony_region(wall_mask: np.ndarray, thin: np.ndarray, at, outer, t: float, k: float):
    """Балкон снаружи контура: заливка от подписи до тонких линий и стен.

    Берём область от 0,4 до 15 м², примыкающую к квартире; иначе это фон за чертежом.
    Площадь на чертеже может не совпасть с подписью: балкон часто рисуют условно.
    """
    barrier = ((wall_mask > 0) | (cv2.dilate(thin, np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8)
    inside = np.zeros_like(barrier)
    cv2.fillPoly(inside, [np.array(outer.exterior.coords, np.int32)], 1)
    barrier |= inside
    h, w = barrier.shape
    x0, y0 = int(at[0]), int(at[1])
    best = None
    # подпись сама — тёмные пиксели; пробуем точки вокруг неё
    for dx, dy in ((-1.5 * t, 0), (1.5 * t, 0), (-3 * t, 0), (3 * t, 0), (0, -t), (0, t), (0, -2 * t), (0, 2 * t)):
        sx, sy = int(x0 + dx), int(y0 + dy)
        if not (0 <= sx < w and 0 <= sy < h) or barrier[sy, sx]:
            continue
        ff = barrier.copy()
        m_ = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(ff, m_, (sx, sy), 2)
        region = (ff == 2).astype(np.uint8)
        area = region.sum() * k * k / 1e6
        if 0.4 <= area <= 15.0 and (best is None or area > best[0]):
            best = (area, region)
    if best is None:
        return None
    region = cv2.morphologyEx(best[1], cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    polys = mask_to_polygons(region, simplify_px=max(1.0, t * 0.2))
    if not polys:
        return None
    poly = max(polys, key=lambda p: p.area)
    if poly.distance(outer) > 2 * t:
        return None
    return Polygon(poly.exterior).simplify(t * 0.2)


def _balcony_door(plan: Plan, thin: np.ndarray, balcony_px, k: float, width: float = 800):
    """Дверь на балкон внутри стеклопакета: 800 мм с того конца окна, где нарисована дуга.

    Окно остаётся (комната светлая), дверь ложится поверх его края — солвер оставит перед ней
    проход и не поставит туда стол или шкаф.
    """
    from ..geometry.core import opening_polygon, room_polygon

    bal = Polygon([(x * k, y * k) for x, y in balcony_px.exterior.coords]).buffer(400)
    for o in plan.openings:
        if o.kind != OpeningKind.window or not opening_polygon(plan, o).intersects(bal):
            continue
        L = math.dist(o.a, o.b)
        if L < width + 200:
            continue
        ux, uy = (o.b[0] - o.a[0]) / L, (o.b[1] - o.a[1]) / L
        mid = ((o.a[0] + o.b[0]) / 2, (o.a[1] + o.b[1]) / 2)
        nx, ny = -uy, ux
        if bal.contains(Point(mid[0] + nx * 600, mid[1] + ny * 600)):
            nx, ny = -nx, -ny  # внутрь квартиры
        host = next((r for r in plan.rooms if room_polygon(r).contains(Point(mid[0] + nx * 600, mid[1] + ny * 600))), None)
        if host is None:
            continue

        def ink(end, sign):
            # квадрат width×width внутри комнаты у конца окна, в пикселях
            ex, ey = end
            q = Polygon([(ex, ey), (ex + sign * ux * width, ey + sign * uy * width),
                         (ex + sign * ux * width + nx * width, ey + sign * uy * width + ny * width),
                         (ex + nx * width, ey + ny * width)])
            x0, y0, x1, y1 = (int(v / k) for v in q.bounds)
            return float(thin[max(0, y0):y1 + 1, max(0, x0):x1 + 1].sum())

        if ink(o.a, 1) >= ink(o.b, -1):
            a = o.a
            b = (o.a[0] + ux * width, o.a[1] + uy * width)
        else:
            a = o.b
            b = (o.b[0] - ux * width, o.b[1] - uy * width)
        left = (b[1] - a[1], a[0] - b[0])
        side = "left" if left[0] * nx + left[1] * ny > 0 else "right"
        n = sum(op.kind == OpeningKind.door for op in plan.openings) + 1
        return Opening(id=f"door{n}", kind=OpeningKind.door, a=(round(a[0], 1), round(a[1], 1)),
                       b=(round(b[0], 1), round(b[1], 1)), swing=Swing(hinge="a", side=side),
                       confidence=0.5)
    return None


def _contour_gaps(boundary, walls_px, gaps, segs, t: float, outer=None) -> list[_Gap]:
    """Участки контура квартиры, не закрытые стеной и не занятые уже найденными проёмами."""
    covered = unary_union([walls_px.buffer(t * 0.6)]
                          + [rect_along(g.a, g.b, g.t).buffer(t) for g in gaps])
    rest = boundary.difference(covered)
    ext = [th for a, b, th in segs if boundary.distance(Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)) < th]
    th = float(np.median(ext)) if ext else t
    out: list[_Gap] = []
    for piece in getattr(rest, "geoms", [rest]):
        if piece.is_empty or piece.length < 2.5 * t:
            continue
        # режем по изломам: угловое остекление — два окна, по одному на каждую сторону
        pts = list(piece.coords)
        runs, cur = [], [pts[0]]
        for i in range(1, len(pts)):
            cur.append(pts[i])
            if i + 1 < len(pts):
                d1 = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                d2 = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                n1, n2 = math.hypot(*d1), math.hypot(*d2)
                if n1 and n2 and (d1[0] * d2[0] + d1[1] * d2[1]) / (n1 * n2) < math.cos(math.radians(25)):
                    runs.append(cur)
                    cur = [pts[i]]
        runs.append(cur)
        for run in runs:
            a, b = run[0], run[-1]
            length = sum(math.dist(run[j], run[j + 1]) for j in range(len(run) - 1))
            # кусок должен быть почти прямым и не коротким
            if length < 2.5 * t or math.dist(a, b) < 0.9 * length:
                continue
            if outer is not None:
                # контур идёт по наружной кромке; окно ставим на середину стены, иначе
                # за остеклением комната (её граница — внутренняя линия стекла) окна не касается
                L = math.dist(a, b)
                nx, ny = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if not outer.contains(Point(mid[0] + nx * th, mid[1] + ny * th)):
                    nx, ny = -nx, -ny
                a = (a[0] + nx * th / 2, a[1] + ny * th / 2)
                b = (b[0] + nx * th / 2, b[1] + ny * th / 2)
            out.append(_Gap(a=a, b=b, t=th))
    return out


def classify_gap(gray_thin: np.ndarray, g: _Gap, exterior: bool, outer: Polygon | None = None):
    """Тип проёма по тонким линиям вокруг: дуга двери, рама окна или пусто.

    outer — контур квартиры, для проёмов, найденных на контуре: дуга снаружи — вход,
    дуга внутри — балконная дверь (для типа комнаты это окно), без дуги — окно.
    """
    h, w = gray_thin.shape
    L = math.dist(g.a, g.b)
    ux, uy = (g.b[0] - g.a[0]) / L, (g.b[1] - g.a[1]) / L
    nx, ny = -uy, ux

    def ink(poly: Polygon) -> tuple[float, Point | None]:
        x0, y0, x1, y1 = (int(max(0, v)) for v in poly.bounds)
        x1, y1 = min(w, x1 + 1), min(h, y1 + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0, None
        sub = gray_thin[y0:y1, x0:x1]
        poly_mask = np.zeros_like(sub)
        pts = np.array([[(x - x0, y - y0) for x, y in poly.exterior.coords]], np.int32)
        cv2.fillPoly(poly_mask, pts, 1)
        ys, xs = np.nonzero(sub & poly_mask)
        if len(xs) == 0:
            return 0.0, None
        return len(xs) / max(1.0, poly.area), Point(xs.mean() + x0, ys.mean() + y0)

    half = g.t / 2
    side = {}
    for s in (1, -1):
        ox, oy = nx * s, ny * s
        quad = Polygon([
            (g.a[0] + ox * half, g.a[1] + oy * half), (g.b[0] + ox * half, g.b[1] + oy * half),
            (g.b[0] + ox * (half + L), g.b[1] + oy * (half + L)),
            (g.a[0] + ox * (half + L), g.a[1] + oy * (half + L)),
        ])
        side[s] = (*ink(quad), quad)
    inside_gap, _ = ink(rect_along(g.a, g.b, g.t * 0.9))
    if outer is not None:
        # дугу ищем только снаружи: внутри у входа часто рисуют другие двери.
        # Плотность линий тут не годится — у окон снаружи нарисован балкон, — поэтому
        # проверяем саму четверть окружности радиусом в ширину проёма от каждой петли
        s_out = next((s for s in side if not outer.contains(side[s][2].centroid)), None)
        if s_out is not None:
            near = cv2.dilate(gray_thin, np.ones((7, 7), np.uint8))
            ox, oy = nx * s_out, ny * s_out
            # проём на контуре короче двери на зазор у стены (0.6 t с каждой стороны):
            # пробуем петлю и в конце проёма, и у самой стены
            cands = []
            for hinge, (px, py), (qx, qy) in (("a", g.a, g.b), ("b", g.b, g.a)):
                dx, dy = (qx - px) / L, (qy - py) / L
                for e1 in (0.0, 0.3 * g.t, 0.6 * g.t):
                    for e2 in (0.0, 0.3 * g.t, 0.6 * g.t):
                        cands.append((hinge, px - dx * e1, py - dy * e1, dx, dy, L + e1 + e2))
            for hinge, px, py, dx, dy, R in cands:
                hit = 0
                for k in range(1, 19):
                    th = math.radians(5 * k)
                    x = px + R * (math.cos(th) * dx + math.sin(th) * ox) + ox * half
                    y = py + R * (math.cos(th) * dy + math.sin(th) * oy) + oy * half
                    xi, yi = int(round(x)), int(round(y))
                    hit += 0 <= xi < w and 0 <= yi < h and near[yi, xi] > 0
                if hit >= 13:
                    left = (g.b[1] - g.a[1], g.a[0] - g.b[0])
                    is_left = (left[0] * ox + left[1] * oy) > 0
                    return OpeningKind.entrance, Swing(hinge=hinge, side="left" if is_left else "right")
        return OpeningKind.window, None

    if exterior and inside_gap > 0.04:
        return OpeningKind.window, None  # рама окна нарисована прямо в проёме
    best = max(side, key=lambda s: side[s][0])
    density, centroid, _ = side[best]
    if density > 0.02 and centroid is not None:
        # центроид четверти круга смещён к петле
        hinge = "a" if centroid.distance(Point(g.a)) < centroid.distance(Point(g.b)) else "b"
        # «left» — нормаль (by-ay, ax-bx), см. geometry.core.door_swing
        left = (g.b[1] - g.a[1], g.a[0] - g.b[0])
        is_left = (left[0] * nx * best + left[1] * ny * best) > 0
        kind = OpeningKind.entrance if exterior else OpeningKind.door
        return kind, Swing(hinge=hinge, side="left" if is_left else "right")
    if exterior:
        return OpeningKind.window, None  # окно без рамы встречается чаще, чем вход без двери
    return OpeningKind.passage, None


# --- OCR -----------------------------------------------------------------------------

_OCR = None


def read_area_labels(img: np.ndarray, balconies: list | None = None) -> list[tuple[float, float, float]]:
    """(x, y, м²) для всех числовых подписей. Нужен пакет rapidocr-onnxruntime.

    balconies — сюда добавляются (x, y) подписей с коэффициентом в скобках: так застройщик
    подписывает балконы и лоджии."""
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR()
    res, _ = _OCR(img)
    out = []
    for box_pts, text, score in res or []:
        m = NUM_RE.match(text.replace(" ", ""))
        if not m or float(score) < 0.5:
            continue
        val = float(m.group(1).replace(",", "."))
        if 0.8 <= val <= 120:
            xs = [p[0] for p in box_pts]
            ys = [p[1] for p in box_pts]
            out.append((sum(xs) / 4, sum(ys) / 4, val))
            if m.group(2) and balconies is not None:
                balconies.append((sum(xs) / 4, sum(ys) / 4))
    return out + _lone_digits(img, [(b, t) for b, t, c in res or [] if NUM_RE.match(t.replace(" ", ""))])


def _glyphs(dark: np.ndarray, box) -> list[tuple[int, int, int, int]]:
    """Цифры внутри рамки подписи: связные компоненты выше половины рамки, слева направо."""
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)) + 1, int(max(ys)) + 1
    n, _, st, _ = cv2.connectedComponentsWithStats(dark[y0:y1, x0:x1], 8)
    h = y1 - y0
    comps = [(x0 + st[i][0], y0 + st[i][1], st[i][2], st[i][3]) for i in range(1, n) if st[i][3] >= 0.4 * h]
    return sorted(comps)


def _lone_digits(img: np.ndarray, read: list) -> list[tuple[float, float, float]]:
    """Подписи-целые без дробной части («4»), которые детектор OCR пропускает.

    Образцы цифр берём из уже прочитанных подписей этого же плана (тот же шрифт), затем ищем
    одиночные пятна того же размера и сравниваем с образцами. Пятно рядом с другими знаками
    (скобки «(1)» у балкона, части слов) не берём.
    """
    if not read:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 110).astype(np.uint8)
    ink = 255 - gray.astype(np.float32)  # сравниваем полутона: у мелких цифр бинаризация шумит

    def glyph(x, y, w, h):
        return cv2.resize(ink[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1], (16, 24),
                          interpolation=cv2.INTER_AREA)

    templates: dict[str, list[np.ndarray]] = {}
    heights, boxes = [], []
    for box, text in read:
        digits = [ch for ch in text if ch.isdigit()]
        comps = _glyphs(dark, box)
        if len(comps) != len(digits):
            continue
        for ch, (x, y, w, h) in zip(digits, comps):
            templates.setdefault(ch, []).append(glyph(x, y, w, h))
            heights.append(h)
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    if not heights:
        return []
    H = float(np.median(heights))
    n, _, st, cen = cv2.connectedComponentsWithStats(dark, 8)
    cand = [i for i in range(1, n) if 0.85 * H <= st[i][3] <= 1.15 * H and st[i][2] <= 0.9 * st[i][3]
            and not any(b[0] - 2 <= cen[i][0] <= b[2] + 2 and b[1] - 2 <= cen[i][1] <= b[3] + 2 for b in boxes)]
    out = []
    for i in cand:
        x, y, w, h = st[i][:4]
        # одиночный знак: в полосе высотой H по сторонам на 0,8H нет других тёмных пикселей
        pad = int(0.8 * H)
        ring = dark[max(0, y - 2):y + h + 2, max(0, x - pad):x + w + pad].copy()
        ring[:, min(pad, x):min(pad, x) + w] = 0
        if ring.sum() > 0:
            continue
        g = glyph(x, y, w, h)
        best, score = None, 0.0
        for ch, ts in templates.items():
            for t_ in ts:
                a, b = g - g.mean(), t_ - t_.mean()
                d = float(np.sqrt((a * a).sum() * (b * b).sum()))
                c = float((a * b).sum() / d) if d else 0.0
                if c > score:
                    best, score = ch, c
        if best is not None and score > 0.85 and best != "0":
            out.append((float(cen[i][0]), float(cen[i][1]), float(best)))
    return out


# --- сборка ---------------------------------------------------------------------------

def recognize(path: str | Path, use_ocr: bool = True) -> Recognition:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    mask, t = wall_mask(img)
    polys = mask_to_polygons(mask, simplify_px=max(1.0, t * 0.15))
    walls_px = unary_union(polys)
    segs = polygons_to_segments(walls_px)  # толщина у наружных и внутренних стен разная
    notes: list[str] = []

    # тонкие линии = всё тёмное, что не стена
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    thin = ((hsv[..., 1] < 60) & (hsv[..., 2] < 200)).astype(np.uint8)
    thin[cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0] = 0

    balcony_at: list = []
    labels = read_area_labels(img, balcony_at) if use_ocr else []
    gaps = find_gaps(segs, walls_px, t)
    # ложные проёмы: косой (стены квартиры прямые; косой «проём» тянется от торца к случайному
    # углу) и широкий, проходящий через подпись площади — подпись стоит посреди комнаты
    def _plausible(g):
        dx, dy = g.b[0] - g.a[0], g.b[1] - g.a[1]
        if min(abs(dx), abs(dy)) > 0.17 * math.hypot(dx, dy):
            return False
        # обычная дверь (до 6 толщин стены) рядом с подписью маленькой комнаты — норма
        if math.hypot(dx, dy) <= 6 * t:
            return True
        line = LineString([g.a, g.b])
        return all(line.distance(Point(x, y)) > 1.2 * t for x, y, _ in labels)
    gaps = [g for g in gaps if _plausible(g)]
    closed = unary_union([walls_px] + [rect_along(g.a, g.b, g.t) for g in gaps])
    # контур квартиры: «заливаем» стены вместе с длинными окнами и балконными дверями,
    # которые не закрылись как проёмы, — морфологическим закрытием радиусом R
    # панорамное остекление в пол рисуют двойной тонкой линией без стены; если пролёт шире 2R,
    # закрытие его не перекрывает и контур срезает комнату по торцам простенков
    # Только для контура: в деление на комнаты остекление не идёт
    glazing = find_glazing(thin, walls_px, t)
    # полоса остекления может не дойти до стены на пару пикселей — расширяем, чтобы щель
    # не соединила комнату с улицей (иначе контур срежет её по хорде)
    shell = unary_union([closed, glazing.buffer(0.3 * t, join_style=2)]) if not glazing.is_empty else closed
    R = 10 * t
    # контур без остекления: окно комнаты на застеклённую лоджию для типа комнаты — всё равно окно
    hull0 = closed.buffer(R, join_style=2).buffer(-R, join_style=2)
    boundary0 = unary_union([Polygon(p.exterior) for p in _parts(hull0)]).boundary
    hull = shell.buffer(R, join_style=2).buffer(-R, join_style=2)
    footprint = unary_union([Polygon(p.exterior) for p in _parts(hull)])
    outer = max(_parts(footprint), key=lambda p: p.area)
    filled = unary_union([Polygon(p.exterior) for p in _parts(shell)])
    outer = outer.intersection(Polygon(max(_parts(unary_union(
        [filled, outer.buffer(-t)])), key=lambda p: p.area).exterior))
    # всё, что окружено стенами и остеклением, — внутри квартиры: закрытие у косых стен
    # (эркер, балкон углом) иногда отрезает угол комнаты хордой
    outer = max(_parts(unary_union([outer, max(_parts(filled), key=lambda p: p.area)])),
                key=lambda p: p.area)
    boundary = outer.exterior

    labels_in = [(x, y, a) for x, y, a in labels if outer.contains(Point(x, y))]

    # помещения: watershed по свободной площади, семена — подписи площадей в центрах комнат;
    # граница между соседними семенами ложится в самое узкое место — в дверной проём
    room_polys, seed_area, zones = _rooms_watershed(img.shape[:2], outer, closed, mask, labels_in, t)
    if not labels_in:
        notes.append("подписи площадей не найдены — помещения выделены только по проёмам")

    pairs = [(i, a) for i, a in seed_area.items()]
    ratios = [math.sqrt(a * 1e6 / room_polys[i].area) for i, a in pairs]
    if ratios:
        # масштаб, при котором с подписями совпадает больше всего помещений:
        # одна неверно найденная комната не должна сбивать масштаб всего плана
        def agree(kk):
            return sum(abs(room_polys[i].area * kk * kk / 1e6 - a) <= 0.05 * a for i, a in pairs)

        best = max(ratios, key=lambda kk: (agree(kk), -abs(kk - float(np.median(ratios)))))
        inliers = [r for r in ratios if abs(r - best) / best <= 0.03]
        k = float(np.median(inliers))
    else:
        k = 200.0 / t  # запасной вариант: стена ≈ 200 мм
        notes.append("нет подписей площадей — масштаб оценён по толщине стен, точность низкая")

    def pt(xy):
        return (round(xy[0] * k, 1), round(xy[1] * k, 1))

    walls: list[Wall] = []
    for i, (a, b, th) in enumerate(segs, 1):
        mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ext = min(boundary.distance(mid), boundary0.distance(mid)) < th
        walls.append(Wall(id=f"w{i}", a=pt(a), b=pt(b), thickness=round(th * k, 1),
                          position=WallPosition.exterior if ext else WallPosition.interior,
                          confidence=0.8))

    openings: list[Opening] = []
    counters: dict[str, int] = {}
    for g in gaps:
        mid = Point((g.a[0] + g.b[0]) / 2, (g.a[1] + g.b[1]) / 2)
        ext = min(boundary.distance(mid), boundary0.distance(mid)) < g.t
        kind, swing = classify_gap(thin, g, ext)
        # проём на стеклопакете — окно, даже если контур ушёл дальше, к краю плиты,
        # и линии балкона рядом похожи на дугу двери
        if not glazing.is_empty:
            r_ = rect_along(g.a, g.b, g.t)
            if r_.intersection(glazing).area > 0.3 * r_.area:
                kind, swing = OpeningKind.window, None
        counters[kind.value] = counters.get(kind.value, 0) + 1
        openings.append(Opening(id=f"{kind.value}{counters[kind.value]}", kind=kind,
                                a=pt(g.a), b=pt(g.b), swing=swing, confidence=0.7))
    # окна между простенками: на контуре квартиры участок без стены — это остекление
    # (или вход, если рядом дуга двери). Поиск «от торца до торца» такие окна пропускает,
    # когда наружная стена нарисована отдельными короткими простенками
    for g in _contour_gaps(boundary, walls_px, gaps, segs, t, outer):
        kind, swing = classify_gap(thin, g, True, outer)
        if kind == OpeningKind.entrance and any(o.kind == OpeningKind.entrance for o in openings):
            kind, swing = OpeningKind.window, None
        counters[kind.value] = counters.get(kind.value, 0) + 1
        openings.append(Opening(id=f"{kind.value}{counters[kind.value]}", kind=kind,
                                a=pt(g.a), b=pt(g.b), swing=swing, confidence=0.5))
        # у проёма на контуре своей стены нет (остекление, простенки рядом): добавляем
        # наружную стену-остекление, чтобы проём лежал в стене
        walls.append(Wall(id=f"wg{len(walls) + 1}", a=pt(g.a), b=pt(g.b),
                          thickness=round(g.t * k, 1), position=WallPosition.exterior, confidence=0.5))
    entrances = [o for o in openings if o.kind == OpeningKind.entrance]
    if len(entrances) > 1:
        # вход один; дугу «входа» в окне комнаты дают линии балкона. Настоящий вход ведёт
        # в самое маленькое помещение — прихожую
        def room_area_at(o):
            mid = Point((o.a[0] + o.b[0]) / 2 / k, (o.a[1] + o.b[1]) / 2 / k)
            near = [rp for rp in room_polys if rp.distance(mid) < 2 * t]
            return min((rp.area for rp in near), default=float("inf"))
        keep = min(entrances, key=room_area_at)
        for o in entrances:
            if o is not keep:
                o.kind, o.swing = OpeningKind.window, None
                notes.append(f"{o.id}: второй «вход» ведёт в комнату — считаем окном")
    if not any(o.kind == OpeningKind.entrance for o in openings):
        notes.append("входная дверь не найдена")

    label_of = dict(seed_area)
    zone_rooms = []
    for i, parts in zones.items():
        area = room_polys[i].area * k * k / 1e6
        total = sum(parts)
        own = seed_area.get(i)
        own_ok = own is not None and abs(area - own) <= 0.10 * own
        if abs(area - total) <= 0.10 * total and not own_ok:
            label_of[i] = round(total, 2)
            zone_rooms.append(i)
    rooms: list[Room] = []
    for i, p in enumerate(room_polys):
        poly = Polygon(p.exterior).simplify(t * 0.2)
        coords = [pt(c) for c in list(poly.exterior.coords)[:-1]]
        # обрывок без подписи меньше 1 м² — полоса между стеклом и краем плиты, не помещение
        if label_of.get(i) is None and p.area * k * k < 1e6:
            continue
        if i in zone_rooms:
            notes.append(f"r{i + 1}: подписи " + " + ".join(f"{z:g}" for z in zones[i])
                         + " в одном помещении — зоны открытой планировки")
        rooms.append(Room(id=f"r{i + 1}", type=RoomType.other, polygon=coords,
                          label_area_m2=label_of.get(i), confidence=0.7))

    plan = Plan(walls=walls, openings=openings, rooms=rooms,
                source=PlanSource(kind="recognized", ref=Path(path).name, mm_per_px=round(k, 3)))
    # две подписи-зоны в комнате с окном — открытая кухня-гостиная; такая комната одна: самая большая
    from ..geometry.core import opening_polygon, room_polygon

    win = [opening_polygon(plan, o).buffer(80) for o in openings if o.kind == OpeningKind.window]
    # строго: ровно две зоны — жилая от 10 м² и кухонная 3–12 м². Если распознавание пропустило
    # стену, в одну область попадают санузел с прихожей или спальня с санузлом — их не трогаем
    cand = [i for i in zone_rooms
            if len(zones[i]) == 2 and max(zones[i]) >= 10 and 3 <= min(zones[i]) <= 12
            and any(room_polygon(rooms[i]).intersects(w) for w in win)]
    if cand:
        best = max(cand, key=lambda i: room_polys[i].area)
        rooms[best].type, rooms[best].confidence = RoomType.kitchen_living, 0.5

    # варочная панель на плане → кухня и примерное место вентканала (для вытяжки)
    from .symbols import find_hobs

    for n, (hx, hy, _) in enumerate(find_hobs(img, t), 1):
        at = (round(hx * k, 1), round(hy * k, 1))
        host = next((r for r in rooms if room_polygon(r).buffer(300).contains(Point(at))), None)
        # в помещении меньше 5 м² «плита» — это почти всегда ванна или раковина
        if host is None or room_polygon(host).area < 5e6:
            continue
        plan.fixtures.append(Fixture(id=f"vent{n}", kind=FixtureKind.vent, at=at, inferred=True))
        notes.append(f"{host.id}: найдена плита — кухня, вентканал рядом (угадан)")
        if host.type == RoomType.other:
            area = room_polygon(host).area / 1e6
            host.type = RoomType.kitchen if area <= 14 else RoomType.kitchen_living
            host.confidence = 0.6
    for bx, by in balcony_at:
        at = Point(bx * k, by * k)
        host = next((r for r in plan.rooms if room_polygon(r).contains(at)), None)
        if host is not None and host.type == RoomType.other:
            host.type, host.confidence = RoomType.balcony, 0.8
            notes.append(f"{host.id}: подпись с коэффициентом — балкон или лоджия")
        elif host is None:
            # балкон снаружи контура: его ограничивают одиночные тонкие линии, не стены
            poly = _balcony_region(mask, thin, (bx, by), outer, t, k)
            if poly is not None:
                val = next((a for x, y, a in labels if math.dist((x, y), (bx, by)) < 2), None)
                rid = f"r{len(plan.rooms) + 1}"
                # площадь не сверяем: балкон на маркетинговом плане рисуют условно
                plan.rooms.append(Room(id=rid, type=RoomType.balcony, confidence=0.7,
                                       polygon=[pt(c) for c in list(poly.exterior.coords)[:-1]]))
                notes.append(f"{rid}: балкон за остеклением (подпись {val:g} м² с коэффициентом)")
                door = _balcony_door(plan, thin, poly, k)
                if door is not None:
                    plan.openings.append(door)
                    notes.append(f"{door.id}: дверь на балкон — место перед ней не занимаем")
    from ..geometry.room_types import infer_room_types

    infer_room_types(plan)  # грубая догадка по геометрии; позже — VLM
    return Recognition(plan=plan, image_size=(img.shape[1], img.shape[0]), mm_per_px=k,
                       labels=labels, wall_px=t, notes=notes)


def _rooms_watershed(shape, outer: Polygon, closed, wall_mask_px: np.ndarray, labels, t: float):
    """Помещения как области watershed. Возвращает полигоны и {индекс: подписанная площадь}."""
    h, w = shape
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.array(outer.exterior.coords, np.int32)], 1)
    for hole in outer.interiors:
        cv2.fillPoly(inside, [np.array(hole.coords, np.int32)], 0)
    walls = wall_mask_px.copy()
    # закрытые проёмы тоже считаем стеной: они помогают разделить комнаты
    for g in _parts(closed):
        layer = np.zeros((h, w), np.uint8)
        cv2.fillPoly(layer, [np.array(g.exterior.coords, np.int32)], 1)
        for hole in g.interiors:
            cv2.fillPoly(layer, [np.array(hole.coords, np.int32)], 0)
        walls |= layer
    free = (inside & (1 - walls)).astype(np.uint8)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    markers = np.zeros((h, w), np.int32)
    seeds = []
    for x, y, a in labels:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h and free[yi, xi]:
            seeds.append(a)
            cv2.circle(markers, (xi, yi), max(2, int(t / 3)), len(seeds) + 1, -1)
    markers[free == 0] = 0
    # области без подписи (кладовые, коридоры без площади) — свои семена в центрах
    n_cc, cc = cv2.connectedComponents(free)
    for cid in range(1, n_cc):
        region = cc == cid
        if region.sum() < (4 * t) ** 2 or (markers[region] > 0).any():
            continue
        dist = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        yi, xi = np.unravel_index(np.argmax(dist), dist.shape)
        seeds.append(None)
        cv2.circle(markers, (int(xi), int(yi)), max(2, int(t / 3)), len(seeds) + 1, -1)
    from skimage.segmentation import watershed

    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    markers = watershed(-dist, markers, mask=free.astype(bool))

    _merge_zones(markers, free, seeds, t)

    polys, seed_area, zones = [], {}, {}
    for sid, area in enumerate(seeds, start=2):
        region = ((markers == sid) & (free == 1)).astype(np.uint8)
        if region.sum() < (2 * t) ** 2:
            continue
        cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        if len(cnt) < 3:
            continue
        poly = Polygon(cnt[:, 0, :].astype(float)).buffer(0)
        poly = max(_parts(poly), key=lambda p: p.area) if not isinstance(poly, Polygon) else poly
        own, absorbed = area
        if own is not None:
            seed_area[len(polys)] = own
        if absorbed:
            zones[len(polys)] = ([own] if own is not None else []) + absorbed
        polys.append(poly)
    return polys, seed_area, zones


def _merge_zones(markers: np.ndarray, free: np.ndarray, seeds: list, t: float) -> None:
    """Крохотная область watershed → в соседа с самой длинной общей границей. Меняет markers и seeds.

    Застройщик подписывает зоны открытой планировки отдельно (кухонная зона 5,8 и гостиная 13,3
    через пунктир). Семя маленькой зоны у стены вырастает в щель меньше (2t)², раньше её
    выбрасывали, и в комнате оставалась «дыра», похожая на перегородку. Теперь пиксели щели
    отходят соседу, а её подпись запоминается как зона: seeds[i] = (своя, [поглощённые]).
    Сложить ли подписи, решает recognize(): только если сумма сходится с площадью контура."""
    k3 = np.ones((3, 3), np.uint8)
    for i, s_ in enumerate(seeds):
        seeds[i] = (s_, [])
    changed = True
    while changed:
        changed = False
        for a in range(2, len(seeds) + 2):
            region = markers == a
            size = int(region.sum())
            if size == 0 or size >= (2 * t) ** 2:
                continue
            ring = cv2.dilate(region.astype(np.uint8), k3).astype(bool) & ~region
            nb = markers[ring]
            nb = nb[(nb >= 2) & (nb != a)]
            if nb.size == 0:
                continue
            b = int(np.bincount(nb).argmax())
            markers[region] = b
            own_a, abs_a = seeds[a - 2]
            own_b, abs_b = seeds[b - 2]
            seeds[b - 2] = (own_b, abs_b + ([own_a] if own_a is not None else []) + abs_a)
            seeds[a - 2] = (None, [])
            changed = True


def area_agreement(plan: Plan, tol: float = 0.05) -> tuple[int, int]:
    """Сколько помещений с подписью совпали по площади (в пределах tol) — из скольких."""
    from ..geometry.core import room_area_m2

    labelled = [r for r in plan.rooms if r.label_area_m2]
    ok = sum(abs(room_area_m2(r) - r.label_area_m2) / r.label_area_m2 <= tol for r in labelled)
    return ok, len(labelled)
