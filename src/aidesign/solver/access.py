"""Bounded search along wet-room walls, verified by the same independent critic."""

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union

from ..catalog import CATALOG, COMPACT_SIZES
from ..geometry.clearance import check_layout
from ..geometry.core import item_polygon, room_polygon
from ..schemas import Item, Layout, Rule
from .room import DEFAULT_RISER_RADIUS, _blocked_geometry, _wall_edges

WET_TYPES = {"toilet", "shower", "bathtub", "sink", "washer"}


@dataclass
class Candidate:
    item: Item
    body: tuple
    zone: tuple


def _bounds(x, y, w, d, rotation, extra=0):
    dx, dy = {0: (0, 1), 90: (-1, 0), 180: (0, -1), 270: (1, 0)}[rotation]
    a, b = (w, d) if rotation in (0, 180) else (d, w)
    return (
        x - a / 2 + min(0, dx * extra),
        y - b / 2 + min(0, dy * extra),
        x + a / 2 + max(0, dx * extra),
        y + b / 2 + max(0, dy * extra),
    )


def _compatible(a, b):
    # The service rectangles may overlap each other, never a body.
    def separate(u, v):
        return (
            (u[:, None, 2] <= v[None, :, 0])
            | (v[None, :, 2] <= u[:, None, 0])
            | (u[:, None, 3] <= v[None, :, 1])
            | (v[None, :, 3] <= u[:, None, 1])
        )

    return separate(
        np.array([c.zone for c in a]), np.array([c.body for c in b])
    ) & separate(np.array([c.body for c in a]), np.array([c.zone for c in b]))


def repair(plan, rid, requests, old, fixed, constraints, avoid, compact=False):
    """Preserve required and present requests. Never relax a geometric threshold."""
    if avoid or any(
        c.rule
        not in (
            Rule.require,
            Rule.exclude,
            Rule.keep,
            Rule.not_in_swing,
            Rule.against_wall,
            Rule.min_clearance,
        )
        for c in constraints
    ):
        return None
    existing = {i.id: i for i in old.items}
    needs = [q for q in requests if q.required or f"{rid}_{q.key}" in existing]
    if not 1 <= len(needs) <= 4 or any(
        t not in WET_TYPES for q in needs for t in q.alternatives
    ):
        return None
    room = room_polygon(plan.room(rid))
    edges = _wall_edges(room)
    hard, approach = _blocked_geometry(plan, rid, room)
    lower = unary_union(
        [room_polygon(r) for r in plan.below_rooms if r.type in ("bedroom", "living")]
    )
    allowed = room.difference(hard)
    base = allowed.difference(approach).difference(lower)
    shapely.prepare(allowed)
    shapely.prepare(base)
    risers = [
        f.at
        for f in plan.fixtures
        if f.kind in ("water_riser", "sewer_riser") and room.distance(Point(f.at)) < 300
    ]
    excluded = {c.subject for c in constraints if c.rule == Rule.exclude}

    def clearance(t):
        return max(
            [CATALOG[t].clear_front]
            + [
                int(c.params["mm"])
                for c in constraints
                if c.rule == Rule.min_clearance and c.subject == t
            ]
        )

    pool = []
    for req in needs:
        key = f"{rid}_{req.key}"
        variants = []
        for typ in req.alternatives:
            if typ in excluded:
                continue
            for w, d in CATALOG[typ].sizes + (
                COMPACT_SIZES.get(typ, ()) if compact else ()
            ):
                for rot, segments in edges.items():
                    for axis, wall, start, end in segments:
                        lo, hi = start + w / 2, end - w / 2
                        if hi < lo:
                            continue
                        # Include both ends even if the grid does not divide the span.
                        positions = np.linspace(
                            lo, hi, min(101, int(np.ceil((hi - lo) / 25)) + 1)
                        )
                        offset = (1 if rot in (0, 270) else -1) * (d / 2 + 1)
                        for pos in positions:
                            x, y = (
                                (pos, wall + offset)
                                if axis == "h"
                                else (wall + offset, pos)
                            )
                            x, y = round(float(x), 1), round(float(y), 1)
                            if (
                                risers
                                and min(
                                    max(abs(x - rx), abs(y - ry)) for rx, ry in risers
                                )
                                > DEFAULT_RISER_RADIUS
                            ):
                                continue
                            body = _bounds(x, y, w, d, rot)
                            zone = _bounds(x, y, w, d, rot, clearance(typ))
                            variants.append((typ, w, d, rot, x, y, body, zone))
        if not variants:
            return None
        mask = shapely.covers(base, shapely.box(*np.array([v[6] for v in variants]).T))
        mask &= shapely.covers(
            allowed, shapely.box(*np.array([v[7] for v in variants]).T)
        )
        choices = []
        for idx in np.flatnonzero(mask):
            typ, w, d, rot, x, y, body, zone = variants[idx]
            item = Item(id=key, type=typ, room=rid, w=w, d=d, x=x, y=y, rotation=rot)
            choices.append(Candidate(item, body, zone))
        if fixed and choices:
            locked = [
                Candidate(
                    i,
                    item_polygon(i).bounds,
                    _bounds(
                        i.x,
                        i.y,
                        i.w,
                        i.d,
                        i.rotation,
                        clearance(i.type) if i.type in CATALOG else 0,
                    ),
                )
                for i in fixed
            ]
            choices = [
                c
                for c, valid in zip(choices, _compatible(choices, locked).all(axis=1))
                if valid
            ]
        if not choices:
            return None
        # Детерминированное чередование разных стен вместо перебора соседних
        # сдвигов одного предмета до исчерпания лимита.
        center = room.centroid
        choices.sort(
            key=lambda c: (
                c.item.w * c.item.d,
                -((c.item.x - center.x) ** 2 + (c.item.y - center.y) ** 2),
            )
        )
        np.random.default_rng(42).shuffle(choices)
        pool.append(choices[:1500])
    pool.sort(key=len)
    links = {
        (i, j): _compatible(pool[i], pool[j])
        for i in range(len(pool))
        for j in range(i + 1, len(pool))
    }

    def search(selected):
        j = len(selected)
        if j == len(pool):
            yield [pool[k][idx].item for k, idx in enumerate(selected)]
            return
        mask = np.ones(len(pool[j]), dtype=bool)
        for k, idx in enumerate(selected):
            mask &= links[k, j][idx]
        for idx in np.flatnonzero(mask):
            yield from search(selected + [idx])

    for n, trial in enumerate(search([])):
        if n >= 400:
            break
        if not check_layout(plan, Layout(items=fixed + trial)):
            return trial
    return None
