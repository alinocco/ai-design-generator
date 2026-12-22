"""Кухня: гарнитур от стены, мойка и плита по правилам, угол, холодильник."""

import pytest

pytest.importorskip("ortools")

from aidesign.geometry.kitchen import GAP_SINK_HOB, _layout_run, kitchen_parts  # noqa: E402
from aidesign.schemas import Fixture, FixtureKind, Plan, PlanSource, Room, RoomType, Wall  # noqa: E402
from aidesign.solver import generate_layout  # noqa: E402


def _mods(mods):
    return {m.kind: m for m in mods}


def test_sink_hob_gap_and_hob_under_vent():
    m = _mods(_layout_run(3000, hob_at=1500, sink_side=-1, fridge_side=1))
    assert m["hob"].u0 == 1500
    assert m["hob"].u0 - m["sink"].u1 >= GAP_SINK_HOB
    assert sum(x.u1 - x.u0 for x in _layout_run(3000, 1500, -1, 1) if x.kind == "worktop") >= 900


def test_hob_stays_near_vent_by_moving_sink_to_other_side():
    # вентканал у самого начала: мойку ставим правее плиты, а не уводим плиту
    m = _mods(_layout_run(2400, hob_at=0, sink_side=-1, fridge_side=-1))
    assert m["hob"].u0 == 300 and m["sink"].u0 > m["hob"].u1


def test_too_short_run_has_no_layout():
    assert _layout_run(1200, None, -1, 1) is None


def _kitchen(w, h, vent):
    walls = [Wall(id="n", a=(0, 0), b=(w, 0), thickness=200), Wall(id="s", a=(0, h), b=(w, h), thickness=200),
             Wall(id="w", a=(0, 0), b=(0, h), thickness=200), Wall(id="e", a=(w, 0), b=(w, h), thickness=200)]
    room = Room(id="r1", type=RoomType.kitchen, polygon=[(100, 100), (w - 100, 100), (w - 100, h - 100), (100, h - 100)])
    return Plan(walls=walls, rooms=[room], source=PlanSource(kind="manual"),
                fixtures=[Fixture(id="v", kind=FixtureKind.vent, at=vent)])


def test_kitchen_starts_from_wall_with_fridge_and_worktop():
    plan = _kitchen(3400, 3000, (400, 400))
    res = generate_layout(plan, time_limit=5)
    items = {i.type: i for i in res.layout.items}
    run = items["kitchen_run"]
    assert "fridge" in items
    parts = kitchen_parts(plan, res.layout)[run.id]
    kinds = [m.kind for m in parts.modules]
    assert "sink" in kinds and "hob" in kinds
    corner = [i for i in res.layout.items if i.type == "kitchen_corner"]
    extra = sum(kitchen_parts(plan, res.layout)[c.id].worktop() for c in corner)
    assert parts.worktop() + extra >= 900
    assert parts.upper and parts.hood  # верхние шкафы и вытяжка над плитой
