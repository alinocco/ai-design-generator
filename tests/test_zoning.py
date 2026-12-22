"""Зонировщик: кухня у вентканала, гостиная в другом конце, ТВ не у гарнитура."""

import pytest

pytest.importorskip("ortools")

from aidesign.geometry.core import item_polygon  # noqa: E402
from aidesign.geometry.zoning import room_zones  # noqa: E402
from aidesign.schemas import Fixture, FixtureKind, Plan, PlanSource, Room, RoomType, Wall  # noqa: E402
from aidesign.solver import generate_layout  # noqa: E402


def _studio(vent_at):
    """Кухня-гостиная 8×4 м, окно не задаём — якорь только вентканал."""
    w = 200
    walls = [
        Wall(id="n", a=(0, 0), b=(8000, 0), thickness=w),
        Wall(id="s", a=(0, 4000), b=(8000, 4000), thickness=w),
        Wall(id="w", a=(0, 0), b=(0, 4000), thickness=w),
        Wall(id="e", a=(8000, 0), b=(8000, 4000), thickness=w),
    ]
    room = Room(id="r1", type=RoomType.kitchen_living,
                polygon=[(100, 100), (7900, 100), (7900, 3900), (100, 3900)])
    return Plan(walls=walls, rooms=[room], source=PlanSource(kind="manual"),
                fixtures=[Fixture(id="v", kind=FixtureKind.vent, at=vent_at)])


@pytest.mark.parametrize("vent, kitchen_left", [((400, 400), True), ((7600, 3600), False)])
def test_kitchen_zone_follows_vent(vent, kitchen_left):
    plan = _studio(vent)
    zones, why = room_zones(plan, plan.rooms[0])
    kinds = {z.kind: z for z in zones}
    assert why == "вентканал" and kinds["kitchen"].axis == "x"
    assert (kinds["kitchen"].hi <= kinds["living"].lo) == kitchen_left


def _gap(a, b):
    return max(a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3], 0)


def test_tv_and_sofa_stay_out_of_kitchen():
    plan = _studio((400, 400))
    res = generate_layout(plan, time_limit=5)
    it = {i.type: i for i in res.layout.items}
    run = item_polygon(it["kitchen_run"]).bounds
    for t in ("tv_stand", "sofa"):
        assert t in it, res.unplaced
        assert _gap(item_polygon(it[t]).bounds, run) >= 600, t


def test_no_zones_outside_kitchen_living():
    plan = _studio((400, 400))
    plan.rooms[0].type = RoomType.living
    assert room_zones(plan, plan.rooms[0]) == ([], "")
