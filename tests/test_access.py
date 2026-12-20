from pathlib import Path

import pytest

from aidesign.agents.audit import inspect_state, report_for
from aidesign.agents.norms import review
from aidesign.catalog import program_for
from aidesign.geometry.clearance import check_layout
from aidesign.geometry.core import room_area_m2
from aidesign.schemas import Item, Layout, Opening, Plan, ProjectState, Room
from aidesign.solver.access import repair
from aidesign.solver.room import RoomResult


def test_repair_exact_route():
    room = Room(
        id="a", type="bathroom", polygon=[(0, 0), (2216, 0), (2216, 1260), (0, 1260)]
    )
    p = Plan(
        rooms=[room],
        openings=[Opening(id="d", kind="door", a=(2328, 255), b=(2328, 1260))],
    )
    old = RoomResult(
        "a",
        [
            Item(
                id="a_bath",
                room="a",
                type="shower",
                x=405,
                y=428,
                w=800,
                d=800,
                rotation=270,
            ),
            Item(
                id="a_toilet",
                room="a",
                type="toilet",
                x=280,
                y=1015,
                w=360,
                d=550,
                rotation=270,
            ),
            Item(
                id="a_sink",
                room="a",
                type="sink",
                x=1355,
                y=1078,
                w=400,
                d=350,
                rotation=180,
            ),
        ],
    )
    assert any(i.code == "no_passage" for i in check_layout(p, Layout(items=old.items)))
    reqs = program_for(room.type, room_area_m2(room))
    fixed = repair(p, "a", reqs, old, [], [], [], True)
    assert fixed and {i.id for i in fixed} == {i.id for i in old.items}
    assert not check_layout(p, Layout(items=fixed), min_passage=600)
    assert repair(p, "a", reqs, old, [], [], old.items, True) is None


def test_snapshot_replay():
    root = Path(__file__).parents[1]
    cases = list((root / "out/replay/after").glob("resplan*.json"))
    if not cases:
        pytest.skip("Optional ResPlan snapshots are distributed with ZIP")
    assert len(cases) == 12
    before = 0
    for path in cases:
        plan = Plan.model_validate_json(
            (root / "data/resplan" / path.name).read_bytes()
        )
        old = Layout.model_validate_json((root / "out/replay" / path.name).read_bytes())
        new = Layout.model_validate_json(path.read_bytes())
        before += sum(i.code == "no_passage" for i in check_layout(plan, old))
        assert not check_layout(plan, new)
        assert {i.id for i in old.items} <= {i.id for i in new.items}
    assert before == 5


def test_climate_and_uncertainty(demo_plan):
    demo_plan.ceiling_mm = 2600
    assert "climate_unknown" in {i.code for i in review(demo_plan, Layout())}
    demo_plan.climate = "cold"
    assert "low_ceiling" in {i.code for i in review(demo_plan, Layout())}
    demo_plan.climate = "standard"
    assert "low_ceiling" not in {i.code for i in review(demo_plan, Layout())}


def test_missing_door_not_success(demo_state):
    demo_state.plan.openings = []
    report = report_for(demo_state)
    assert report["incomplete"]
    assert all(
        r["Подход от двери"] == "Не проверено"
        for r in report["rooms"]
        if r["Предметов"]
    )
    assert "unknown_entry" in {i.code for i in inspect_state(demo_state)}


def test_conflicting_stove(demo_plan):
    kitchen = demo_plan.room("r1")
    kitchen.electric_stove = True
    assert "unknown_gas" not in {i.code for i in review(demo_plan, Layout())}
    kitchen.burners = 3
    assert "stove_conflict" in {i.code for i in review(demo_plan, Layout())}


def test_report_preserves_unknowns(demo_plan):
    s = ProjectState(plan=demo_plan, project_id="example", layout=Layout())
    report = report_for(s)
    assert report["incomplete"] and report["counts"]["Нет данных"] > 0
    assert any(
        i["code"] == "unknown_below" and "Загрузите" in i["action"]
        for i in report["issues"]
    )


def test_open_boundary_needs_continuous_route():
    from aidesign.geometry.clearance import open_access

    p = Plan(
        rooms=[
            Room(
                id="a",
                type="living",
                polygon=[(0, 0), (3000, 0), (3000, 3000), (0, 3000)],
            ),
            Room(
                id="b",
                type="kitchen",
                polygon=[(3002, 0), (6000, 0), (6000, 3000), (3002, 3000)],
            ),
        ],
        openings=[Opening(id="d", kind="door", a=(0, 1000), b=(0, 2000))],
    )
    layout = Layout(
        items=[
            Item(
                id="desk",
                type="desk",
                room="b",
                w=1200,
                d=600,
                x=5000,
                y=1800,
                rotation=0,
            )
        ]
    )
    assert open_access(p, layout, "b")
    layout.items.append(
        Item(
            id="wall_unit",
            type="wardrobe",
            room="a",
            w=600,
            d=2800,
            x=2400,
            y=1500,
            rotation=0,
        )
    )
    assert not open_access(p, layout, "b")
