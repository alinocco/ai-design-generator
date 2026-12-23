"""Правила здравого смысла в расстановке: вытяжка, диван напротив ТВ, окна, плита на плане."""

import numpy as np
import pytest

pytest.importorskip("ortools")

from aidesign.geometry.core import item_polygon, opening_polygon  # noqa: E402
from aidesign.schemas import Fixture, FixtureKind, OpeningKind  # noqa: E402
from aidesign.solver import generate_layout  # noqa: E402
from aidesign.solver.room import NOT_BY_WINDOW, OPPOSITE, VENT_RADIUS  # noqa: E402


@pytest.fixture(scope="module")
def demo_layout(demo_plan_module):
    return generate_layout(demo_plan_module, time_limit=5)


@pytest.fixture(scope="module")
def demo_plan_module():
    from pathlib import Path

    from aidesign.schemas import Plan

    p = Path(__file__).resolve().parents[1] / "data" / "demo" / "demo_48.json"
    return Plan.model_validate_json(p.read_text(encoding="utf-8"))


def test_sofa_faces_tv(demo_layout):
    items = {i.type: i for i in demo_layout.layout.items}
    s, t = items["sofa"], items["tv_stand"]
    assert t.rotation == OPPOSITE[s.rotation]
    along = {0: t.y - s.y, 180: s.y - t.y, 90: s.x - t.x, 270: t.x - s.x}[s.rotation]
    across = abs(t.x - s.x) if s.rotation in (0, 180) else abs(t.y - s.y)
    assert 1800 - 50 <= along <= 4500 + 50 and across <= 400 + 50


def test_kitchen_run_near_vent(demo_plan_module, demo_layout):
    vents = [f for f in demo_plan_module.fixtures if f.kind == FixtureKind.vent]
    run = next(i for i in demo_layout.layout.items if i.type == "kitchen_run")
    box = item_polygon(run).bounds
    vx, vy = vents[0].at
    dx = max(box[0] - vx, 0, vx - box[2])
    dy = max(box[1] - vy, 0, vy - box[3])
    assert max(dx, dy) <= VENT_RADIUS + 50


def test_vent_moves_kitchen(demo_plan_module):
    """Вентканал в другом углу кухни-гостиной — гарнитур идёт за ним."""
    plan = demo_plan_module.model_copy(deep=True)
    kl = next(r for r in plan.rooms if r.type.value == "kitchen_living")
    xs, ys = zip(*kl.polygon)
    corner = (max(xs) - 300, min(ys) + 300)
    plan.fixtures = [f for f in plan.fixtures if f.kind != FixtureKind.vent]
    plan.fixtures.append(Fixture(id="v", kind=FixtureKind.vent, at=corner, inferred=True))
    res = generate_layout(plan, time_limit=5)
    run = next(i for i in res.layout.items if i.type == "kitchen_run")
    b = item_polygon(run).bounds
    assert max(max(b[0] - corner[0], 0, corner[0] - b[2]), max(b[1] - corner[1], 0, corner[1] - b[3])) <= VENT_RADIUS + 50


def test_tall_furniture_does_not_cover_windows(demo_plan_module, demo_layout):
    wins = [opening_polygon(demo_plan_module, o) for o in demo_plan_module.openings
            if o.kind == OpeningKind.window]
    for it in demo_layout.layout.items:
        if it.type in NOT_BY_WINDOW:
            ip = item_polygon(it).buffer(80, join_style=2)
            for w in wins:
                g = ip.intersection(w)
                assert g.is_empty or max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) < 250, it.id


def test_find_hob_on_synthetic_icon():
    cv2 = pytest.importorskip("cv2")
    from aidesign.recognition.symbols import find_hobs

    img = np.full((300, 400, 3), 255, np.uint8)
    for cx, cy in ((180, 130), (220, 130), (180, 170), (220, 170)):  # 4 конфорки r=9
        cv2.circle(img, (cx, cy), 9, (40, 40, 40), 1)
        cv2.line(img, (cx - 9, cy), (cx + 9, cy), (40, 40, 40), 1)
        cv2.line(img, (cx, cy - 9), (cx, cy + 9), (40, 40, 40), 1)
    cv2.circle(img, (60, 60), 9, (40, 40, 40), 1)  # одинокий круг — не плита
    hobs = find_hobs(img, t=20)
    assert len(hobs) == 1 and abs(hobs[0][0] - 200) < 4 and abs(hobs[0][1] - 150) < 4
