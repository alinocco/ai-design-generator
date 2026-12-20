import io

import pytest

from aidesign.agents import Orchestrator
from aidesign.agents.controls import command
from aidesign.agents.norms import review
from aidesign.schemas import Fixture, Layout, ProjectState, RoomType, Stage
from aidesign.solver import LayoutResult, generate_layout
from aidesign.store import VersionStore


@pytest.fixture(scope="module")
def state():
    from pathlib import Path

    from aidesign.schemas import Plan

    p = Plan.model_validate_json(
        (Path(__file__).parents[1] / "data/demo/demo_48.json").read_bytes()
    )
    return ProjectState(
        plan=p,
        layout=generate_layout(p).layout,
        project_id="example",
        stage=Stage.layout,
    )


def test_no_lower_is_unknown(state):
    assert "unknown_below" in {i.code for i in review(state.plan, state.layout)}


def test_lower_wet(demo_plan):
    lower = demo_plan.room("r3").model_copy(update={"type": RoomType.bedroom})
    demo_plan.below_rooms = [lower]
    assert any(
        i.code == "floor_conflict" and i.object_id == "r3"
        for i in review(demo_plan, Layout())
    )
    lower.type = RoomType.hall
    assert not any(i.code == "floor_conflict" for i in review(demo_plan, Layout()))


def test_gas(demo_plan):
    demo_plan.fixtures.append(Fixture(id="gas", kind="gas", at=(800, 800)))
    assert any(i.code == "gas_open" for i in review(demo_plan, Layout()))


def test_physical_block(state, monkeypatch, tmp_path):
    store = VersionStore(tmp_path)
    store.save(state)
    orch = Orchestrator(None, store)
    monkeypatch.setattr(orch, "_relayout", lambda *a: LayoutResult(Layout()))
    turn = orch.apply(state, command(state, "Переставить", "r2", "r2_wardrobe"), "шкаф")
    assert not turn.changed and turn.state == state and store.versions("example") == [1]


def test_lock_unlock(state):
    orch = Orchestrator(None)
    t = orch.apply(state, command(state, "Закрепить", "r2", "r2_bed"), "фиксация")
    assert t.changed and t.state.layout == state.layout
    assert not orch.apply(
        t.state, command(t.state, "Убрать", "r2", "r2_bed"), "конфликт"
    ).changed
    assert orch.unlock(t.state, "r2_bed").state.constraints == []


def test_remove_then_return(state):
    orch = Orchestrator(None)
    turn = orch.apply(state, command(state, "Убрать", "r2", "r2_desk"), "убрать")
    assert turn.changed
    assert sorted(turn.state.layout.items, key=lambda x: x.id) == sorted(
        [i for i in state.layout.items if i.id != "r2_desk"], key=lambda x: x.id
    )
    back = orch.apply(
        turn.state, command(turn.state, "Добавить", "r2", "desk"), "вернуть"
    )
    assert back.changed and any(i.id == "r2_desk" for i in back.state.layout.items)


def test_no_window(state):
    orch = Orchestrator(None)
    s = state.model_copy(deep=True)
    s.plan.openings = [o for o in s.plan.openings if o.kind != "window"]
    t = orch.apply(s, command(s, "К окну", "r2", "r2_desk"), "к окну")
    assert not t.changed and t.state.version == 1


def test_scene(state):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("mapbox_earcut")
    from aidesign.render.scene import glb

    model = trimesh.load(io.BytesIO(glb(state)), file_type="glb", force="scene")
    assert model.extents[1] == pytest.approx(2.795, abs=0.001)
    assert all(
        any(name.startswith(item.id + "_") for name in model.graph.nodes_geometry)
        for item in state.layout.items
    )


def test_unknown_room_never_expands_to_whole_flat(state):
    from aidesign.agents.drafts import ActionDraft
    from aidesign.agents.resolve import actions_to_constraints
    from aidesign.schemas import ConstraintSource

    result = actions_to_constraints(
        [ActionDraft(action="убрать", object="стол", room="оранжерея")],
        state.plan,
        state.layout,
        source=ConstraintSource.user,
        id_prefix="c",
        comment_id="cm",
    )
    assert result.warnings and not result.constraints


def test_clearance_check(state):
    from aidesign.schemas import Constraint

    rule = Constraint(
        id="test",
        kind="hard",
        subject="desk",
        rule="min_clearance",
        params={"mm": 6500},
        source="system",
    )
    assert any(
        i.code == "clearance_conflict" for i in review(state.plan, state.layout, [rule])
    )


def test_control_panel(tmp_path, monkeypatch):
    from pathlib import Path
    from shutil import copytree

    pytest.importorskip("streamlit")
    pytest.importorskip("trimesh")
    pytest.importorskip("mapbox_earcut")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    copytree(root / "data/demo", tmp_path / "data/demo")
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(root / "studio.py"), default_timeout=45).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    app.selectbox[0].select("r2").run()
    app.selectbox[1].select("r2_desk").run()
    app.selectbox[2].select("Убрать").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    store = VersionStore()
    pid = app.session_state["pid"]
    assert store.versions(pid) == [1, 2]
    assert all(i.id != "r2_desk" for i in store.load(pid).layout.items)
    app.radio[0].set_value("История").run()
    next(x for x in app.selectbox if x.label == "Посмотреть версию").select(1).run()
    next(x for x in app.button if x.label.startswith("Восстановить")).click().run()
    assert not app.exception and store.load(pid).layout == store.load(pid, 1).layout
