from pathlib import Path
from shutil import copytree

import pytest

from aidesign.agents import Orchestrator
from aidesign.agents.local_text import parse_local
from aidesign.agents.standards import screen
from aidesign.schemas import Layout, Plan, Room, Rule
from aidesign.store import VersionStore


def codes(room_type="kitchen", w=3000, h=3000, **data):
    r = Room(id="r", type=room_type, polygon=[(0, 0), (w, 0), (w, h), (0, h)], **data)
    rooms = [r]
    if room_type == "kitchen":
        rooms.append(
            Room(
                id="living",
                type="living",
                polygon=[(w, 0), (w + 5000, 0), (w + 5000, 4000), (w, 4000)],
            )
        )
    return {
        i.code
        for i in screen(Plan(rooms=rooms, ceiling_mm=2500), Layout())
        if i.object_id == "r"
    }


def test_area_and_gas():
    assert "area_min" not in codes(w=2500, h=2000)
    assert "area_min" in codes(w=2499, h=2000)
    assert "gas_volume" in codes(w=2500, h=2000, burners=4)
    assert "gas_volume" not in codes(w=2500, h=2000, burners=2)
    assert "gas_air" in codes(burners=2)
    assert "gas_location" in codes("kitchen_living", burners=3)


def test_bed_and_light(demo_plan):
    assert "area_min" in codes("bedroom", sleepers=2)
    assert "area_min" not in codes("bedroom", sleepers=1)
    assert "daylight_unknown" in codes("living")
    r = demo_plan.room("r2")
    r.light_area_m2 = 0.1
    assert any(i.code == "light_ratio" for i in screen(demo_plan, Layout()))
    r.light_area_m2 = 1.6
    assert not any(i.code == "light_ratio" for i in screen(demo_plan, Layout()))
    assert "narrow_corridor" in codes("corridor", w=650)


@pytest.mark.parametrize(
    "text",
    [
        "Не убирай стол",
        "Убери стол",
        "Убери шкаф?",
        "Перенеси кровать на 20 см",
        "Убери шкаф из спальни, покрась стены",
    ],
)
def test_uncertain_edits_rejected(demo_state, text):
    with pytest.raises(ValueError):
        parse_local(demo_state, text)


def test_local_preview(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("trimesh")
    pytest.importorskip("mapbox_earcut")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    copytree(root / "data/demo", tmp_path / "data/demo")
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(root / "studio.py"), default_timeout=70).run()

    def button(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    button("Построить планировку")
    pid = app.session_state["pid"]
    store = VersionStore()
    next(w for w in app.radio if w.label == "Ввод").set_value("Текст · локально").run()
    app.text_area[0].set_value("Убери стол из спальни, кровать оставь на месте").run()
    button("Проверить правку")
    assert store.versions(pid) == [1]
    button("Отменить правку")
    assert store.versions(pid) == [1]
    button("Проверить правку")
    button("Сохранить правку")
    assert store.versions(pid) == [1, 2]
    s = store.load(pid)
    assert any(c.rule == Rule.keep and c.subject == "r2_bed" for c in s.constraints)
    assert not any(i.id == "r2_desk" for i in s.layout.items)
    assert (
        not Orchestrator(None)
        .apply(s, parse_local(s, "Убери кровать"), "убери")
        .changed
    )


def test_pdf_page_selection():
    import io

    pytest.importorskip("pypdfium2")
    from PIL import Image

    from aidesign.render.pdf_input import plan_image

    f = io.BytesIO()
    Image.new("RGB", (120, 80), "white").save(
        f,
        format="PDF",
        save_all=True,
        append_images=[Image.new("RGB", (80, 120), "black")],
    )
    page = Image.open(io.BytesIO(plan_image(f.getvalue(), 2)))
    assert page.height == 1800 and page.width == 1200
    with pytest.raises(ValueError):
        plan_image(f.getvalue(), 3)
