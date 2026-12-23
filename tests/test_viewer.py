"""Просмотрщик 3D: данные сцены, Декоратор, страница."""

import re

import pytest

pytest.importorskip("ortools")

from aidesign.geometry.core import item_polygon  # noqa: E402
from aidesign.geometry.decor import decorate  # noqa: E402
from aidesign.render.viewer import ASSETS, scene_payload, viewer_html  # noqa: E402
from aidesign.solver import generate_layout  # noqa: E402

SPECIAL = {"ceiling", "pendant", "hood"}  # строит viewer.js, а не библиотека моделей


@pytest.fixture
def plan_layout(demo_plan):
    return demo_plan, generate_layout(demo_plan, time_limit=3).layout


def _models():
    src = (ASSETS / "furniture.js").read_text(encoding="utf-8")
    return set(re.findall(r"case '([a-z0-9]+)'", src))


def test_every_item_has_a_model(plan_layout):
    data = scene_payload(*plan_layout)
    missing = {f["type"] for f in data["items"]} - _models() - SPECIAL
    assert not missing
    assert data["walls"] and data["rooms"] and data["openings"]
    assert all(r["floor"] for r in data["rooms"])


def test_decor_does_not_overlap_furniture(plan_layout):
    plan, layout = plan_layout
    hard = [item_polygon(i) for i in layout.items]
    floor_decor = {"chair", "officechair", "barstool", "coffeetable", "plant", "floorlamp"}
    from aidesign.geometry.decor import rect

    for f in decorate(plan, layout):
        if f["type"] in floor_decor:
            p = rect(f["cx"], f["cy"], f["w"], f["d"], f["rot"])
            assert all(p.intersection(h).area < 1 for h in hard), f


def test_decor_fills_rooms(plan_layout):
    types = [f["type"] for f in decorate(*plan_layout)]
    assert types.count("ceiling") >= 3
    assert "curtain" in types and "plant" in types


def test_page_is_self_contained(plan_layout):
    html = viewer_html(*plan_layout)
    assert "importmap" in html and "mountViewer(host, S)" in html
    module = html.split('<script type="module">')[1]
    assert not re.search(r"^export ", module, flags=re.M)
    assert len(re.findall(r"^import ", module, flags=re.M)) == 5
