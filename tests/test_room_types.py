"""Тип помещения по геометрии: тёмные комнаты, коридоры, светлые обрывки."""

from aidesign.geometry import infer_room_types
from aidesign.schemas import Opening, OpeningKind, Plan, PlanSource, Room, RoomType, Wall


def _plan(rooms, windows=()):
    walls = [Wall(id="w1", a=(0, 0), b=(20000, 0), thickness=200)]
    openings = [Opening(id=f"win{i}", kind=OpeningKind.window, a=a, b=b) for i, (a, b) in enumerate(windows)]
    return Plan(walls=walls, openings=openings, source=PlanSource(kind="manual"),
                rooms=[Room(id=rid, type=RoomType.other, polygon=poly) for rid, poly in rooms])


def _rect(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def test_dark_square_room_is_bedroom_not_corridor():
    # 3,5×3,5 м без окна: скорее жилая, у которой окно не распознано
    plan = infer_room_types(_plan([("r1", _rect(0, 0, 3500, 3500))]))
    assert plan.rooms[0].type == RoomType.bedroom
    assert plan.rooms[0].confidence <= 0.3


def test_long_narrow_dark_room_is_corridor():
    plan = infer_room_types(_plan([("r1", _rect(0, 0, 1300, 8000))]))
    assert plan.rooms[0].type == RoomType.corridor


def test_l_shaped_corridor_is_corridor():
    poly = [(0, 0), (8000, 0), (8000, 1300), (1300, 1300), (1300, 6000), (0, 6000)]
    plan = infer_room_types(_plan([("r1", poly)]))
    assert plan.rooms[0].type == RoomType.corridor


def test_tiny_lit_room_is_not_bedroom():
    rooms = [("r1", _rect(0, 0, 4000, 4000)), ("r2", _rect(5000, 0, 1500, 3000))]
    windows = [((1000, 0), (2500, 0)), ((5300, 0), (6200, 0))]
    plan = infer_room_types(_plan(rooms, windows))
    types = {r.id: r.type for r in plan.rooms}
    assert types["r1"] == RoomType.kitchen_living
    assert types["r2"] == RoomType.balcony
