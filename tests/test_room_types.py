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


def test_glazing_between_piers_and_not_furniture():
    import numpy as np
    import pytest

    cv2 = pytest.importorskip("cv2")
    from shapely.geometry import box

    from aidesign.recognition.cv_baseline import find_glazing

    thin = np.zeros((300, 600), np.uint8)
    # стеклопакет: две линии в 8 px между простенками x<100 и x>500
    cv2.line(thin, (100, 250), (500, 250), 1, 1)
    cv2.line(thin, (100, 258), (500, 258), 1, 1)
    # «кровать» посреди комнаты: тоже двойные линии, но в стены не упирается
    cv2.rectangle(thin, (200, 60), (380, 180), 1, 1)
    cv2.rectangle(thin, (206, 66), (374, 174), 1, 1)
    walls = box(60, 230, 100, 280).union(box(500, 230, 540, 280))
    g = find_glazing(thin, walls, t=20)
    assert not g.is_empty
    assert g.bounds[1] >= 200 and g.bounds[0] <= 110 and g.bounds[2] >= 490


def test_balcony_label_with_coefficient():
    from aidesign.recognition.cv_baseline import NUM_RE

    m = NUM_RE.match("3.3(1)")
    assert m and m.group(1) == "3.3" and m.group(2) == "(1)"
    m = NUM_RE.match("12,5")
    assert m and m.group(1) == "12,5" and m.group(2) is None
    assert NUM_RE.match("4") and not NUM_RE.match("Кухня")


def test_lone_digit_matched_by_template_from_same_plan():
    import numpy as np
    import pytest

    cv2 = pytest.importorskip("cv2")
    from aidesign.recognition.cv_baseline import _lone_digits

    img = np.full((200, 400, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "4.1", (40, 60), font, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "4", (300, 150), font, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    # рамка «прочитанной» подписи 4.1, как её отдаёт OCR
    read = [([[38, 42], [82, 42], [82, 64], [38, 64]], "4.1")]
    found = _lone_digits(img, read)
    assert len(found) == 1 and found[0][2] == 4.0 and abs(found[0][0] - 306) < 10
