"""Каталог мебели и сантехники и «программа» помещения: что ставить в комнату каждого типа.

Соглашение об ориентации предмета (совпадает с Item.rotation, ось y вниз):
при rotation=0 спинка предмета вверху (у стены с меньшим y), лицевая сторона смотрит вниз (+y).
Поворот — по часовой стрелке: 90 — спинка справа, 180 — снизу, 270 — слева.

Зона обслуживания (clear_front) — свободное место перед лицевой стороной: чтобы открыть
шкаф, сесть за стол, подойти к кровати. Солвер не даёт зонам перекрываться с мебелью
и створками дверей; зоны соседних предметов могут делить общий свободный пол.

Габариты — типичные для российского рынка; уточняйте под свой проект.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import RoomType


@dataclass(frozen=True)
class Spec:
    type: str
    name_ru: str
    sizes: tuple[tuple[int, int], ...]  # варианты (ширина, глубина), мм — от большего к меньшему
    clear_front: int = 0  # мм перед лицевой стороной
    clear_around: int = 0  # мм со всех сторон (стол, к которому подходят отовсюду)
    against_wall: bool = True  # спинкой к стене
    plumbing: bool = False  # нужен стояк рядом
    near_window: bool = False  # лучше у окна (мягкое пожелание)
    # пристраиваемые предметы: (тип, ширина, глубина, сторона "left" | "right" | "both")
    # солвер ставит их вместе с основным — тумбочки у кровати, холодильник у гарнитура;
    # если вместе не помещается, пробует основной предмет без них
    attach: tuple[tuple[str, int, int, str], ...] = ()


CATALOG: dict[str, Spec] = {s.type: s for s in [
    # спальня
    Spec("bed_double", "Кровать двуспальная", ((1600, 2000), (1400, 2000)), clear_front=600,
         attach=(("nightstand", 450, 400, "both"),)),
    Spec("bed_single", "Кровать односпальная", ((900, 2000),), clear_front=600,
         attach=(("nightstand", 450, 400, "left"),)),
    Spec("nightstand", "Тумба прикроватная", ((450, 400),)),
    Spec("wardrobe", "Шкаф", ((1800, 600), (1200, 600), (900, 600)), clear_front=700),
    Spec("desk", "Рабочий стол", ((1200, 600), (1000, 550)), clear_front=800, near_window=True),
    Spec("dresser", "Комод", ((1000, 450), (800, 450)), clear_front=600),
    # гостиная
    Spec("sofa", "Диван", ((2200, 950), (1800, 900)), clear_front=700),
    Spec("armchair", "Кресло", ((850, 850),), clear_front=500),
    Spec("tv_stand", "Тумба под ТВ", ((1600, 400), (1200, 400)), clear_front=300),
    Spec("bookcase", "Стеллаж", ((900, 350),), clear_front=600),
    Spec("sideboard", "Буфет", ((1400, 450), (1000, 450)), clear_front=600),
    # кухня
    # гарнитур: мойка 600 + плита 600 + рабочие поверхности (≥ 600 между мойкой и плитой,
    # ≥ 300 по краям) — от 2,1 м без холодильника; 1,8 м — крайний случай
    Spec("kitchen_run", "Кухонный гарнитур",
         ((4200, 600), (3600, 600), (3000, 600), (2400, 600), (1800, 600)),
         clear_front=900, plumbing=True, attach=(("fridge", 600, 650, "right"),)),
    # вторая сторона углового гарнитура: стыкуется с торцом основного (solver/room.py)
    Spec("kitchen_corner", "Угловая секция", ((2100, 600), (1500, 600), (1200, 600))),
    # барная стойка-полуостров: продолжает гарнитур от его торца в комнату
    Spec("bar_counter", "Барная стойка", ((1500, 550), (1200, 500)), against_wall=False),
    Spec("kitchen_island", "Кухонный остров", ((1800, 900), (1500, 800)), clear_around=1000,
         against_wall=False),
    Spec("fridge", "Холодильник", ((600, 650),), clear_front=700),
    Spec("dining_table", "Обеденный стол", ((1200, 800), (800, 800)), clear_around=600,
         against_wall=False),
    # санузел
    Spec("bathtub", "Ванна", ((1700, 750), (1500, 700), (1400, 700)), clear_front=600, plumbing=True),
    Spec("shower", "Душевая", ((900, 900), (800, 800)), clear_front=600, plumbing=True),
    Spec("toilet", "Унитаз", ((400, 650), (360, 550)), clear_front=600, plumbing=True),
    Spec("sink", "Раковина", ((600, 450), (500, 400), (400, 350)), clear_front=600, plumbing=True),
    Spec("washer", "Стиральная машина", ((600, 600),), clear_front=600, plumbing=True),
    # прихожая
    Spec("hall_wardrobe", "Шкаф в прихожей", ((1200, 450), (800, 450)), clear_front=700),
    Spec("shoe_cabinet", "Обувница", ((800, 350), (600, 300)), clear_front=600),
]}


# Куда ставить предмет, если правило require не указало комнату: типы комнат по приоритету
HOME_ROOMS: dict[str, tuple[RoomType, ...]] = {
    "bed_double": (RoomType.bedroom,),
    "bed_single": (RoomType.bedroom, RoomType.living),
    "wardrobe": (RoomType.bedroom, RoomType.hall, RoomType.living),
    "desk": (RoomType.bedroom, RoomType.living, RoomType.kitchen_living),
    "sofa": (RoomType.living, RoomType.kitchen_living, RoomType.kitchen),
    "armchair": (RoomType.living, RoomType.kitchen_living, RoomType.bedroom),
    "tv_stand": (RoomType.living, RoomType.kitchen_living, RoomType.bedroom),
    "bookcase": (RoomType.living, RoomType.bedroom, RoomType.kitchen_living),
    "kitchen_run": (RoomType.kitchen, RoomType.kitchen_living),
    "kitchen_corner": (RoomType.kitchen, RoomType.kitchen_living),
    "bar_counter": (RoomType.kitchen, RoomType.kitchen_living),
    "kitchen_island": (RoomType.kitchen, RoomType.kitchen_living),
    "fridge": (RoomType.kitchen, RoomType.kitchen_living, RoomType.hall),
    "dining_table": (RoomType.kitchen, RoomType.kitchen_living, RoomType.living),
    "bathtub": (RoomType.bathroom,),
    "shower": (RoomType.bathroom,),
    "toilet": (RoomType.toilet, RoomType.bathroom),
    "sink": (RoomType.bathroom, RoomType.toilet),
    "washer": (RoomType.bathroom, RoomType.kitchen, RoomType.kitchen_living, RoomType.hall),
    "hall_wardrobe": (RoomType.hall, RoomType.corridor),
    "nightstand": (RoomType.bedroom,),
    "dresser": (RoomType.bedroom, RoomType.living),
    "sideboard": (RoomType.living, RoomType.kitchen_living, RoomType.kitchen),
    "shoe_cabinet": (RoomType.hall, RoomType.corridor),
}


@dataclass
class Request:
    """Что нужно поставить. alternatives — взаимозаменяемые типы в порядке предпочтения
    (ванна, иначе душ)."""

    alternatives: tuple[str, ...]
    required: bool = True
    weight: int = 100  # ценность для необязательного предмета
    key: str = ""

    def __post_init__(self):
        self.key = self.key or self.alternatives[0]


@dataclass
class RoomProgram:
    room_type: RoomType
    requests: list[Request] = field(default_factory=list)


def program_for(room_type: RoomType, area_m2: float, remote_work: bool = False,
                adults: int = 2) -> list[Request]:
    """Набор мебели для помещения по его типу и площади."""
    R = Request
    if room_type == RoomType.bedroom:
        bed = ("bed_double", "bed_single") if adults >= 2 and area_m2 >= 8 else ("bed_single",)
        reqs = [R(bed, key="bed"), R(("wardrobe",))]
        reqs.append(R(("desk",), required=False, weight=400 if remote_work else 60))
        if area_m2 >= 14:  # комод — только когда остаётся место после важного
            reqs.append(R(("dresser",), required=False, weight=8))
        return reqs
    if room_type == RoomType.living:
        return [R(("sofa",)), R(("tv_stand",)),
                R(("armchair",), required=False, weight=50),
                R(("desk",), required=False, weight=300 if remote_work else 40),
                R(("bookcase",), required=False, weight=30)] + (
                [R(("sideboard",), required=False, weight=8)] if area_m2 >= 18 else [])
    # угол — больше рабочих поверхностей без длинной стены; стойка — граница кухни
    # и гостиной; остров — только в просторной кухне-гостиной
    if room_type == RoomType.kitchen:
        return [R(("kitchen_run",)),
                R(("fridge",), required=False, weight=0),  # отдельный, если у торца не помещается
                R(("kitchen_corner",), required=False, weight=250),
                R(("dining_table",), required=area_m2 >= 9, weight=200)]
    if room_type == RoomType.kitchen_living:
        reqs = [R(("kitchen_run",)), R(("sofa",)),
                R(("fridge",), required=False, weight=0),
                R(("kitchen_corner",), required=False, weight=250),
                R(("dining_table",), required=False, weight=200),
                R(("tv_stand",), required=False, weight=100),
                R(("bar_counter",), required=False, weight=90)]
        if area_m2 >= 24:
            reqs.append(R(("kitchen_island",), required=False, weight=80))
        return reqs
    if room_type == RoomType.bathroom and area_m2 < 2.2:  # по площади это туалет
        room_type = RoomType.toilet
    if room_type == RoomType.bathroom:
        return [R(("bathtub", "shower"), key="bath"), R(("toilet",)), R(("sink",)),
                R(("washer",), required=False, weight=150)]
    if room_type == RoomType.toilet:
        return [R(("toilet",)), R(("sink",), required=False, weight=50)]
    if room_type == RoomType.hall:
        return [R(("hall_wardrobe",), required=False, weight=150),
                R(("shoe_cabinet",), required=False, weight=40)] if area_m2 >= 3.5 else [
                R(("hall_wardrobe",), required=False, weight=150)]
    return []


# Только при повторном поиске. Габариты условные, нужна проверка по модели прибора.
COMPACT_SIZES = {"sink": ((350, 250),)}
