"""Draw the exact saved pairs with the same reachable components as the critic."""

import csv
from pathlib import Path

from aidesign.geometry.clearance import (
    _components_touching,
    _door_entry_point,
    check_layout,
    free_space,
    room_doors,
)
from aidesign.geometry.core import item_polygon, room_polygon
from aidesign.render.svg import _path
from aidesign.schemas import Layout, Plan

root = Path("out/replay")
names = {
    "sink": "Раковина",
    "toilet": "Унитаз",
    "shower": "Душ",
    "bath": "Ванна",
    "bathtub": "Ванна",
    "washer": "Машина",
}


def diagram(plan, layout, rid):
    room = room_polygon(plan.room(rid))
    x, y, a, b = room.bounds
    doors = room_doors(plan, rid)
    core = free_space(plan, rid, layout.items).buffer(-300)
    green = _components_touching(
        core, [_door_entry_point(plan, room, o) for o in doors], 600
    )
    bad = {i.object_id for i in check_layout(plan, layout) if i.code == "no_passage"}
    svg = f'<svg viewBox="{x - 200} {y - 200} {a - x + 400} {b - y + 400}"><path d="{_path(room)}" stroke="#203441" stroke-width="24" fill="#faf8ef"/><path d="{_path(green)}" fill="#54c5a5" fill-rule="evenodd"/>'
    for o in doors:
        svg += f'<line x1="{o.a[0]}" y1="{o.a[1]}" x2="{o.b[0]}" y2="{o.b[1]}" stroke="#2774db" stroke-width="38"/>'
    for i in layout.items:
        if i.room != rid:
            continue
        color = "#ffb5a0" if i.id in bad else "#dee5ec"
        left, top, right, bottom = item_polygon(i).bounds
        angle = -90 if right - left < bottom - top else 0
        size = min(78, int(max(right - left, bottom - top) / 5.5))
        svg += f'<path d="{_path(item_polygon(i))}" stroke="#435665" stroke-width="9" fill="{color}"/><g transform="translate({i.x},{i.y}) rotate({angle})" text-anchor="middle" fill="#192d3a"><text font-size="{size}" font-weight="bold">{names[i.type]}</text><text y="{size}" font-size="{size * 0.84}">{i.w:g}×{i.d:g}</text></g>'
    return svg + "</svg>"


parts = []
for row in csv.DictReader((root / "results.csv").open(encoding="utf-8")):
    if row["before"] == "0":
        continue
    key = row["plan"]
    plan = Plan.model_validate_json(Path("data/resplan", key + ".json").read_bytes())
    old, new = [
        Layout.model_validate_json((p / (key + ".json")).read_bytes())
        for p in (root, root / "after")
    ]
    rid = next(i.room for i in old.items if i.id == row["affected"])
    note = (
        "Раковина 350 × 250 мм. Сверьте габариты выбранной модели."
        if row["compact_sink"] == "1"
        else "Использованы стандартные размеры из каталога проекта."
    )
    if any(i.type in ("bath", "bathtub") and i.room == rid for i in old.items) and any(
        i.type == "shower" and i.room == rid for i in new.items
    ):
        note += " Вместо ванны установлен душ."
    parts.append(
        f"<section><h2>Квартира {key.split('_')[1]}</h2><div><article>До · нет подхода{diagram(plan, old, rid)}</article><article>После · подход есть{diagram(plan, new, rid)}</article></div><p>{note}</p></section>"
    )
html = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Контур · Проверка проходов</title><style>body{background:#edf1f0;font:17px/1.5 system-ui;color:#162f3c;margin:5% auto;padding:0 4%;max-width:980px}small{color:#076957;font-weight:700;letter-spacing:2px}h1{font-size:clamp(28px,5vw,50px);line-height:1.08;margin:.5em 0}section{border-top:1px solid #bdcbc9;margin:32px 0;break-inside:avoid}div{display:grid;grid-template-columns:1fr 1fr;gap:14px}article{background:white;border-radius:16px;padding:20px;font-weight:600}svg{display:block;width:100%;height:310px}p{font-size:15px}b{padding:3px 6px;border-radius:4px} @media(max-width:640px){div{grid-template-columns:1fr}svg{height:240px}}</style><small>КОНТУР　 /　 RESPLAN</small><h1>Пять санузлов до и после</h1>На повторном запуске прежней версии удалось воспроизвести 5 из 12 замечаний. Для каждой пары сохранены исходные координаты. Порог прохода во всех примерах — 600 мм.<p><b style="background:#54c5a5">Зелёный</b> показывает, где может находиться центр круга диаметром 600 мм, доступного от двери. <b style="background:#ffb5a0">Коралловым</b> отмечен недоступный предмет. Синяя линия обозначает дверь. Размеры в миллиметрах.</p>"""
(root / "Passages.html").write_text(
    html
    + "".join(parts)
    + "<p>Проверка подхода допускает досягаемость ещё на 150 мм и геометрический допуск 50 мм. Направление открывания двери учитывается при наличии разметки.</p></html>",
    encoding="utf-8",
)
