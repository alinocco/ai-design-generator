"""Метрика здравого смысла: полный путь «картинка → план → расстановка» на реальных планах.

Бенчмарк ResPlan проверяет только, что всё поместилось и есть проходы. Здесь — то, что видно
глазом: распознались ли комнаты и окна, стоит ли диван напротив ТВ, не попал ли ТВ в кухню,
не закрывает ли шкаф окно, у вентканала ли гарнитур.

    python scripts/sense_eval.py data/raw_plans/*.png --out out/sense.csv --jobs 2

Печатает сводку; в CSV — строка на план.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.ops import unary_union

TALL = {"wardrobe", "hall_wardrobe", "bookcase", "fridge", "bed_double", "bed_single"}
LIVING = {"sofa", "tv_stand", "armchair"}
OPP = {0: 180, 180: 0, 90: 270, 270: 90}


def _gap(a, b) -> float:
    """Расстояние между прямоугольниками (bounds) по L∞, 0 — касаются или пересекаются."""
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return max(dx, dy)


def evaluate(path: str, time_limit: float = 3.0) -> dict:
    warnings.filterwarnings("ignore")
    from aidesign.geometry.core import item_polygon, opening_polygon, room_area_m2, room_polygon
    from aidesign.recognition import recognize
    from aidesign.schemas import FixtureKind, OpeningKind
    from aidesign.solver import generate_layout

    name = Path(path).stem
    try:
        plan = recognize(path).plan
        res = generate_layout(plan, time_limit=time_limit)
    except Exception as e:  # noqa: BLE001 — один плохой план не должен ронять прогон
        return {"plan": name, "error": repr(e)}
    plan = res.plan if getattr(res, "plan", None) is not None else plan
    items = res.layout.items
    by_room: dict[str, list] = {}
    for it in items:
        by_room.setdefault(it.room, []).append(it)

    wins = [opening_polygon(plan, o) for o in plan.openings if o.kind == OpeningKind.window]
    labeled = [r for r in plan.rooms if r.label_area_m2]
    area_ok = sum(abs(room_area_m2(r) - r.label_area_m2) <= 0.05 * r.label_area_m2 for r in labeled)
    dark = [r for r in plan.rooms if room_area_m2(r) >= 8
            and not any(room_polygon(r).intersects(w.buffer(80)) for w in wins)]

    pairs = facing = tv_kitchen = sofa_kitchen = table_far = tables = 0
    run_vent = run_vent_n = 0
    vents = [f.at for f in plan.fixtures if f.kind == FixtureKind.vent]
    for its in by_room.values():
        kind = {i.type: i for i in its}
        run = kind.get("kitchen_run")
        sofa, tv = kind.get("sofa"), kind.get("tv_stand")
        if sofa and tv:
            pairs += 1
            if tv.rotation == OPP[sofa.rotation]:
                along = {0: tv.y - sofa.y, 180: sofa.y - tv.y,
                         90: sofa.x - tv.x, 270: tv.x - sofa.x}[sofa.rotation]
                across = abs(tv.x - sofa.x) if sofa.rotation in (0, 180) else abs(tv.y - sofa.y)
                facing += 1700 <= along <= 4600 and across <= 450
        if run:
            rb = item_polygon(run).bounds
            if tv and _gap(item_polygon(tv).bounds, rb) < 1200:
                tv_kitchen += 1
            if sofa and _gap(item_polygon(sofa).bounds, rb) < 800:
                sofa_kitchen += 1
            table = kind.get("dining_table")
            if table:
                tables += 1
                table_far += _gap(item_polygon(table).bounds, rb) > 2000
            if vents:
                run_vent_n += 1
                run_vent += min(max(max(rb[0] - x, 0, x - rb[2]), max(rb[1] - y, 0, y - rb[3]))
                                for x, y in vents) <= 1050
    # кухни: начинка, рабочие поверхности, от стены, угол/стойка/остров
    from shapely import affinity
    from shapely.geometry import LineString, Point as P

    from aidesign.geometry.core import walls_geometry
    from aidesign.geometry.kitchen import kitchen_parts

    kp = kitchen_parts(plan, res.layout)
    walls = walls_geometry(plan)
    kitchens = worktop_ok = hob_vent = hob_vent_n = from_wall = corners = bars = islands = 0
    for it in items:
        corners += it.type == "kitchen_corner"
        bars += it.type == "bar_counter"
        islands += it.type == "kitchen_island"
        if it.type != "kitchen_run" or it.id not in kp:
            continue
        kitchens += 1
        parts = kp[it.id]
        extra = sum(kp[c.id].worktop() for c in items if c.room == it.room and c.type == "kitchen_corner" and c.id in kp)
        mods = {m.kind: m for m in parts.modules}
        worktop_ok += "sink" in mods and "hob" in mods and parts.worktop() + extra >= 900

        def world(u, v, it=it):
            q = affinity.rotate(P(u, v), it.rotation, origin=(it.w / 2, it.d / 2))
            return q.x + it.x - it.w / 2, q.y + it.y - it.d / 2
        if vents and "hob" in mods:
            hob_vent_n += 1
            hx, hy = world((mods["hob"].u0 + mods["hob"].u1) / 2, 300)
            hob_vent += min(max(abs(hx - x), abs(hy - y)) for x, y in vents) <= 1100
        # торец комплекта (с холодильником и углом) у стены
        group = [g for g in items if g.room == it.room and g.type in ("kitchen_run", "fridge", "kitchen_corner")]
        gp = unary_union([item_polygon(g) for g in group])
        ends = [LineString([world(0, 50), world(0, it.d - 50)]), LineString([world(it.w, 50), world(it.w, it.d - 50)])]
        from_wall += len(group) > 1 or any(e.distance(walls) <= 150 for e in ends)
        _ = gp
    by_window = 0
    for it in items:
        if it.type in TALL:
            ip = item_polygon(it).buffer(80, join_style=2)
            for w in wins:
                g = ip.intersection(w)
                if not g.is_empty and max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) >= 250:
                    by_window += 1
                    break
    return {
        "plan": name,
        "rooms": len(plan.rooms),
        "labeled": len(labeled),
        "area_ok": area_ok,
        "dark_rooms": len(dark),
        "unplaced": sum(len(v) for v in res.unplaced.values()),
        "no_passage": sum(i.code == "no_passage" for i in res.issues),
        "errors": sum(i.level == "error" for i in res.issues),
        "items": len(items),
        "sofa_tv_pairs": pairs,
        "sofa_faces_tv": facing,
        "tv_at_kitchen": tv_kitchen,
        "sofa_at_kitchen": sofa_kitchen,
        "dining_tables": tables,
        "table_far_from_kitchen": table_far,
        "kitchens_with_vent": run_vent_n,
        "run_at_vent": run_vent,
        "tall_at_window": by_window,
        "kitchens": kitchens,
        "worktop_ok": worktop_ok,
        "hob_at_vent": hob_vent,
        "hob_vent_n": hob_vent_n,
        "kitchen_from_wall": from_wall,
        "kitchen_corners": corners,
        "bar_counters": bars,
        "islands": islands,
    }


SUMMARY = [
    ("area_ok", "labeled", "площадь совпала с подписью ±5%"),
    ("dark_rooms", None, "комнат от 8 м² без окна"),
    ("unplaced", None, "обязательных предметов не поместилось"),
    ("no_passage", None, "предупреждений «нет прохода»"),
    ("sofa_faces_tv", "sofa_tv_pairs", "диван напротив ТВ"),
    ("tv_at_kitchen", "sofa_tv_pairs", "ТВ ближе 1,2 м к гарнитуру"),
    ("sofa_at_kitchen", "sofa_tv_pairs", "диван ближе 0,8 м к гарнитуру"),
    ("table_far_from_kitchen", "dining_tables", "обеденный стол дальше 2 м от гарнитура"),
    ("run_at_vent", "kitchens_with_vent", "гарнитур у вентканала"),
    ("tall_at_window", None, "высоких предметов у окна"),
    ("worktop_ok", "kitchens", "кухонь с мойкой, плитой и рабочей поверхностью ≥ 0,9 м"),
    ("hob_at_vent", "hob_vent_n", "плита у вентканала"),
    ("kitchen_from_wall", "kitchens", "гарнитур начинается от стены"),
    ("kitchen_corners", None, "угловых гарнитуров"),
    ("bar_counters", None, "барных стоек"),
    ("islands", None, "островов"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="out/sense.csv")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--time-limit", type=float, default=3.0)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(evaluate, args.images, [args.time_limit] * len(args.images)))
    ok = [r for r in rows if "error" not in r]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ok[0]) if ok else ["plan", "error"], extrasaction="ignore")
        w.writeheader()
        w.writerows(ok)
    total = {k: sum(r[k] for r in ok) for k in ok[0] if k != "plan"} if ok else {}
    for key, of, text in SUMMARY:
        print(f"{text}: {total.get(key, 0)}" + (f" из {total.get(of, 0)}" if of else ""))
    for r in rows:
        if "error" in r:
            print(f"{r['plan']}: ошибка {r['error']}", file=sys.stderr)
    out.with_suffix(".json").write_text(json.dumps(total, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
