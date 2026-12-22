"""Просмотрщик 3D в браузере: сцена из плана и расстановки → JSON → HTML со сценой Three.js.

Python отдаёт данные (стены с проёмами, полы, мебель с начинкой кухни, декор Декоратора),
а модели строит браузер — `viewer/furniture.js` (рецепты floorplan-3d и kvartira-3d, MIT)
и `viewer/viewer.js` (сцена, свет, управление). Three.js грузится с jsDelivr.

    html = viewer_html(state.plan, state.layout)   # самостоятельная страница
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from ..geometry.core import opening_polygon, room_area_m2, room_polygon, walls_geometry
from ..geometry.decor import decorate, world
from ..geometry.kitchen import kitchen_parts
from ..schemas import OpeningKind, Plan, RoomType
from ..schemas.layout import Layout
from ..schemas.plan import ROOM_NAMES_RU

THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0"
ASSETS = Path(__file__).with_name("viewer")

# наш тип → (модель из библиотеки, цвет). Палитра — тёплый дуб, приглушённый зелёный, лён
MODEL = {
    "bed_double": ("bed", "#c9d6df"), "bed_single": ("bed", "#e8d5b5"), "nightstand": ("nightstand", "#e8dccb"),
    "wardrobe": ("wardrobe", "#efe6d8"), "hall_wardrobe": ("wardrobe", "#e6dccc"), "desk": ("desk", "#e2cfb4"),
    "sofa": ("sofa", "#b7c4b0"), "armchair": ("armchair", "#d6b99a"), "tv_stand": ("tvstand", "#e2cfb4"),
    "bookcase": ("bookshelf", "#e2cfb4"), "fridge": ("fridge", "#dfe4e8"), "dining_table": ("table", "#e2cfb4"),
    "bathtub": ("bathtub", "#eef3f6"), "shower": ("shower", "#e4edf2"), "toilet": ("toilet", "#ffffff"),
    "sink": ("vanity", "#eef1f3"), "washer": ("washer", "#e6ebee"), "kitchen_island": ("island", "#e9e5de"),
    "bar_counter": ("island", "#e9e5de"), "dresser": ("drawers", "#e8dccb"),
    "sideboard": ("cabinet", "#e2cfb4"), "shoe_cabinet": ("shoecab", "#e6dccc"),
}
FLOOR = {
    RoomType.living: "wood", RoomType.bedroom: "wood", RoomType.kitchen_living: "wood",
    RoomType.kitchen: "tile600", RoomType.bathroom: "tile600", RoomType.toilet: "tile600",
    RoomType.hall: "tile800", RoomType.corridor: "tile800", RoomType.storage: "tile800",
    RoomType.balcony: "terrazzo", RoomType.other: "wood",
}
KITCHEN_FRONT = "#efe6d8"


def _ring(coords) -> list[list[int]]:
    return [[round(x), round(y)] for x, y in list(coords)[:-1]]


def _polys(g) -> list[Polygon]:
    if g.is_empty:
        return []
    return list(g.geoms) if isinstance(g, MultiPolygon) else [g] if isinstance(g, Polygon) else [
        p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]


def _kitchen(plan: Plan, layout: Layout) -> list[dict]:
    """Гарнитур и угловая секция → тумбы со столешницей, мойка, варочная панель, верхние шкафы, вытяжка."""
    out = []
    parts = kitchen_parts(plan, layout)
    for it in layout.items:
        if it.type not in ("kitchen_run", "kitchen_corner"):
            continue
        cx, cy = world(it, it.w / 2, it.d / 2)
        out.append({"type": "counter", "cx": cx, "cy": cy, "w": it.w, "d": it.d, "rot": it.rotation,
                    "color": KITCHEN_FRONT})
        kp = parts.get(it.id)
        if kp is None:
            continue
        for m in kp.modules:
            if m.kind in ("sink", "hob"):
                mx, my = world(it, (m.u0 + m.u1) / 2, it.d / 2)
                out.append({"type": "ksink" if m.kind == "sink" else "stove", "cx": mx, "cy": my,
                            "w": m.u1 - m.u0 - 40, "d": 480, "rot": it.rotation})
        for u0, u1 in kp.upper:
            mx, my = world(it, (u0 + u1) / 2, 165)
            out.append({"type": "floatcab", "cx": mx, "cy": my, "w": u1 - u0, "d": 330, "rot": it.rotation,
                        "color": KITCHEN_FRONT, "ht": 700, "y0": 1450, "hd": "edge"})
        if kp.hood:
            mx, my = world(it, (kp.hood[0] + kp.hood[1]) / 2, 240)
            out.append({"type": "hood", "cx": mx, "cy": my, "w": kp.hood[1] - kp.hood[0], "d": 480, "rot": it.rotation})
    return out


def scene_payload(plan: Plan, layout: Layout | None) -> dict:
    """Данные сцены для viewer.js: всё в мм, повороты в градусах по часовой стрелке."""
    layout = layout or Layout()
    ops = [o for o in plan.openings]
    holes = unary_union([opening_polygon(plan, o) for o in ops]) if ops else Polygon()
    wg = walls_geometry(plan).difference(holes) if not holes.is_empty else walls_geometry(plan)
    walls = [{"outer": _ring(p.exterior.coords), "holes": [_ring(h.coords) for h in p.interiors]}
             for p in _polys(wg) if p.area > 100]
    openings = []
    for o in ops:
        poly = opening_polygon(plan, o)
        item = {"kind": o.kind.value, "poly": _ring(poly.exterior.coords), "axis": [list(o.a), list(o.b)],
                "sill": 850 if o.kind == OpeningKind.window else 0,
                "head": 2150 if o.kind == OpeningKind.window else 2100}
        if o.kind in (OpeningKind.door, OpeningKind.entrance) and o.swing is not None:
            hinge, other = (o.a, o.b) if o.swing.hinge == "a" else (o.b, o.a)
            L = math.dist(o.a, o.b)
            ux, uy = (other[0] - hinge[0]) / L, (other[1] - hinge[1]) / L
            # открыта на 75°: сторона открывания — относительно направления a→b
            ax, ay = o.b[0] - o.a[0], o.b[1] - o.a[1]
            left = (ay, -ax)
            nx, ny = (left[0] / L, left[1] / L) if o.swing.side == "left" else (-left[0] / L, -left[1] / L)
            c, s = math.cos(math.radians(75)), math.sin(math.radians(75))
            tip = (hinge[0] + L * (ux * c + nx * s), hinge[1] + L * (uy * c + ny * s))
            item["leaf"] = [list(hinge), [round(tip[0]), round(tip[1])]]
        openings.append(item)
    rooms = []
    for r in plan.rooms:
        poly = room_polygon(r)
        at = poly.representative_point() if not poly.contains(poly.centroid) else poly.centroid
        rooms.append({"id": r.id, "type": r.type.value, "name": ROOM_NAMES_RU.get(r.type, ""),
                      "area": room_area_m2(r), "poly": _ring(poly.exterior.coords), "at": [at.x, at.y],
                      "floor": FLOOR.get(r.type, "wood")})
    items = []
    for it in layout.items:
        if it.type in ("kitchen_run", "kitchen_corner"):
            continue
        model, color = MODEL.get(it.type, (it.type, "#d8cfc2"))
        items.append({"id": it.id, "type": model, "cx": it.x, "cy": it.y, "w": it.w, "d": it.d,
                      "rot": it.rotation, "color": color})
    items += _kitchen(plan, layout)
    items += decorate(plan, layout)
    for k, f in enumerate(items):
        f.setdefault("id", f"{f['type']}{k}")
        for key in ("cx", "cy", "w", "d"):
            f[key] = round(float(f[key]))
    b = unary_union([room_polygon(r) for r in plan.rooms] + [walls_geometry(plan)]).bounds
    return {"ceiling": plan.ceiling_mm or 2700, "center": [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2],
            "size": [b[2] - b[0], b[3] - b[1]], "walls": walls, "openings": openings, "rooms": rooms,
            "items": items}


def viewer_module() -> str:
    """furniture.js + viewer.js одним модулем: без внутренних import/export."""
    furn = (ASSETS / "furniture.js").read_text(encoding="utf-8")
    view = (ASSETS / "viewer.js").read_text(encoding="utf-8")
    furn = re.sub(r"^import .*?;\n", "", furn, flags=re.M)
    furn = re.sub(r"^export \{[^}]*\};\n?", "", furn, flags=re.M)
    furn = furn.replace("export const env", "const env").replace("export function", "function")
    view = view.replace("export function mountViewer", "function mountViewer")
    head = (f"import * as THREE from 'three';\n"
            f"import {{OrbitControls}} from 'three/addons/controls/OrbitControls.js';\n"
            f"import {{RoomEnvironment}} from 'three/addons/environments/RoomEnvironment.js';\n"
            f"import {{RoundedBoxGeometry}} from 'three/addons/geometries/RoundedBoxGeometry.js';\n"
            f"import {{CSS2DRenderer, CSS2DObject}} from 'three/addons/renderers/CSS2DRenderer.js';\n")
    return head + furn + "\n" + view + "\nwindow.mountViewer = mountViewer;\n"


def viewer_html(plan: Plan, layout: Layout | None, height: int = 560, three: str = THREE) -> str:
    """Самостоятельная HTML-страница с просмотрщиком (для студии, демо и выгрузки)."""
    data = json.dumps(scene_payload(plan, layout), ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>3D</title>
<style>
html,body{{margin:0;height:100%;background:#ece9e3;font:13px/1.4 system-ui,sans-serif}}
#v{{position:relative;width:100%;height:{height}px;overflow:hidden}}
.vmsg{{position:absolute;inset:0;display:grid;place-items:center;color:#6b655c}}
</style>
<script type="importmap">{{"imports":{{"three":"{three}/build/three.module.js","three/addons/":"{three}/examples/jsm/"}}}}</script>
</head><body>
<div id="v"><div class="vmsg" id="vmsg">Загружаю 3D…</div>
</div>
<script id="scene" type="application/json">{data}</script>
<script type="module">
{viewer_module()}
const S = JSON.parse(document.getElementById('scene').textContent);
const host = document.getElementById('v');
document.getElementById('vmsg').remove();
const api = mountViewer(host, S);
window.viewer = api;
</script></body></html>"""
