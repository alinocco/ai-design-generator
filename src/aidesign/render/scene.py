"""One mesh set for the orbit viewer and the Y-up binary glTF export."""

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import box

from ..geometry.core import opening_polygon, room_polygon, walls_geometry

OAK = "#BC8B61"
WHITE = "#F8F5EA"
SAGE = "#629387"
DARK = "#344954"


def meshes(state, cut=True):
    parts = []
    height = state.plan.ceiling_mm or 2700

    def add(name, shape, z, height, color):
        for poly in getattr(shape, "geoms", [shape]):
            if poly.geom_type != "Polygon" or poly.area < 1:
                continue
            mesh = trimesh.creation.extrude_polygon(poly, height, engine="earcut")
            mesh.apply_translation([0, 0, z])
            mesh.apply_scale([0.001, -0.001, 0.001])
            mesh.visual.face_colors = trimesh.visual.color.hex_to_rgba(color)
            parts.append((name, mesh, color))

    for r in state.plan.rooms:
        tile = r.type in ("bathroom", "toilet", "hall", "balcony")
        add(r.id, room_polygon(r), -95, 95, "#C5D5DA" if tile else "#E7D6BD")
    add(
        "walls", walls_geometry(state.plan), -95, 745 if cut else height + 95, "#A7B2B4"
    )
    for op in state.plan.openings:
        if op.kind == "window":
            add(
                op.id,
                opening_polygon(state.plan, op),
                0,
                330 if cut else 850,
                "#ACD6DF",
            )
        if not cut and height > 2150:
            add(op.id, opening_polygon(state.plan, op), 2150, height - 2150, "#A7B2B4")

    for item in state.layout.items:
        t = item.type
        w, d = item.w, item.d

        def block(x, y, width, depth, z, h, color, item=item, w=w, d=d):
            shape = box(x, y, x + width, y + depth)
            shape = affinity.rotate(shape, item.rotation, origin=(w / 2, d / 2))
            add(
                item.id,
                affinity.translate(shape, item.x - w / 2, item.y - d / 2),
                z,
                h,
                color,
            )

        if t.startswith("bed_"):
            block(0, 0, w, d, 0, 320, OAK)
            block(0, 0, w, 85, 320, 570, OAK)
            block(15, 85, w - 30, d - 100, 320, 185, WHITE)
            block(15, 650, w - 30, d - 665, 505, 60, SAGE)
            for x in [w / 4, 3 * w / 4] if w > 1000 else [w / 2]:
                block(x - 280, 130, 560, 360, 505, 95, "#E1DFD5")
        elif t in ("sofa", "armchair"):
            block(0, 0, w, d, 0, 410, SAGE)
            block(0, 0, w, 200, 410, 450, SAGE)
            for x in (0, w - 135):
                block(x, 200, 135, d - 200, 410, 235, SAGE)
            n = 3 if t == "sofa" else 1
            for j in range(n):
                block(
                    140 + j * (w - 280) / n,
                    210,
                    (w - 280) / n - 8,
                    d - 225,
                    410,
                    90,
                    "#91B9AB",
                )
        elif t in ("desk", "dining_table"):
            block(0, 0, w, d, 700, 55, OAK)
            for x in (45, w - 100):
                for y in (45, d - 100):
                    block(x, y, 55, 55, 0, 700, DARK)
        elif t in ("wardrobe", "hall_wardrobe", "bookcase", "kitchen_run"):
            h = 865 if t == "kitchen_run" else 2050
            block(0, 0, w, d - 25, 0, h, OAK)
            n = max(2, round(w / 550))
            for j in range(n):
                block(j * w / n + 4, d - 25, w / n - 8, 25, 40, h - 40, "#DBBE9A")
            if t == "kitchen_run":
                block(0, 0, w, d, h, 50, WHITE)
                block(90, 60, 480, 425, h + 50, 10, DARK)
                block(w - 620, 60, 510, 420, h + 50, 10, "#A1B8BB")
        elif t == "tv_stand":
            # тумба и телевизор на стене над ней, экраном к дивану
            # (поворот 0 — спинка у стены, «смотрит» в комнату, как и диван)
            block(0, 0, w, d, 0, 450, OAK)
            n = max(2, round(w / 600))
            for j in range(n):
                block(j * w / n + 4, d - 20, w / n - 8, 20, 40, 370, "#DBBE9A")
            sw = min(0.9 * w, 1450.0)  # 65" — 1450 мм; на узкой тумбе экран меньше
            sh = sw * 9 / 16
            x0 = (w - sw) / 2
            z0 = 1000  # низ экрана на кронштейне: центр ~1,4 м — на уровне глаз сидящего чуть выше
            block(x0, 15, sw, 40, z0, sh, "#1E2326")  # корпус вплотную к стене
            block(x0 + 18, 55, sw - 36, 4, z0 + 18, sh - 36, "#33444C")  # экран
        elif t in ("bathtub", "sink", "shower", "toilet"):
            h = {"bathtub": 550, "sink": 850, "shower": 110, "toilet": 420}[t]
            block(0, 0, w, d, 0, h, WHITE)
            block(55, 60, w - 110, d - 110, h, 8, "#B5D9DD")
            if t == "toilet":
                block(0, 0, w, 145, h, 350, WHITE)
        else:
            block(
                0,
                0,
                w,
                d,
                0,
                {"washer": 850, "fridge": 1880}.get(t, 490),
                WHITE if t in ("fridge", "washer") else OAK,
            )
    return parts


def glb(state):
    scene = trimesh.Scene()
    for idx, (name, mesh, _) in enumerate(meshes(state, False)):
        scene.add_geometry(mesh, node_name=f"{name}_{idx}")
    scene.apply_transform(
        trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    )
    return scene.export(file_type="glb")


def figure(state, cut=True):
    import plotly.graph_objects as go

    fig = go.Figure()
    for name, m, color in meshes(state, cut):
        x, y, z = m.vertices.T
        i, j, k = m.faces.T
        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                flatshading=True,
                name=name,
                hoverinfo="name",
                color=color,
                lighting={"ambient": 0.65, "diffuse": 0.75, "specular": 0.12},
            )
        )
    axis = {"visible": False}
    fig.update_layout(
        height=550,
        margin={"l": 0, "r": 0, "b": 0, "t": 0},
        showlegend=False,
        scene={
            "aspectmode": "data",
            "xaxis": axis,
            "yaxis": axis,
            "zaxis": axis,
            "camera": {
                "eye": {"x": 0.9, "y": -1.42, "z": 1.6},
                "projection": {"type": "orthographic"},
            },
        },
    )
    return fig
