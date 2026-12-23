"""Generate offline demo pages and a GLB from the same three project states."""

import json
from pathlib import Path

from plotly.offline import get_plotlyjs

from aidesign.agents import Orchestrator
from aidesign.agents.controls import command
from aidesign.geometry.clearance import check_layout
from aidesign.render.scene import figure, glb
from aidesign.render.svg import render_plan
from aidesign.schemas import Brief, Occupants, Plan, ProjectState, Stage
from aidesign.solver import generate_layout

dest = Path("out/showcase")
dest.mkdir(exist_ok=True, parents=True)
p = Plan.model_validate_json(Path("data/demo/demo_48.json").read_bytes())
brief = Brief(occupants=Occupants(adults=2, remote_work=True))
res = generate_layout(p, brief)
s = ProjectState(
    plan=p, brief=brief, layout=res.layout, project_id="example", stage=Stage.layout
)
orch = Orchestrator(None)
states = [s]
for action, target in [("Закрепить", "r2_bed"), ("Убрать", "r2_desk")]:
    turn = orch.apply(s, command(s, action, "r2", target), action, target)
    assert turn.changed, turn.reply
    s = turn.state
    states.append(s)
for s in states:
    assert not check_layout(p, s.layout)
    (dest / f"v{s.version}.json").write_text(
        s.model_dump_json(indent=2), encoding="utf-8"
    )
    (dest / f"v{s.version}.svg").write_text(render_plan(p, s.layout), encoding="utf-8")
(dest / "scene.glb").write_bytes(glb(states[0]))
html = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Контур · Демоквартира</title><style>
body{background:#edf1ef;color:#152f31;font:16px/1.5 system-ui;margin:0 auto;max-width:1160px;padding:3vw}
h1{font-size:clamp(24px,4vw,48px);letter-spacing:-.04em;margin:8px 0}
small{font-weight:bold;letter-spacing:2px;color:#186d61}
button{color:#13443f;background:white;border:0;border-radius:26px;padding:12px 20px;font:bold 15px system-ui;cursor:pointer;margin:0 6px 12px 0}
button.active{background:#14665b;color:white}section{display:grid;grid-template-columns:1fr 1.15fr;align-items:center;background:white;border-radius:20px;overflow:hidden}
.plan svg{width:100%;height:auto}p{max-width:830px} @media(max-width:850px){section{display:block}}
</style><small>КОНТУР &nbsp; / &nbsp; ДЕМО &nbsp; / &nbsp; 42,4 М²</small>
<h1>Планировка квартиры</h1>
<p>Клиент попросил убрать рабочий стол в спальне и оставить кровать на месте. Переключите версии и сравните план с объёмной моделью.</p>
<button onclick="show(0)" class="active">01 &nbsp; До правки</button><button onclick="show(1)">02 &nbsp; После правки</button>
<section><div class="plan"></div><div id="view"></div></section>
<p>Вращайте модель мышью. Высоты условные, стены показаны в разрезе. Это учебный пример. Для проверки помещений по вертикали нужен план нижнего этажа.</p>"""
pair = [states[0], states[-1]]
html += (
    "<script>"
    + get_plotlyjs()
    + "</script><script>const plans="
    + json.dumps([render_plan(p, s.layout) for s in pair])
    + ";const scenes=["
    + ",".join(figure(s).to_json() for s in pair)
    + """];
function show(i){document.querySelector('.plan').innerHTML=plans[i];
document.querySelectorAll('body>button').forEach((b,j)=>b.classList.toggle('active',i===j));
Plotly.react('view',scenes[i].data,{...scenes[i].layout,uirevision:'same'},{responsive:true,displaylogo:false})}
show(0)</script></html>"""
)
(dest / "Kontur.html").write_text(html, encoding="utf-8")
