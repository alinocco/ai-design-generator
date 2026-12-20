"""Local Streamlit client. Run from the project root."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st
from shapely.geometry import Polygon

from aidesign.agents import LLMError, Orchestrator, make_client
from aidesign.agents.controls import command
from aidesign.agents.norms import review
from aidesign.catalog import CATALOG, HOME_ROOMS
from aidesign.geometry.clearance import check_layout
from aidesign.geometry.core import room_area_m2, total_area_m2
from aidesign.geometry.validate import Issue, validate_plan
from aidesign.render.scene import figure, glb
from aidesign.render.svg import render_plan
from aidesign.schemas import Brief, Occupants, Plan, ProjectState, RoomType, Rule, Stage
from aidesign.schemas.plan import ROOM_NAMES_RU
from aidesign.solver import generate_layout
from aidesign.store import VersionStore

st.set_page_config(page_title="Контур · Планировка", layout="wide")
ss = st.session_state
store = VersionStore()
st.markdown(
    """<style>
.block-container{padding-top:2.4rem;max-width:1480px}
h1,h2,h3{letter-spacing:-.03em}
[data-testid="stSidebar"]{background:#edf3f1}
[data-testid="stMetricValue"]{font-size:1.55rem}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Обмерщик распознаёт помещения…")
def read_plan(data, suffix):
    if suffix == ".json":
        obj = json.loads(data)
        return Plan.model_validate(obj.get("plan", obj))
    from aidesign.recognition import recognize

    with TemporaryDirectory() as d:
        path = Path(d) / ("input" + suffix)
        path.write_bytes(data)
        return recognize(path).plan


def start():
    st.subheader("Новый проект")
    f = st.file_uploader(
        "План · JSON, PNG или JPEG", type=["json", "png", "jpg", "jpeg"]
    )
    lower = st.file_uploader("Этаж снизу · совмещённый JSON", type=["json"])
    p = (
        read_plan(f.getvalue(), Path(f.name).suffix.lower())
        if f
        else read_plan(Path("data/demo/demo_48.json").read_bytes(), ".json")
    )
    if lower:
        p.below_rooms = read_plan(lower.getvalue(), ".json").rooms
    if any(
        max(
            Polygon(r.polygon).bounds[j + 2] - Polygon(r.polygon).bounds[j]
            for j in (0, 1)
        )
        > 50000
        for r in p.rooms
    ):
        st.error("Проверьте масштаб. Сторона комнаты больше 50 м.")
        return
    if not p.rooms or any(
        not Polygon(r.polygon).is_valid for r in p.rooms + p.below_rooms
    ):
        st.error("Нет помещений или ошибка контура. Проверьте разметку.")
        return
    if f:
        st.image(render_plan(p))
        with st.expander("Проверить назначение комнат", expanded=True):
            for r in p.rooms:
                r.type = st.selectbox(
                    f"{r.id} · {room_area_m2(r):.1f} м²",
                    list(RoomType),
                    index=list(RoomType).index(r.type),
                    format_func=ROOM_NAMES_RU.get,
                )
    else:
        st.caption("Без файла откроется демоквартира из презентации.")
    if f:
        for i in validate_plan(p):
            if i.level == "warning":
                st.warning(i.message)
        if not st.checkbox("Проверены масштаб, стены и комнаты"):
            return
    errors = [i for i in validate_plan(p) if i.level == "error"]
    if errors:
        for i in errors:
            st.error(i.message)
        return
    use = st.toggle("Текстовый бриф через LLM")
    if use:
        st.caption("Текст и описание помещений будут переданы провайдеру из .env.")
        text = st.text_area("Пожелания", "Двое взрослых, работаем из дома.")
    else:
        adults = st.radio("Взрослых", [1, 2], index=1, horizontal=True)
        remote = st.checkbox("Работа из дома", True)
    if st.button("Построить планировку", type="primary", width="stretch"):
        pid = "studio_" + uuid4().hex[:10]
        with st.spinner("Планировщик и Критик проверяют комнаты…"):
            if use:
                turn = Orchestrator(make_client(), store).start(p, text, pid)
                state = turn.state
                ss.notice = " ".join(turn.warnings)
            else:
                brief = Brief(occupants=Occupants(adults=adults, remote_work=remote))
                res = generate_layout(p, brief)
                state = ProjectState(
                    project_id=pid,
                    plan=p,
                    layout=res.layout,
                    brief=brief,
                    stage=Stage.layout,
                    note="Первая расстановка",
                )
                store.save(state)
                ss.notice = ""
            ss.pid = pid
            st.rerun()


def commit(turn):
    if not turn.changed:
        st.warning(turn.reply)
        for msg in turn.warnings:
            st.caption(msg)
        return
    ss.notice = " ".join([turn.state.note or "", *turn.warnings])
    st.rerun()


def controls(s):
    st.subheader("Правка")
    orch = Orchestrator(None, store)
    mode = st.radio(
        "Ввод",
        ["По предмету", "Текст · LLM"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode.startswith("Текст"):
        st.caption("План, список мебели и текст передаются провайдеру из .env.")
        text = st.text_area(
            "Комментарий", placeholder="Стол в спальне убери, кровать оставь на месте"
        )
        if st.button("Отправить", disabled=not text.strip()):
            commit(Orchestrator(make_client(), store).comment(s, text))
        return
    rooms = {r.id: r for r in s.plan.rooms}
    rid = st.selectbox(
        "Комната", list(rooms), format_func=lambda x: rooms[x].display_name + " · " + x
    )
    # Пристройки состоят в комплекте. Отдельный перенос не определён.
    items = {
        i.id: i
        for i in s.layout.items
        if i.room == rid
        and not any(i.id.startswith(j.id + "_") for j in s.layout.items)
    }
    locked = {c.subject for c in s.constraints if c.rule == Rule.keep}
    add = st.checkbox("Добавить предмет", value=not items)
    if add:
        types = [
            t
            for t, rs in HOME_ROOMS.items()
            if rooms[rid].type in rs and not any(i.type == t for i in items.values())
        ]
        if not types:
            st.caption("Нет доступных дополнений для этой комнаты.")
            return
        target = st.selectbox(
            "Из каталога", types, format_func=lambda t: CATALOG[t].name_ru
        )
        action = "Добавить"
    elif items:
        target = st.selectbox(
            "Предмет",
            list(items),
            format_func=lambda k: CATALOG[items[k].type].name_ru + " · " + k,
        )
        actions = (
            ["Открепить"]
            if target in locked
            else ["Переставить", "Закрепить", "Убрать", "К окну", "Увеличить проход"]
        )
        action = st.selectbox("Действие", actions)
        if action == "Убрать":
            st.caption("Убираются все предметы этого типа в выбранной комнате.")
    else:
        return
    mm = (
        st.slider("Перед предметом, мм", 600, 1800, 1000, 50)
        if action == "Увеличить проход"
        else 1000
    )
    if st.button("Применить", type="primary", width="stretch"):
        if action == "Открепить":
            commit(orch.unlock(s, target))
        else:
            ed = command(s, action, rid, target, mm)
            commit(orch.apply(s, ed, f"{action} · {target}", target))


with st.sidebar:
    st.markdown("### Контур  /  Студия")
    try:
        start()
    except Exception as e:  # noqa: BLE001 - malformed uploads must not hide an open project
        st.error(f"Проверьте план и настройки. {e}")
    ids = sorted(
        (d.name for d in Path("projects").glob("studio_*") if store.versions(d.name)),
        reverse=True,
    )
    if ids:
        st.divider()
        pick = st.selectbox(
            "Сохранённые проекты",
            ids,
            index=ids.index(ss.pid) if ss.get("pid") in ids else 0,
        )
        if st.button("Открыть проект"):
            ss.pid = pick
            ss.notice = ""
            st.rerun()

if not ss.get("pid"):
    st.title("Планировка квартиры")
    st.write(
        "Проверьте назначение комнат и нажмите «Построить планировку» в боковой панели."
    )
    st.image(
        render_plan(
            Plan.model_validate_json(Path("data/demo/demo_48.json").read_bytes())
        )
    )
    st.stop()

s = store.load(ss.pid)
p = s.plan
issues = (
    validate_plan(p) + check_layout(p, s.layout) + review(p, s.layout, s.constraints)
)
for rid, keys in s.layout.unplaced.items():
    issues.append(
        Issue(
            level="warning",
            code="not_placed",
            object_id=rid,
            message=f"{rid} — не поместились обязательные предметы: {', '.join(keys)}.",
        )
    )
st.caption(f"КОНТУР     /     {ss.pid}     /     ВЕРСИЯ {s.version}")
st.title("Планировка квартиры")
a, b, c, d = st.columns(4)
a.metric("Площадь без балкона", f"{total_area_m2(p):.1f} м²")
b.metric("Предметов", len(s.layout.items))
c.metric("Ошибок", sum(i.level == "error" for i in issues))
d.metric("Замечаний", sum(i.level == "warning" for i in issues))
for issue in issues:
    if issue.level == "error" or issue.code in ("no_passage", "not_placed"):
        (st.error if issue.level == "error" else st.warning)(issue.message)
if ss.get("notice"):
    st.info(ss.notice)
left, right = st.columns([2.4, 1], gap="large")
with right:
    try:
        controls(s)
    except (LLMError, ValueError, FileExistsError) as e:
        st.error(f"Правка не применена. {e}")
with left:
    mode = st.radio(
        "Просмотр",
        ["План", "3D", "Проверки", "История"],
        horizontal=True,
        label_visibility="collapsed",
    )
    svg = render_plan(p, s.layout, issues)
    if mode == "План":
        st.image(svg, width="stretch")
    elif mode == "3D":
        st.plotly_chart(
            figure(s, st.checkbox("Показать стены в разрезе", True)), width="stretch"
        )
        st.caption(
            "Вращайте мышью. Высоты условные. В GLB стены имеют полную высоту 2,7 м."
        )
    elif mode == "Проверки":
        st.caption(
            "Предварительная проверка. Нужна экспертная оценка. Проходы по настройкам проекта 700 мм, в санузлах 600 мм."
        )
        for i in sorted(issues, key=lambda x: x.level):
            (st.error if i.level == "error" else st.warning)(i.message)
    else:
        v = st.selectbox("Посмотреть версию", store.versions(s.project_id)[::-1])
        old = store.load(ss.pid, v)
        st.write(old.note)
        if old.parent_version:
            prev = store.load(ss.pid, old.parent_version)
            a = {i.id: i for i in prev.layout.items}
            b = {i.id: i for i in old.layout.items}
            for k in sorted(a.keys() | b.keys()):
                if a.get(k) != b.get(k):
                    what = (
                        "добавлен"
                        if k not in a
                        else "убран"
                        if k not in b
                        else "изменён"
                    )
                    st.text(f"{k} · {what}")
        st.image(render_plan(old.plan, old.layout))
        if v != s.version and st.button("Восстановить как новую версию"):
            new = old.next_version(f"Восстановлена версия {v}")
            new.version, new.parent_version = s.version + 1, s.version
            store.save(new)
            ss.notice = new.note
            st.rerun()
    a, b, c = st.columns(3)
    stem = f"{s.project_id}_v{s.version}"
    a.download_button("План SVG", svg, stem + ".svg", "image/svg+xml")
    b.download_button(
        "Проект JSON", s.model_dump_json(indent=2), stem + ".json", "application/json"
    )
    c.download_button("Модель GLB", glb(s), stem + ".glb", "model/gltf-binary")
