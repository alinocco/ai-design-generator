"""Small, conservative Russian grammar for explicit local furniture edits."""

import re

from ..catalog import HOME_ROOMS
from .controls import command
from .edit_agent import EditResult
from .resolve import ROOM_STEMS, candidate_types, resolve_room

VERBS = {
    "убери": "Убрать",
    "удали": "Убрать",
    "оставь": "Закрепить",
    "закрепи": "Закрепить",
    "переставь": "Переставить",
    "передвинь": "Переставить",
    "перенеси": "Переставить",
    "добавь": "Добавить",
    "поставь": "Добавить",
}
ROOMS = tuple(stem for stem, _ in ROOM_STEMS)
SKIP = {
    "в",
    "на",
    "из",
    "со",
    "с",
    "во",
    "у",
    "к",
    "месте",
    "как",
    "есть",
    "пожалуйста",
    "его",
    "ее",
}


def parse_local(state, text):
    text = text.lower().strip().replace("ё", "е")
    if not text or re.search(
        r"\?|\b(почему|можно|если|ли|или|зачем|когда|сколько|вместо|кроме)\b", text
    ):
        raise ValueError("Введите прямую команду без условий и вопросов.")
    text = re.sub(r"\bне трогай\b", "закрепи", text)
    if re.search(r"\bне\b|\d", text):
        raise ValueError("Отрицания и точные сдвиги требуют уточнения.")
    parts = re.split(r"[,;.!\n]+|\s+и\s+", text.strip("!. "))
    changes = EditResult("change", [], [], [], "")
    targets = set()
    for part in parts:
        words = re.findall(r"[а-я]+", part)
        actions = [VERBS[w] for w in words if w in VERBS]
        if len(actions) != 1:
            raise ValueError("Для каждого предмета укажите одно действие.")
        action = actions[0]
        if "окну" in words or "окна" in words:
            if action not in ("Переставить", "Добавить"):
                raise ValueError("Уточните действие у окна.")
            action = "К окну"
        names = []
        room = None
        for n, w in enumerate(words):
            if w in VERBS or w in SKIP or w in ("окну", "окна"):
                continue
            if w.startswith(ROOMS) and (
                not w.startswith(("ванн", "кухонн", "столов"))
                or n
                and words[n - 1] in ("в", "из", "на")
            ):
                rid, warn = resolve_room(state.plan, w)
                if warn or (room and rid != room):
                    raise ValueError(warn or "Выберите одну комнату.")
                room = rid
            else:
                names.append(w)
        phrase = " ".join(names)
        candidates = candidate_types(phrase)
        if not candidates or len(names) > 3:
            raise ValueError("Предмет не распознан. Выберите его в форме.")
        types = {t for t, score in candidates if score == candidates[0][1]}
        if action == "Добавить":
            pairs = [
                (r.id, t)
                for r in state.plan.rooms
                for t in types
                if room in (None, r.id) and r.type in HOME_ROOMS.get(t, ())
            ]
            if len(pairs) != 1:
                raise ValueError("Уточните предмет и комнату для добавления.")
            room, key = pairs[0]
            typ = key
            if any(i.type == key and i.room == room for i in state.layout.items):
                raise ValueError("Такой предмет уже есть в комнате.")
        else:
            hits = [
                i
                for i in state.layout.items
                if i.type in types and room in (None, i.room)
            ]
            if len(hits) != 1:
                raise ValueError(
                    f"Для «{phrase}» найдено предметов: {len(hits)}. Уточните комнату или выберите предмет в форме."
                )
            item = hits[0]
            key, room, typ = item.id, item.room, item.type
            if any(key.startswith(i.id + "_") for i in state.layout.items):
                raise ValueError(
                    "Эта часть комплекта редактируется вместе с основным предметом."
                )
        if (room, typ) in targets:
            raise ValueError("Для одного предмета задано несколько действий.")
        targets.add((room, typ))
        edit = command(state, action, room, key)
        for c in edit.constraints:
            c.id = f"{c.comment_id}_c{len(changes.constraints) + 1}"
            changes.constraints.append(c)
        changes.move.extend(edit.move)
        if room not in changes.rooms:
            changes.rooms.append(room)
    return changes
