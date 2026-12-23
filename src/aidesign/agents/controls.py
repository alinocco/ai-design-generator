"""Structured alternative to parsing a sentence. Both enter Orchestrator.apply."""

from ..schemas import Constraint, ConstraintSource, Rule
from .edit_agent import EditResult

ACTIONS = {
    "Переставить": None,
    "Закрепить": Rule.keep,
    "Убрать": Rule.exclude,
    "К окну": Rule.near,
    "Увеличить проход": Rule.min_clearance,
    "Добавить": Rule.require,
}


def command(state, action, room, subject, mm=1000):
    rule = ACTIONS[action]
    cid = f"cm{len(state.comments) + 1}"
    move = []
    cons = []
    if rule != Rule.require:
        item = next(i for i in state.layout.items if i.id == subject and i.room == room)
        if rule is None:
            move = [item.id]
        elif rule != Rule.keep:
            subject = item.type
    if rule:
        cons.append(
            Constraint(
                id=cid + "_c1",
                source=ConstraintSource.user,
                comment_id=cid,
                room=room,
                kind="hard",
                subject=subject,
                rule=rule,
                target="window" if rule == Rule.near else None,
                params={"mm": mm} if rule == Rule.min_clearance else {},
            )
        )
    return EditResult("change", cons, move, [room], "")
