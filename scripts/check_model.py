"""Integration check on the supplied demonstration state. Sends no personal plans."""

from pathlib import Path

from aidesign.agents import Orchestrator, make_client
from aidesign.schemas import ProjectState, Rule

s = ProjectState.model_validate_json(Path("out/showcase/v1.json").read_bytes())
client = make_client()
for text in [
    "Убери рабочий стол из спальни",
    "Кровать в спальне оставь на месте",
    "Сколько комнат в квартире?",
]:
    t = Orchestrator(client).comment(s, text)
    if text.startswith("Убери"):
        assert t.changed and not any(i.id == "r2_desk" for i in t.state.layout.items)
    elif text.startswith("Кровать"):
        assert t.changed and any(
            c.rule == Rule.keep and c.subject == "r2_bed" for c in t.state.constraints
        )
    else:
        assert not t.changed
    print(text, t.changed, t.rooms, client.log[-1].response, flush=True)
