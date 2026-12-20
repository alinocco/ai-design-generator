"""Re-solve only rooms where an exact door approach intersects a body."""

import csv
from pathlib import Path

from aidesign.agents.audit import inspect_state
from aidesign.schemas import ProjectState
from aidesign.solver import generate_layout

root = Path("out/access")
rows = list(csv.DictReader((root / "summary.csv").open(encoding="utf-8")))
for row in rows:
    path = root / (row["plan"] + ".json")
    s = ProjectState.model_validate_json(path.read_bytes())
    bad = {i.object_id for i in inspect_state(s) if i.code == "blocked_approach"}
    if not bad:
        continue
    rooms = sorted({i.room for i in s.layout.items if i.id in bad})
    result = generate_layout(s.plan, previous=s.layout, rooms=rooms, time_limit=2)
    new = s.model_copy(update={"layout": result.layout})
    print(row["plan"], rooms, len(s.layout.items), len(new.layout.items), flush=True)
    if (
        any(
            i.level == "error" or i.code in ("no_passage", "blocked_approach")
            for i in inspect_state(new)
        )
        or new.layout.unplaced != s.layout.unplaced
    ):
        print("Rejected")
        continue
    backup = root / "original"
    backup.mkdir(exist_ok=True)
    (backup / path.name).write_bytes(path.read_bytes())
    path.write_text(new.model_dump_json(indent=2), encoding="utf-8")
    row["items"] = len(new.layout.items)
    row["details"] = "approach: " + ", ".join(rooms)
with (root / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
