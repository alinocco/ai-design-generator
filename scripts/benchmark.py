"""Run from repository root with installed package."""

import csv
import sys
from pathlib import Path

from aidesign.schemas import Plan
from aidesign.solver import generate_layout

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["plan", "rooms", "missing_rooms", "errors", "passage", "items"])
for path in sorted(Path("data/resplan").glob("*.json"))[:60]:
    plan = Plan.model_validate_json(path.read_bytes())
    result = generate_layout(plan, time_limit=1)
    writer.writerow(
        [
            path.stem,
            len(plan.rooms),
            len(result.unplaced),
            sum(i.level == "error" for i in result.issues),
            sum(i.code == "no_passage" for i in result.issues),
            len(result.layout.items),
        ]
    )
    sys.stdout.flush()
