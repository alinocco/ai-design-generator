"""Recompute checks without rerunning the solver."""

import csv
from pathlib import Path

from aidesign.agents.audit import inspect_state, report_for
from aidesign.geometry.clearance import check_layout
from aidesign.schemas import ProjectState

root = Path("out/access")
rows = list(csv.DictReader((root / "summary.csv").open(encoding="utf-8")))
assert len(rows) == len({row["plan"] for row in rows}) == 60
with (root / "audit.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(
        [
            "plan",
            "passage",
            "without_doors",
            "conflicts",
            "unknown",
            "manual",
            "compact",
            "codes",
        ]
    )
    for row in rows:
        s = ProjectState.model_validate_json(
            (root / (row["plan"] + ".json")).read_bytes()
        )
        assert len(s.layout.items) == int(row["items"])
        assert len(s.layout.unplaced) == int(row["missing_rooms"])
        issues = inspect_state(s)
        report = report_for(s, issues)
        count = sum(i.code == "no_passage" for i in check_layout(s.plan, s.layout))
        assert count == int(row["passage"])
        writer.writerow(
            [
                row["plan"],
                count,
                sum(r["Подход от двери"] == "Не проверено" for r in report["rooms"]),
                *report["counts"].values(),
                sum(i.code == "compact_size" for i in issues),
                " ".join(sorted({i.code for i in issues})),
            ]
        )
