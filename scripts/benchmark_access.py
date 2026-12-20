"""Reproducible inspection: keep every layout, not just totals."""

import csv
from pathlib import Path

from aidesign.schemas import Plan, ProjectState, Stage
from aidesign.solver import generate_layout


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "plan",
                "rooms",
                "missing_rooms",
                "errors",
                "passage",
                "items",
                "repaired",
                "details",
            ]
        )
        for path in sorted(Path("data/resplan").glob("*.json"))[:60]:
            plan = Plan.model_validate_json(path.read_bytes())
            result = generate_layout(plan, time_limit=2)
            state = ProjectState(
                plan=plan,
                layout=result.layout,
                project_id=path.stem,
                stage=Stage.layout,
            )
            (root / path.name).write_text(
                state.model_dump_json(indent=2), encoding="utf-8"
            )
            writer.writerow(
                [
                    path.stem,
                    len(plan.rooms),
                    len(result.unplaced),
                    sum(i.level == "error" for i in result.issues),
                    sum(i.code == "no_passage" for i in result.issues),
                    len(result.layout.items),
                    sum(any("перебора" in n for n in r.notes) for r in result.rooms),
                    " ".join(
                        i.object_id or ""
                        for i in result.issues
                        if i.code == "no_passage" or i.level == "error"
                    ),
                ]
            )
            stream.flush()


if __name__ == "__main__":
    run(Path("out/access"))
