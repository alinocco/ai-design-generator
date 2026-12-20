"""Re-run the same critic on the preserved layouts before and after the wall search."""

import csv
from pathlib import Path

from aidesign.catalog import program_for
from aidesign.geometry.clearance import check_layout
from aidesign.geometry.core import room_area_m2
from aidesign.schemas import Layout, Plan
from aidesign.solver.access import repair
from aidesign.solver.room import RoomResult


def replay(plan, original):
    result = original.model_copy(deep=True)
    for r in plan.rooms:
        items = [i for i in original.items if i.room == r.id]
        local = check_layout(plan, Layout(items=items))
        if not any(i.code == "no_passage" for i in local):
            continue
        rr = RoomResult(r.id, items)
        for compact in (False, True):
            trial = repair(
                plan,
                r.id,
                program_for(r.type, room_area_m2(r)),
                rr,
                [],
                [],
                [],
                compact,
            )
            if trial:
                assert {i.id for i in items} <= {i.id for i in trial}
                result.items = [i for i in result.items if i.room != r.id] + trial
                break
    return result


if __name__ == "__main__":
    root = Path("out/replay")
    (root / "after").mkdir(exist_ok=True, parents=True)
    with (root / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "plan",
                "before",
                "after",
                "items_before",
                "items_after",
                "compact_sink",
                "affected",
            ]
        )
        for path in sorted(root.glob("resplan*.json")):
            plan = Plan.model_validate_json(
                (Path("data/resplan") / path.name).read_bytes()
            )
            orig = Layout.model_validate_json(path.read_bytes())
            new = replay(plan, orig)
            a = [
                i.object_id for i in check_layout(plan, orig) if i.code == "no_passage"
            ]
            b = check_layout(plan, new)
            assert not any(i.level == "error" for i in b)
            w.writerow(
                [
                    path.stem,
                    len(a),
                    sum(i.code == "no_passage" for i in b),
                    len(orig.items),
                    len(new.items),
                    sum(i.type == "sink" and i.w == 350 for i in new.items),
                    " ".join(a),
                ]
            )
            (root / "after" / path.name).write_text(
                new.model_dump_json(indent=2), encoding="utf-8"
            )
