"""Paired offline-browser control and alternative selection, fresh processes for both."""

import argparse
import json
from pathlib import Path

from field_regions import FieldTrial
from probe_interaction import compare


def measure(browser, model):
    records = []
    for alt in (False, True):
        initial = None
        for variant in (None, FieldTrial):
            rows = compare(browser, model, alt=alt, policy_class=variant)
            if initial is None:
                initial = rows[0]["initial"]
            if initial != rows[0]["initial"]:
                raise ValueError("changed page between arms")
            for row in rows:
                row.update(alt=alt, intervention=bool(variant))
                records.append(row)
                print(
                    alt,
                    bool(variant),
                    row["bound"],
                    row["success"],
                    row.get("offered"),
                    row.get("selected_candidate"),
                    [x["action"] for x in row["observations"]],
                    flush=True,
                )
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("browser", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError("new output required")
    rows = measure(args.browser, args.model)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
