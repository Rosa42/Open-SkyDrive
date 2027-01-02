"""Descriptive effect heterogeneity. Never infer ability from the treatment outcome."""

from collections import defaultdict

from procedural_memory.induction import Attempt, classify

from .plan import require
from .receipts import uint
from .report import paired


def analyze(products, *, cheap_calls):
    """Classify only on separate calibration attempts, then pair all held-out arms.

    cheap_calls is a predeclared model-request limit, never a label from the test arm.
    """
    require(uint(cheap_calls), "cost cutoff")
    require(products["summary"]["complete_and_safe"], "incomplete or unsafe sample")
    cases = defaultdict(dict)
    calibration = defaultdict(list)
    for row in products["scenarios"]:
        scene = row["scene"]
        if row["phase"] == "calibration":
            calibration[scene].append(row)
        else:
            cases[scene][row["arm"]] = row
    require(cases.keys() == calibration.keys(), "unpaired roster")
    labels = []
    groups = defaultdict(list)
    for scene, arms in cases.items():
        require(set(arms) == set("ABCD"), "missing contrast")
        repeats = calibration[scene]
        group = classify(
            Attempt(
                r["repeat"],
                r["reward"],
                bool(r["rework"]),
                r["calls"] <= cheap_calls,
                r["status"] == "scored" and not r["serious"],
            )
            for r in repeats
        )
        reasons = {r["failure"] for r in repeats if r["failure"] != "none"}
        failure = "multiple" if len(reasons) > 1 else next(iter(reasons), "none")
        domain = arms["A"]["domain"]
        labels.append(dict(scene=scene, domain=domain, calibration_group=group, failure=failure))
        for axis, label in (("capability", group), ("task_type", domain), ("error", failure)):
            groups[axis, label].append(arms)

    return dict(
        suite=products["summary"]["suite"],
        cheap_calls=cheap_calls,
        labels=labels,
        contrasts={
            axis + "/" + label: {
                a + "-" + b: paired([(arms[a], arms[b]) for arms in subset]) for a, b in ("DB", "DA", "CA", "BA")
            }
            for (axis, label), subset in sorted(groups.items())
        },
    )
