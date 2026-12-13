"""Select one controller on development terrain, then evaluate on frozen panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from terrain_suite import execute, scenarios, summarize, run_panel


def options():
    # Same profile acts on every layout. The controller only sees depth, IMU and target vector.
    base = {"extra_wait": 0.55, "lock_edge": True, "low_speed_bias": 0.075, "yaw_gain": 1.12}
    yield {}
    for flat in (False, True):
        for gain, speed, brace in (
            (0.0, 0.47, 0.0),
            (0.20, 0.46, 0.38),
            (0.5, 0.56, 0.5),
            (0.75, 0.46, 0.28),
            (0.38, 0.61, 0.0),
            (1.15, 0.46, 0.25),
        ):
            yield dict(
                base, flat=flat, lift_gain=gain, crossing_speed=speed, brace=brace, step_lift=0.052
            )


def score(m):
    return (-m["passed"], m["collisions"], m["falls"], m["mean_time_s"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plans = list(options())
    scenes = [
        s
        for s in scenarios("dev")
        if s[2] in ("threshold", "curb", "pedestrian", "edge") and s[3] in (7230310, 7230311)
    ]
    rows = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, plan in enumerate(plans):
            jobs = [(args.output / f"search{index}", s, args.model, plan) for s in scenes]
            results = list(pool.map(execute, jobs))
            m = summarize(results)
            rows[index] = {"profile": plan, "summary": m}
            print(
                json.dumps(
                    {
                        "stage": "screen",
                        "i": index,
                        "passed": m["passed"],
                        "falls": m["falls"],
                        "collisions": m["collisions"],
                        "layout": m["by_layout"],
                    }
                ),
                flush=True,
            )
    choices = [0, *sorted(range(1, len(plans)), key=lambda i: score(rows[i]["summary"]))[:3]]
    val = {}
    for index in choices:
        report = run_panel(
            args.output / f"validation{index}", args.model, plans[index], ["val"], args.workers
        )
        val[index] = report["summary"]
    best = min(choices, key=lambda i: score(val[i]))
    (args.output / "selection.json").write_text(
        json.dumps({"screen": rows, "validation": val, "best": best}, indent=2)
    )
    (args.output / "profile.json").write_text(json.dumps(plans[best], indent=2))
    print(json.dumps({"stage": "selected", "best": best, "profile": plans[best]}), flush=True)


if __name__ == "__main__":
    main()
