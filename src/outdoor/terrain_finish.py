"""Choose a single Go1 terrain profile before measuring the final transfer splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from terrain_suite import execute, scenarios, summarize, run_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = Path("runs/unified_depth_gpu_20261212/vision.onnx")
    profile = json.loads(Path("runs/go1_precise_contacts_20261212/profile.json").read_text())
    options = [profile]
    for guard in (0.0, 0.48, 1.8):
        for slope in (0.0, 0.39, 0.53):
            options.append(dict(profile, rate_guard=guard, incline_speed=slope, pedestrian_realign=True))
    scenes = [s for s in scenarios("dev") if s[2] in ("threshold", "ramp", "curb", "pedestrian")]
    trials = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, settings in enumerate(options):
            jobs = [(args.output / f"develop_{index}", s, model, settings) for s in scenes]
            measurements = summarize(list(pool.map(execute, jobs)))
            trials.append(measurements)
            print(
                json.dumps(
                    {
                        "event": "screen",
                        "index": index,
                        "passed": measurements["passed"],
                        "falls": measurements["falls"],
                        "hits": measurements["collisions"],
                        "speed": measurements["speed_exceeded_ticks"],
                    }
                ),
                flush=True,
            )

    def rank(m):
        return (m["collisions"], -m["passed"], m["falls"], m["speed_exceeded_ticks"])

    finalists = sorted(range(1, len(options)), key=lambda i: rank(trials[i]))[:2]
    validation = {
        0: json.loads(Path("runs/go1_precise_contacts_20261212/val17/summary.json").read_text())[
            "summary"
        ]
    }
    for idx in finalists:
        validation[idx] = run_panel(
            args.output / f"val_{idx}", model, options[idx], ["val"], args.workers
        )["summary"]
    best = min(validation, key=lambda i: rank(validation[i]))
    (args.output / "selection.json").write_text(
        json.dumps(
            {"profiles": options, "development": trials, "validation": validation, "chosen": best},
            indent=2,
        )
    )
    (args.output / "profile.json").write_text(json.dumps(options[best], indent=2))
    print(json.dumps({"event": "freeze", "best": best, "profile": options[best]}), flush=True)
    # Test only after the selection is on disk; no transfer layout feeds model selection.
    for group in ("fixed", "4900", "5200", "final"):
        run_panel(args.output / group, model, options[best], [group], args.workers)


if __name__ == "__main__":
    main()
