"""Search obstacle clearances on the development split, using finer contact dynamics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from terrain_suite import execute, scenarios, summarize, run_panel
from experiment import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads(Path("runs/go1_depth_validation_20261212/profile.json").read_text())
    model = Path("runs/unified_depth_gpu_20261212/vision.onnx")
    base.update(integration_ms=2)
    candidates = [base]
    rng = np.random.default_rng(20261209)
    for i in range(24):
        candidates.append(
            dict(
                base,
                crossing_speed=float(rng.uniform(0.35, 0.77)),
                lift_gain=float(rng.uniform(0.17, 1.20)),
                step_lift=float(rng.uniform(0.03, 0.085)),
                hip_lift=float(rng.uniform(0.35, 1.07)),
                bend_bias=float(rng.uniform(-0.1, 0.13)),
                brace=float(rng.uniform(0, 0.65)),
                velocity_damping=float(rng.uniform(0.01, 0.18)),
            )
        )
    cases = [
        s
        for s in scenarios("dev")
        if s[2] in ("threshold", "curb") and s[3] in (7230310, 7230311, 7230312)
    ]
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, p in enumerate(candidates):
            rows = list(
                pool.map(execute, [(args.output / f"dev{index}", case, model, p) for case in cases])
            )
            m = summarize(rows)
            reports.append(m)
            print(
                json.dumps(
                    {
                        "event": "dev",
                        "index": index,
                        "passed": m["passed"],
                        "falls": m["falls"],
                        "speed": m["speed_exceeded_ticks"],
                        "by_layout": m["by_layout"],
                    }
                ),
                flush=True,
            )

    def rank(m):
        return (-m["passed"], m["collisions"], m["falls"], m["speed_exceeded_ticks"], m["mean_time_s"])

    val = {}
    for i in dict.fromkeys([0, *sorted(range(len(reports)), key=lambda j: rank(reports[j]))[:3]]):
        val[i] = run_panel(args.output / f"val{i}", model, candidates[i], ["val"], args.workers)[
            "summary"
        ]
    chosen = min(val, key=lambda i: rank(val[i]))
    save_json(
        args.output / "selection.json",
        {"candidates": candidates, "dev": reports, "validation": val, "best": chosen},
    )
    save_json(args.output / "profile.json", candidates[chosen])
    print(json.dumps({"event": "selected", "index": chosen, "profile": candidates[chosen]}), flush=True)


if __name__ == "__main__":
    main()
