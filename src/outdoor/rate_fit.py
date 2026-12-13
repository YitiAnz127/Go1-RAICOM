"""Paired assessment of rate-aware position servo feedback for the Go1 model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from terrain_suite import execute, scenarios, summarize, run_panel


def rank(metrics):
    return (
        metrics["collisions"],
        -metrics["passed_within_rate"],
        -metrics["passed"],
        metrics["falls"],
        metrics["speed_exceeded_ticks"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = json.loads(Path("runs/go1_grade_20261212/profile.json").read_text())
    model = Path("runs/unified_depth_gpu_20261212/vision.onnx")
    candidates = [base]
    for limit, damping in ((0.62, 2.6), (0.54, 3.1), (0.45, 3.2), (0.62, 4.2)):
        for slew in (0.0, 0.76, 0.56):
            candidates.append(dict(base, brake_at=limit, rate_guard=damping, slew_fraction=slew))
    tests = [s for s in scenarios("dev") if s[2] in ("threshold", "curb", "ramp") and s[3] <= 7230312]
    results = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i, c in enumerate(candidates):
            rows = list(pool.map(execute, [(args.output / f"dev{i}", s, model, c) for s in tests]))
            m = summarize(rows)
            results.append(m)
            print(
                json.dumps(
                    {
                        "event": "screen",
                        "candidate": i,
                        "passed": m["passed"],
                        "rate_pass": m["passed_within_rate"],
                        "ticks": m["speed_exceeded_ticks"],
                    }
                ),
                flush=True,
            )
    scores = {}
    for i in [0, *sorted(range(1, len(results)), key=lambda j: rank(results[j]))[:2]]:
        scores[i] = run_panel(args.output / f"validation{i}", model, candidates[i], ["rate_val"], 12)[
            "summary"
        ]
    winner = min(scores, key=lambda i: rank(scores[i]))
    (args.output / "profile.json").write_text(json.dumps(candidates[winner], indent=2))
    (args.output / "selection.json").write_text(
        json.dumps(
            {"winner": winner, "profiles": candidates, "validation": scores, "development": results},
            indent=2,
        )
    )
    for i in dict.fromkeys((winner, 0)):
        run_panel(args.output / f"test{i}", model, candidates[i], ["rate_test"], 12)
    if winner:
        run_panel(args.output / "fixed", model, candidates[winner], ["fixed"], 12)


if __name__ == "__main__":
    main()
