"""Validate a persistent slope estimate on interior, walkway and raised-surface scenarios."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from terrain_suite import execute, scenarios, summarize, run_panel


def main():
    root = Path("runs/go1_grade_20261212")
    root.mkdir(exist_ok=False)
    previous = json.loads(Path("runs/go1_terrain_final_20261212/profile.json").read_text())
    model = Path("runs/unified_depth_gpu_20261212/vision.onnx")
    options = [previous]
    for guard in (0.0, 1.6):
        for speed, lift in ((0.38, 0.0), (0.50, 0.0), (0.56, 0.014)):
            options.append(dict(previous, rate_guard=guard, grade_cruise=speed, grade_lift=lift))
    cases = [s for s in scenarios("dev") if s[2] in ("curb", "ramp", "threshold")]
    data = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for index, profile in enumerate(options):
            jobs = [(root / f"dev_{index}", s, model, profile) for s in cases]
            m = summarize(list(pool.map(execute, jobs)))
            print(
                json.dumps(
                    {
                        "event": "develop",
                        "index": index,
                        "passing": m["passed"],
                        "speed": m["speed_exceeded_ticks"],
                        "falls": m["falls"],
                    }
                ),
                flush=True,
            )
            data.append(m)

    def rank(x):
        return x["collisions"], -x["passed"], x["falls"], x["speed_exceeded_ticks"]

    candidates = [0, *sorted(range(1, len(options)), key=lambda i: rank(data[i]))[:2]]
    scores = {}
    for i in candidates:
        scores[i] = run_panel(root / f"cal{i}", model, options[i], ["calibrate"], 12)["summary"]
    winner = min(scores, key=lambda i: rank(scores[i]))
    (root / "profile.json").write_text(json.dumps(options[winner], indent=2))
    (root / "selection.json").write_text(
        json.dumps(
            {"winner": winner, "choices": options, "development": data, "calibration": scores}, indent=2
        )
    )
    print(json.dumps({"event": "freeze", "index": winner}), flush=True)
    for i in dict.fromkeys([0, winner]):
        run_panel(root / f"locked{i}", model, options[i], ["locked"], 12)
    if winner:
        run_panel(root / "regression", model, options[winner], ["fixed"], 12)


if __name__ == "__main__":
    main()
