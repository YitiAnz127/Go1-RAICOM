"""Select servo feedback on development scenes, evaluate each selected policy and its matched baseline."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json

import numpy as np

import verify_go1_release as audit
from course_scene import sample_course
from descent_rehearsal import courses
from experiment import save_json
from joint_data import TRAIN_SEED
from takeoff_learning import make_cases


TASKS = ("hurdle", "stairs", "baffle", "dock")


def base_profile():
    return {
        "dt": 0.004,
        "iterations": 1,
        "fraction": 1.0,
        "brake": 0.0,
        "margin": 0.0,
        "lead": 0.0,
        "spring": 0.0,
    }


def candidates():
    yield base_profile()
    for dt, iterations in ((0.004, 1), (0.002, 10)):
        for frac, gain, margin, lead, spring in (
            (0.60, 2.1, 0.025, 0.008, 1.1),
            (0.50, 2.6, 0.06, 0.014, 1.9),
            (0.42, 3.35, 0.10, 0.018, 2.7),
            (0.61, 3.55, 0.09, 0.015, 2.3),
            (0.43, 2.9, 0.04, 0.014, 1.75),
            (0.54, 3.1, 0.10, 0.021, 2.1),
        ):
            yield dict(
                dt=dt,
                iterations=iterations,
                fraction=frac,
                brake=gain,
                margin=margin,
                lead=lead,
                spring=spring,
            )


def panel(task, split, repeats):
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [TRAIN_SEED, {"tune": 12801, "val": 12802, "test": 12803}[split], TASKS.index(task)]
        )
    )
    if task in ("dock", "baffle"):
        return [
            {
                "trial": asdict(
                    replace(
                        sample_course(rng, task, i % 3, (-1, 1)[i % 2]),
                        payload_kg=float(rng.uniform(0.04, 1.12)),
                    )
                )
            }
            for i in range(repeats * 3)
        ]
    scenes = courses("train", 6 * repeats) if task == "stairs" else make_cases("train", 6 * repeats)
    result = []
    for i, (scene, lag) in enumerate(scenes):
        h = (
            (0.048, 0.056, 0.064, 0.073, 0.082, 0.090)
            if task == "stairs"
            else (0.047, 0.056, 0.064, 0.074, 0.082, 0.091)
        )
        trial = replace(
            scene.trial,
            start_y=float(rng.uniform(-0.11, 0.11)),
            start_yaw=float(rng.uniform(-0.205, 0.205)),
            friction=float(rng.uniform(0.46, 1.12)),
            payload_kg=float(rng.uniform(0.04, 1.10)),
        )
        geom = replace(scene.geometry, height=h[i % 6])
        case = replace(
            scene,
            case_id=f"servo-{task}-{split}-{i:04d}",
            trial=trial,
            geometry=geom,
            trigger_offset=float(rng.uniform(-0.028, 0.028)) if task == "hurdle" else 0.0,
        )
        if task == "stairs":
            result.append({"final": {"case": case.to_json(), "delay": lag}})
        else:
            result.append({"case": case.to_json(), "lag": lag})
    return result


def rollout(job):
    task, index, case, profile = job
    env = {"stairs": audit.stairs, "hurdle": audit.jump.env, "baffle": audit.baffle, "dock": audit.dock}[
        task
    ]
    env.servo_profile = profile
    return audit.replay((task, index, case), verify=False)


def measure(pool, task, cases, profiles):
    jobs = [(task, i, c, p) for p in profiles for i, c in enumerate(cases)]
    rows = list(pool.map(rollout, jobs, chunksize=1))
    return [rows[i : i + len(cases)] for i in range(0, len(rows), len(cases))]


def metrics(rows):
    result = {"n": len(rows)}
    for key in (
        "strict",
        "passed",
        "fallen",
        "timeout",
        "contact",
        "angle_ticks",
        "speed_ticks",
        "ticks",
    ):
        result[key] = sum(r[key] for r in rows)
    result["max_speed_ratio"] = max(r["peak_speed_ratio"] for r in rows)
    return result


def rank(row):
    return (
        -row["strict"],
        -row["passed"],
        row["fallen"],
        row["contact"],
        row["speed_ticks"] + row["angle_ticks"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {}
    options = list(candidates())
    with ProcessPoolExecutor(args.workers, initializer=audit.initialize) as pool:
        for task in TASKS:
            dev = panel(task, "tune", 3 if task == "hurdle" else 2)
            dev_scores = [metrics(s) for s in measure(pool, task, dev, options)]
            leaders = sorted(range(1, len(options)), key=lambda i: rank(dev_scores[i]))[:3]
            keys = [0, *leaders]
            validation = panel(task, "val", 5)
            val = measure(pool, task, validation, [options[i] for i in keys])
            scores = {i: metrics(r) for i, r in zip(keys, val)}
            winner = min(keys, key=lambda i: rank(scores[i]))
            selected = options[winner]
            print(
                json.dumps(
                    {"event": "selected", "task": task, "index": winner, "validation": scores[winner]}
                ),
                flush=True,
            )
            save_json(
                args.output / f"{task}_selection.json",
                {
                    "profiles": options,
                    "screen": dev_scores,
                    "validation": scores,
                    "winner": winner,
                    "config": selected,
                },
            )
            test = panel(task, "test", 16)
            names = ["previous", "selected"]
            params = [options[0], selected]
            if selected["dt"] != options[0]["dt"]:
                names.append("matched_dt")
                params.append(dict(options[0], dt=selected["dt"], iterations=selected["iterations"]))
            measured = measure(pool, task, test, params)
            report = {n: metrics(data) for n, data in zip(names, measured)}
            result[task] = {"winner": winner, "config": selected, "test": report}
            save_json(
                args.output / f"{task}.json", {"cases": test, "trials": dict(zip(names, measured))}
            )
            save_json(args.output / "summary.json", result)
            print(json.dumps({"event": "test", "task": task, "result": report}), flush=True)


if __name__ == "__main__":
    main()
