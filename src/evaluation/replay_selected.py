"""Replay the chosen Go1 RAICOM movement controllers and check the saved contact outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import verify_go1_release as base
from experiment import save_json
from joint_data import JointCase
from large_course_fit import UTILITY
from unified_jump import load_model


def initialize(manifest="runs/active_go1.json"):
    global config, plan_table, ranker, fixed_index, stair_route
    base.initialize()
    config = base.read(manifest)
    if config.get("stair_route"):
        stair_route = base.read(config["stair_route"])
        if stair_route.get("controller") in ("forecast","reflex"):
            import raistair_fit
            if stair_route["controller"] == "reflex":
                from riser_reflex import Reflex
                raistair_fit.env = Reflex(config)
            else:
                from step_predict import Forecast
                raistair_fit.env = Forecast(config)
            raistair_fit.actor = base.PPO.load(config["stairs"], device="cpu")
        else:
            import raistair_robust
            raistair_robust.setup(config)
    profiles = config["motion_profiles"]
    for task, env in (
        ("hurdle", base.jump.env),
        ("stairs", base.stairs),
        ("dock", base.dock),
        ("baffle", base.baffle),
    ):
        env.servo_profile = profiles[task]
    choice = config["takeoff"]
    plan_table = base.read(choice["catalog"])["plans"]
    ranker = load_model(plan_table, choice["weights"], "cpu")
    fixed_index = choice["fixed_index"]


@torch.inference_mode()
def hurdle(item):
    case = JointCase.from_json(item["case"])
    base.jump.center = np.asarray(plan_table[0])
    features = base.jump.approach(case, item["lag"])
    if fixed_index is None:
        x = torch.as_tensor(features, dtype=torch.float32)[None, :]
        points = ranker(x).sigmoid() @ torch.tensor(UTILITY[:3])
        index = int(points[0].argmax())
    else:
        index = fixed_index
    events = base.jump.finish(base.jump.env, plan_table[index])
    sim = base.jump.env.sim
    exceeds = bool(sim.angle_excess or sim.rate_excess or sim.peak_effort > 1.00001)
    return [int(events[0] and not exceeds), *map(int, events[1:]), int(events[0]), int(exceeds)]


def check(job):
    task, index, case, expected = job
    if task == "hurdle":
        observed = hurdle(case)
        passed, strict = observed[4], observed[0]
    elif task == "stairs" and config.get("stair_route"):
        row = dict(**case["final"], bias=(0.,0.,0.))
        if stair_route.get("controller") in ("forecast","reflex"):
            import raistair_fit
            from step_predict import Preview
            result = raistair_fit.rollout((row,Preview(**stair_route["approach"])))
        else:
            import raistair_robust
            from stairs_route import route
            result = raistair_robust.rollout((row,route(row,stair_route)[0]))
        observed = {key:result[key] for key in expected}
        passed, strict = int(result["passed"]), int(result["strict"])
    else:
        observed = base.replay((task, index, case), verify=False)
        passed, strict = int(observed["passed"]), int(observed["strict"])
    if observed != expected:
        raise RuntimeError(f"Outcome changed in {task} case {index}: {observed} vs. {expected}")
    return passed, strict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=10)
    parser.add_argument("--manifest",type=Path,default=Path("runs/active_go1.json"))
    parser.add_argument("--tasks",nargs="+",choices=("stairs","baffle","dock","hurdle"),
                        default=("stairs","baffle","dock","hurdle"))
    args = parser.parse_args()
    manifest = base.read(args.manifest)
    root = Path(manifest["servo_results"])
    jump = base.read(manifest["takeoff"]["test"])
    chosen = jump["model"]
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.manifest,)) as pool:
        for task in args.tasks:
            if task == "hurdle":
                if "outcomes" in jump:
                    old = base.read(jump["scenes"])["episodes"]
                    jobs = [(task,i,r,jump["outcomes"][i]) for i,r in enumerate(old)]
                else:
                    jobs = [(task, i, r, r["outcomes"][chosen]) for i, r in enumerate(jump["episodes"])]
            else:
                saved = base.read(root / f"{task}.json")
                if task == "stairs" and manifest.get("stair_route"):
                    saved["trials"]["selected"] = base.read(manifest["stair_route"])["checks"]
                if task in manifest.get("walking_checks", {}):
                    checks=base.read(manifest["walking_checks"][task])
                    if len(checks)!=len(saved["cases"]):
                        raise ValueError("Length mismatch in the selected walking checks")
                    saved["trials"]["selected"]=checks
                jobs = [
                    (task, i, row, saved["trials"]["selected"][i])
                    for i, row in enumerate(saved["cases"])
                ]
            results = list(pool.map(check, jobs))
            report[task] = {
                "cases": len(jobs),
                "passed": sum(x[0] for x in results),
                "within_limits": sum(x[1] for x in results),
            }
            print(json.dumps({task: report[task]}), flush=True)
    save_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
