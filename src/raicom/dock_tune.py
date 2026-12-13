"""Calibrate final centering and braking against the blue-zone foot judge."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from course_env import CourseEnv
from course_experiment import PRIOR, evaluate_trial
from course_rules import all_feet_inside
from course_scene import FOOT_RADIUS, panel, sample_course
from experiment import save_json


@dataclass(frozen=True)
class DockControl:
    minimum_speed: float
    brake_lead_s: float


class DockEnv(CourseEnv):
    control = None

    def _actuate(self, action, xy, yaw, to_body):
        if self.control is None:
            return super()._actuate(action, xy, yaw, to_body)
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        goal = self.path[-1]
        if all_feet_inside(feet, goal, self.layout.dock_half, FOOT_RADIUS):
            command = np.zeros(3, dtype=np.float32)
        else:
            envelope_center = 0.5 * (feet.min(axis=0) + feet.max(axis=0))
            estimated_end = envelope_center + self.control.brake_lead_s * self.sim.data.qvel[:2]
            offset = to_body @ (goal - estimated_end)
            speed = np.clip(1.85 * offset, -0.34, 0.34)
            active_axes = np.abs(offset) > np.array([0.010, 0.016])
            minimum = self.control.minimum_speed * np.array([1.0, 0.62])
            speed = np.where(active_axes, np.sign(offset) * np.maximum(np.abs(speed), minimum), 0.0)
            command = np.array([*speed, np.clip(-2.0 * yaw, -0.62, 0.62)], dtype=np.float32)
        self.sim.step(command=command)
        return command


def compare(env, trials, act, control):
    env.control = control
    records = [evaluate_trial(env, case, act) for case in trials]
    return {
        "full_score": sum(case["score"] == 10 for case in records),
        "falls": sum(case["fallen"] for case in records),
        "trials": len(records),
        "mean_center_error_m": float(np.mean([
            case["goal_error_m"] if case["goal_error_m"] is not None else 2.0 for case in records
        ])),
        "mean_seconds": float(np.mean([case["steps"] for case in records]) * 0.02),
        "records": records,
    }


def rank(result):
    return (-result["full_score"], result["falls"], result["mean_center_error_m"], result["mean_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    prior = PPO.load(PRIOR, device="cpu")
    rng = np.random.default_rng(261214)
    training = [sample_course(rng, "dock", level, side) for level in range(3) for side in (-1, 1)]
    env = DockEnv()
    zero = np.zeros(7, dtype=np.float32)

    def round1(observation):
        return np.concatenate((prior.predict(observation[:51], deterministic=True)[0], zero[3:]))

    grid = []
    for speed, lead in product((0.14, 0.20, 0.26, 0.32), (0.0, 0.16, 0.30)):
        control = DockControl(speed, lead)
        summary = compare(env, training, lambda _: zero, control)
        grid.append((control, summary))
        print(json.dumps({"control": asdict(control), **{k: v for k, v in summary.items() if k != "records"}}),
              flush=True)
    selected, _ = min(grid, key=lambda candidate: rank(candidate[1]))
    report = {
        "parameters": asdict(selected), "tuning_seed": 261214,
        "grid": [{"parameters": asdict(control), **result} for control, result in grid],
    }
    for split in ("validation", "test"):
        trials = [case for case in panel(split) if case.kind == "dock"]
        report[split] = {
            "round1": compare(env, trials, round1, None),
            "tuned": compare(env, trials, lambda _: zero, selected),
        }
        print(json.dumps({"split": split, "results": {
            k: {a: b for a, b in v.items() if a != "records"} for k, v in report[split].items()
        }}), flush=True)
    save_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
