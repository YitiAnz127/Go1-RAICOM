"""Tune terrain-aware swing clearance on the three-tier Go1 simulation."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from course_env import COMMAND_LIMIT, CourseEnv
from course_experiment import PRIOR, evaluate_trial
from course_scene import panel, sample_course
from experiment import save_json
from inspection_env import RESIDUAL_LIMIT


@dataclass(frozen=True)
class StairControl:
    lookahead_m: float
    clearance_scale: float
    forward_boost_mps: float


class StairEnv(CourseEnv):
    control = None

    @staticmethod
    def foot_forward(angles):
        hip, knee = angles[:, 1], angles[:, 2]
        return -0.213 * (np.sin(hip) + np.sin(hip + knee))

    def _actuate(self, action, xy, yaw, to_body):
        settings = self.control
        if settings is None:
            return super()._actuate(action, xy, yaw, to_body)
        reference = self._reference(xy, yaw, to_body)
        command = np.clip(reference + RESIDUAL_LIMIT * action[:3], -COMMAND_LIMIT, COMMAND_LIMIT)
        ascent = self.sim.data.qpos[0] < 1.08 and self.path_index == 0
        if ascent and abs(yaw) < 0.52:
            command[0] = min(COMMAND_LIMIT[0], command[0] + settings.forward_boost_mps)
        raw = self.policy.action(self.sim.observe(command))
        action_scale = float(self.sim.spec["control"]["action_scale"])
        nominal = (self.sim.default_pose + action_scale * raw).reshape(4, 3)
        actual = self.sim.data.qpos[7:].reshape(4, 3)
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        advance = to_body.T @ np.array([settings.lookahead_m, 0.0])
        rise = np.maximum(self._surface_height(feet + advance) - self._surface_height(feet), 0.0)
        swing = self.foot_forward(nominal) - self.foot_forward(actual) > 0.006
        lift = np.where(swing, settings.clearance_scale * rise / 0.16, 0.0)
        lift = np.clip(lift, 0.0, 0.72)
        nominal[:, 1] += 0.5 * lift
        nominal[:, 2] -= lift
        targets = np.clip(nominal.ravel(), self.sim.model.actuator_ctrlrange[:, 0],
                          self.sim.model.actuator_ctrlrange[:, 1])
        self.sim.step(command=command, action=(targets - self.sim.default_pose) / action_scale)
        return reference


def compare(env, cases, action, control):
    env.control = control
    episodes = [evaluate_trial(env, trial, action) for trial in cases]
    return {
        "trials": len(episodes),
        "full_score": sum(r["score"] == 30 for r in episodes),
        "partial_score": sum(r["score"] == 20 for r in episodes),
        "points": sum(r["score"] for r in episodes),
        "falls": sum(r["fallen"] for r in episodes),
        "top_foot_contacts": sum(r["stairs_top_feet"] for r in episodes),
        "off_course": sum(r["off_course"] for r in episodes),
        "records": episodes,
    }


def rank(result):
    return (-result["points"], result["falls"], result["off_course"], -result["top_foot_contacts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    prior = PPO.load(PRIOR, device="cpu")
    rng = np.random.default_rng(261218)
    training = [sample_course(rng, "stairs", level, side) for level in range(3) for side in (-1, 1)]
    env = StairEnv()

    def action(observation):
        return np.concatenate((prior.predict(observation[:51], deterministic=True)[0], np.zeros(4)))

    grid = []
    for lookahead, clearance, boost in product((0.090, 0.140), (0.75, 1.25), (0.0, 0.12, 0.24)):
        plan = StairControl(lookahead, clearance, boost)
        result = compare(env, training, action, plan)
        grid.append((plan, result))
        print(json.dumps({"plan": asdict(plan), **{k: v for k, v in result.items() if k != "records"}}), flush=True)
    picked, _ = min(grid, key=lambda row: rank(row[1]))
    report = {
        "parameters": asdict(picked), "tuning_seed": 261218,
        "grid": [{"parameters": asdict(plan), **result} for plan, result in grid],
    }
    for split in ("validation", "test"):
        stairs = [case for case in panel(split) if case.kind == "stairs"]
        report[split] = {
            "round1": compare(env, stairs, action, None),
            "tuned": compare(env, stairs, action, picked),
        }
        print(json.dumps({"split": split, "results": {
            k: {a: b for a, b in v.items() if a != "records"} for k, v in report[split].items()
        }}), flush=True)
    save_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
