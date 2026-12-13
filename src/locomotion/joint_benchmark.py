"""Replay previous failures and evaluate new joint weights under controlled shifts."""

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from bar_tune import Hop
from course_scene import CourseTrial, SceneGeometry
from experiment import save_json
from joint_data import JointCase, TRAIN_SEED
from joint_env import JointCourseEnv, SpeedGuide
from joint_experiment import summarize
from joint_policy import JOINTS

LEGACY = {
    "stairs": Path("runs/stairs_20261209/summary.json"),
    "bar": Path("runs/bar_landing_20261209/summary.json"),
}


def legacy_panel(task):
    report = json.loads(LEGACY[task].read_text(encoding="utf-8"))
    rows = report["test"]["tuned" if task == "stairs" else "hop"]["records"]
    return [
        (JointCase(f"legacy-{i:02d}", 2, CourseTrial(**row["trial"])), 0)
        for i, row in enumerate(rows)
    ]


def shifted_panel(task):
    rng = np.random.default_rng(847661)
    heights = (0.047, 0.059, 0.081) if task == "stairs" else (0.030, 0.046, 0.069)
    result = []
    for level, height in enumerate(heights):
        for i in range(12):
            kind = "stairs" if task == "stairs" else ("bar_start", "bar_finish")[i % 2]
            geometry = SceneGeometry(height, (0.53, 0.60)[i % 2], (0.125, 0.145)[i % 2],
                                     task == "stairs", (0.74, 0.97)[i % 2] if task == "bar" else 0.0)
            trial = CourseTrial(kind, level, (-1, 1)[i % 2], float(rng.uniform(0.40, 1.16)),
                                float(rng.uniform(0.12, 1.15)), float(rng.uniform(-0.15, 0.15)),
                                float(rng.uniform(-0.26, 0.26)))
            result.append((
                JointCase(f"shift-{level}-{i:02d}", level, trial, geometry,
                          height_bias=float(rng.uniform(-0.017, 0.017)), height_noise=0.008),
                i % 2,
            ))
    return result


class DelayedEnv(JointCourseEnv):
    lag = 0

    def reset(self, *, seed=None, options=None):
        self.pending_targets = deque()
        return super().reset(seed=seed, options=options)

    def _actuate(self, action, xy, yaw, to_body):
        self.pending_targets.append(action.copy())
        if len(self.pending_targets) <= self.lag:
            delayed = self.pending_targets[0]
        else:
            delayed = self.pending_targets.popleft()
        return super()._actuate(delayed, xy, yaw, to_body)


def measure(env, cases, model):
    rows = []
    for case, lag in cases:
        env.lag = lag
        obs, _ = env.reset(seed=TRAIN_SEED, options={"case": case})
        peak_change = 0.0
        while True:
            anchor = obs[-2 * JOINTS:-JOINTS]
            action = anchor if model is None else model.predict(obs, deterministic=True)[0]
            scale = float(env.sim.spec["control"]["action_scale"])
            peak_change = max(peak_change, float(np.max(np.abs(action - anchor))) * scale)
            obs, _, done, timeout, info = env.step(action)
            if done or timeout:
                rows.append({
                    "case": case.to_json(), "lag_ticks": lag, "steps": env.step_count,
                    "max_requested_joint_change_rad": peak_change, **info,
                })
                break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    task = config["task"]
    torch.set_num_threads(1)
    original = root / summary["best_trainable_checkpoint"]
    selection_path = root / "weight_selection.json"
    if selection_path.exists():
        selected = root / json.loads(selection_path.read_text(encoding="utf-8"))["selected_checkpoint"]
    else:
        selected = original
    controllers = {"guide": None, "joint_actor": PPO.load(selected, device="cpu")}
    if selected != original:
        controllers["before_weight_mix"] = PPO.load(original, device="cpu")
    with np.load(root / "speed_guide.npz") as data:
        guide = SpeedGuide(data)
    results = {"task": task, "checkpoint": selected.name, "original_checkpoint": original.name, "panels": {}}
    for name, cases in (("legacy_replay", legacy_panel(task)), ("shifted_holdout", shifted_panel(task))):
        pair = {}
        for controller, actor in controllers.items():
            env = DelayedEnv(task=task, bank=(), speed_guide=guide, hop=Hop(**config["hop_parameters"]))
            rows = measure(env, cases, actor)
            metric = summarize(rows, task)
            metric["by_level"] = {
                level: summarize([r for r in rows if r["case"]["trial"]["level"] == level], task)
                for level in range(3)
            }
            pair[controller] = {"metrics": metric, "episodes": rows}
            print(json.dumps({"panel": name, "controller": controller, **metric}), flush=True)
        results["panels"][name] = pair
    save_json(root / "benchmark.json", results)


if __name__ == "__main__":
    main()
