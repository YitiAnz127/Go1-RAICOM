"""Go1 velocity residuals for two baffle turns and a four-foot parking task."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from course_env import CourseEnv
from course_experiment import RewardLog
from course_rules import all_feet_inside
from course_scene import FOOT_RADIUS, sample_course
from experiment import save_json
from joint_data import TRAIN_SEED
from joint_experiment import JointPPO


class Precision(CourseEnv):
    go1_limits = True

    def __init__(self):
        super().__init__(dense=True)
        self.motor_space = self.action_space
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (22,), dtype=np.float32)
        self.delta = np.zeros(3, np.float32)

    def features(self):
        xy, rotation, yaw, to_body = self._kinematics()
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        goal = self.path[self.path_index] - xy
        center = (feet.max(axis=0) + feet.min(axis=0)) * 0.5
        command = self._reference(xy, yaw, to_body)
        return np.concatenate(
            (
                goal * 2,
                command,
                rotation[2],
                self.sim.data.qvel[:2],
                self.sim.data.qvel[3:6],
                [self.path_index / 4, float(self.kind == "dock"), np.sin(yaw), np.cos(yaw)],
                (center - xy) * 10,
                self.delta,
            )
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if options is None:
            if seed is not None:
                self.np_random = np.random.default_rng(seed)
            kind = str(self.np_random.choice(["dock", "baffle"]))
            options = {"trial": sample_course(self.np_random, kind)}
            seed = None
        self.delta.fill(0.0)
        super().reset(seed=seed, options=options)
        return self.features(), {}

    def _actuate(self, action, xy, yaw, to_body):
        command = self._reference(xy, yaw, to_body)
        if self.kind == "dock":
            feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
            if all_feet_inside(feet, self.path[-1], self.layout.dock_half, FOOT_RADIUS):
                self.sim.step(command=(0.0, 0.0, 0.0))
                return np.zeros(3)
            center = (feet.max(axis=0) + feet.min(axis=0)) * 0.5
            offset = to_body @ (self.path[-1] - center - 0.30 * self.sim.data.qvel[:2])
            speed = np.clip(1.85 * offset, -0.34, 0.34)
            moving = np.abs(offset) > [0.010, 0.016]
            speed = np.where(moving, np.sign(offset) * np.maximum(np.abs(speed), [0.20, 0.124]), 0.0)
            command = np.r_[speed, np.clip(-2 * yaw, -0.62, 0.62)]
        target = command + action[:3] * np.array([0.10, 0.095, 0.19])
        self.sim.step(command=target)
        return command

    def step(self, action):
        self.delta += 0.65 * (np.clip(action, -1, 1) - self.delta)
        reward = 0.0
        terms = {}
        for _ in range(4):
            _, r, done, timeout, info = super().step(np.r_[self.delta, np.zeros(4)])
            reward += r
            for k, v in info["reward_components"].items():
                terms[k] = terms.get(k, 0.0) + v
            if done or timeout:
                break
        terms["timeout"] = -9.0 * timeout
        terms["finish"] = 10.0 * (info["score"] > 0)
        info["reward_components"] = terms
        return self.features(), reward + terms["timeout"] + terms["finish"], done, timeout, info


def start_worker(paths):
    global env, models
    torch.set_num_threads(1)
    env = Precision()
    models = {k: PPO.load(path, device="cpu") if path else None for k, path in paths.items()}


def evaluate_case(case):
    out = {}
    for k, model in models.items():
        obs, _ = env.reset(options={"trial": case})
        while True:
            action = np.zeros(3) if model is None else model.predict(obs, deterministic=True)[0]
            obs, _, done, timeout, info = env.step(action)
            if done or timeout:
                out[k] = {
                    n: info[n]
                    for n in (
                        "score",
                        "fallen",
                        "baffle_contacts",
                        "goal_error_m",
                        "timeout",
                        "numeric_failure",
                    )
                }
                out[k].update(ticks=env.step_count, angle_clips=env.sim.limit_clips)
                break
    return {"trial": vars(case), "results": out}


def panel(paths, split, directory):
    rng = np.random.default_rng(
        np.random.SeedSequence([TRAIN_SEED, 521 if split == "validation" else 552])
    )
    cases = []
    for kind in ("baffle", "dock"):
        for level in range(3):
            for i in range(8 if split == "validation" else 16):
                tr = sample_course(rng, kind, level, (-1, 1)[i % 2])
                cases.append(replace(tr, payload_kg=float(rng.uniform(0.12, 1.1))))
    with ProcessPoolExecutor(max_workers=10, initializer=start_worker, initargs=(paths,)) as pool:
        rows = list(pool.map(evaluate_case, cases))
    stats = {}
    for task in ("baffle", "dock"):
        stats[task] = {}
        for k in paths:
            records = [r["results"][k] for r in rows if r["trial"]["kind"] == task]
            stats[task][k] = {
                "n": len(records),
                "success": sum(x["score"] > 0 for x in records),
                "falls": sum(x["fallen"] for x in records),
                "collisions": sum(bool(x["baffle_contacts"]) for x in records),
                "timeouts": sum(x["timeout"] for x in records),
                "ticks": sum(x["ticks"] for x in records),
            }
    save_json(directory / f"{split}.json", {"metrics": stats, "episodes": rows})
    print(json.dumps({"event": split, "metrics": stats}), flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("Check and select a GPU by physical UUID")
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    vec = SubprocVecEnv([lambda: Monitor(Precision()) for _ in range(12)], start_method="fork")
    try:
        torch.cuda.set_per_process_memory_fraction(0.065)
        policy = JointPPO(
            "MlpPolicy",
            vec,
            device="cuda:0",
            seed=TRAIN_SEED,
            n_steps=128,
            batch_size=256,
            gamma=0.987,
            gae_lambda=0.95,
            n_epochs=10,
            learning_rate=0.00025,
            target_kl=0.018,
            vf_coef=0.32,
            ent_coef=0.0015,
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -0.92},
        )
        torch.nn.init.zeros_(policy.policy.action_net.weight)
        torch.nn.init.zeros_(policy.policy.action_net.bias)
        policy.diagnostic_file = output / "ppo.jsonl"
        policy.checkpoints = (30720,)
        policy.checkpoint_directory = output
        policy.learn(61440, callback=RewardLog(output, "precision", TRAIN_SEED))
        policy.save(output / "final.zip")
    finally:
        vec.close()
    choices = {"prior": None, "middle": output / "step_0030720.zip", "final": output / "final.zip"}
    validation = panel(choices, "validation", output)
    selected = {}
    for task, data in validation.items():
        selected[task] = min(
            data,
            key=lambda k: (
                -data[k]["success"],
                data[k]["falls"],
                data[k]["collisions"],
                data[k]["ticks"],
            ),
        )
    save_json(output / "selection.json", selected)
    tests = panel(choices, "test", output)
    save_json(
        output / "summary.json",
        {
            "test": tests,
            "validation": validation,
            "selected": selected,
            "seed": TRAIN_SEED,
            "device": os.environ["CUDA_VISIBLE_DEVICES"],
        },
    )


if __name__ == "__main__":
    main()
