"""Train and compare Go1 velocity correction policies on the CPU."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from inspection_env import InspectionEnv, make_panel

MOTION_SETTINGS = {"balanced": 1.0, "stop_weighted": 3.0}
ZERO = np.zeros(3, dtype=np.float32)


def episode(env, act, trial):
    observation, _ = env.reset(options={"trial": trial})
    linear_errors = []
    angular_errors = []
    stops = []
    max_tilt = 0.0
    step_count = 0
    stop_origin = None
    while True:
        before_xy = env.sim.data.qpos[:2].copy()
        observation, _, failed, completed, info = env.step(act(observation))
        step_count += 1
        max_tilt = max(max_tilt, info["tilt_deg"])
        if not failed and info["stopping"]:
            if stop_origin is None:
                stop_origin = before_xy
            if info["end_segment"]:
                stops.append({
                    "drift_m": float(np.linalg.norm(info["xy"] - stop_origin)),
                    "end_speed_mps": float(np.linalg.norm(info["measured"][:2])),
                    "end_yaw_rate_radps": float(abs(info["measured"][2])),
                })
                stop_origin = None
        elif not failed:
            error = info["target"] - info["measured"]
            linear_errors.append(float(np.linalg.norm(error[:2])))
            angular_errors.append(float(abs(error[2])))
        if failed or completed:
            return {
                "trial": asdict(trial),
                "completed": bool(completed),
                "failed": bool(failed),
                "floor_collision": bool(info["floor_collision"]),
                "steps": step_count,
                "linear_mae_mps": float(np.mean(linear_errors)) if linear_errors else None,
                "yaw_mae_radps": float(np.mean(angular_errors)) if angular_errors else None,
                "max_tilt_deg": max_tilt,
                "stops": stops,
            }


def summarize(episodes):
    # Missing maneuvers after a fall must not make a policy rank higher.
    complete = [run for run in episodes if run["completed"]]
    stops = [stop for run in complete for stop in run["stops"]]
    result = {
        "episodes": len(episodes),
        "completed": len(complete),
        "failed": len(episodes) - len(complete),
        "floor_collisions": sum(run["floor_collision"] for run in episodes),
        "stop_events": len(stops),
        "linear_mae_mps": float(np.mean([run["linear_mae_mps"] for run in complete])) if complete else None,
        "yaw_mae_radps": float(np.mean([run["yaw_mae_radps"] for run in complete])) if complete else None,
        "stop_drift_p95_m": float(np.percentile([stop["drift_m"] for stop in stops], 95)) if stops else None,
        "stop_end_speed_mean_mps": float(np.mean([stop["end_speed_mps"] for stop in stops])) if stops else None,
        "stop_end_yaw_mean_radps": float(np.mean([stop["end_yaw_rate_radps"] for stop in stops])) if stops else None,
        "peak_tilt_deg": max(run["max_tilt_deg"] for run in episodes),
    }
    result["selection_cost"] = (
        result["linear_mae_mps"] / 0.16 + result["yaw_mae_radps"] / 0.40
        + result["stop_drift_p95_m"] / 0.12
        + result["stop_end_speed_mean_mps"] / 0.14
        + result["stop_end_yaw_mean_radps"] / 0.30
    ) if complete and stops else None
    return result


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluate(directory, name, split, model=None):
    env = InspectionEnv()
    act = (lambda _: ZERO) if model is None else (lambda obs: model.predict(obs, deterministic=True)[0])
    episodes = [episode(env, act, trial) for trial in make_panel(split)]
    metrics = summarize(episodes)
    save_json(directory / f"{split}_{name}.json", {"metrics": metrics, "episodes": episodes})
    print(json.dumps({"event": "evaluation", "split": split, "policy": name, **metrics}), flush=True)
    return metrics


class TrainingLog(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory
        self.started = time.monotonic()
        self.next_checkpoint = 12_288

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        seconds = time.monotonic() - self.started
        episodes = self.model.ep_info_buffer
        row = {
            "event": "rollout",
            "steps": self.num_timesteps,
            "seconds": round(seconds, 2),
            "fps": round(self.num_timesteps / seconds, 1),
            "mean_reward": float(np.mean([entry["r"] for entry in episodes])) if episodes else None,
            "mean_episode_steps": float(np.mean([entry["l"] for entry in episodes])) if episodes else None,
        }
        print(json.dumps(row, allow_nan=False), flush=True)
        with (self.directory / "updates.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")
        if self.num_timesteps >= self.next_checkpoint:
            self.model.save(self.directory / "latest.tmp.zip")
            (self.directory / "latest.tmp.zip").replace(self.directory / "latest.zip")
            self.next_checkpoint += 12_288


def train(directory, *, stop_weight, seed, workers, steps):
    directory.mkdir()
    constructors = [lambda: Monitor(InspectionEnv(stop_weight=stop_weight)) for _ in range(workers)]
    env = SubprocVecEnv(constructors, start_method="spawn")
    try:
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            seed=seed,
            n_steps=256,
            batch_size=128,
            n_epochs=6,
            learning_rate=2.5e-4,
            gamma=0.992,
            gae_lambda=0.95,
            ent_coef=0.001,
            policy_kwargs={"net_arch": [48, 48], "log_std_init": -1.1},
        )
        # Zero deterministic correction at initialization matches the prior policy.
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
        model.learn(total_timesteps=steps, callback=TrainingLog(directory))
        model.save(directory / "final.zip")
        return model
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=49_152, help="environment steps per PPO candidate")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.steps < 256 or args.steps % (args.workers * 256):
        parser.error("workers must be 1–8 and steps a positive multiple of workers × 256")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", {
        "seed": args.seed,
        "workers": args.workers,
        "steps_per_candidate": args.steps,
        "stop_weights": MOTION_SETTINGS,
        "device": "cpu",
        "upstream_revision": "60878341072256ccc68f6118ec23a298c55e1bb9",
    })
    policies = {"upstream": None}
    validation = {"upstream": evaluate(args.output, "upstream", "validation")}
    for name, stop_weight in MOTION_SETTINGS.items():
        print(json.dumps({"event": "training", "policy": name, "stop_weight": stop_weight}), flush=True)
        policies[name] = train(
            args.output / name,
            stop_weight=stop_weight,
            seed=args.seed,
            workers=args.workers,
            steps=args.steps,
        )
        validation[name] = evaluate(args.output, name, "validation", policies[name])

    def rank(name):
        cost = validation[name]["selection_cost"]
        return validation[name]["failed"], float("inf") if cost is None else cost

    selected = min(validation, key=rank)
    test = {"upstream": evaluate(args.output, "upstream", "test")}
    if selected != "upstream":
        test[selected] = evaluate(args.output, selected, "test", policies[selected])
    save_json(args.output / "summary.json", {
        "selected_on_validation": selected,
        "validation": validation,
        "test": test,
    })
    print(json.dumps({"event": "complete", "selected": selected}), flush=True)


if __name__ == "__main__":
    main()
