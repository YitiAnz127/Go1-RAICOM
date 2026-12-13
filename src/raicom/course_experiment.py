"""Compare task rewards and PPO learning rates from the same Go1 checkpoint."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from course_env import CourseEnv
from course_rules import MAX_POINTS
from course_scene import KINDS, panel
from experiment import save_json

VARIANTS = {
    "terminal": {"dense": False, "learning_rate": 2.5e-4, "vf_coef": 0.5},
    "dense": {"dense": True, "learning_rate": 2.5e-4, "vf_coef": 0.5},
    "dense_lr_low": {"dense": True, "learning_rate": 1.0e-4, "vf_coef": 0.5},
    "dense_vf_low": {"dense": True, "learning_rate": 2.5e-4, "vf_coef": 0.25},
}
PRIOR = Path("runs/round1_20261209/balanced/final.zip")
PPO_FIELDS = {
    "policy_gradient_loss": "train/policy_gradient_loss",
    "value_loss": "train/value_loss",
    "entropy_loss": "train/entropy_loss",
    "approx_kl_last_epoch": "train/approx_kl",
    "clip_fraction": "train/clip_fraction",
    "last_minibatch_loss": "train/loss",
    "explained_variance": "train/explained_variance",
    "policy_std": "train/std",
    "optimizer_epochs": "train/n_updates",
}


def append_json(path, value):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, allow_nan=False) + "\n")


class DiagnosticsPPO(PPO):
    diagnostic_file = None

    def train(self):
        super().train()
        if self.diagnostic_file is None:
            return
        row = {"steps": self.num_timesteps}
        for label, field in PPO_FIELDS.items():
            value = float(self.logger.name_to_value[field])
            row[label] = value if np.isfinite(value) else None
        append_json(self.diagnostic_file, row)


class RewardLog(BaseCallback):
    def __init__(self, output, name, seed):
        super().__init__()
        self.path = output / "reward.jsonl"
        self.name = name
        self.seed = seed
        self.started = time.monotonic()
        self.rewards = {}
        self.samples = Counter()
        self.finished = Counter()
        self.scores = Counter()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            kind = info["kind"]
            self.samples[kind] += 1
            self.rewards.setdefault(kind, Counter()).update(info["reward_components"])
            if done:
                self.finished[kind] += 1
                self.scores[kind] += info["score"]
        return True

    def _on_rollout_end(self):
        row = {
            "steps": self.num_timesteps,
            "seconds": round(time.monotonic() - self.started, 3),
            "steps_by_task": dict(self.samples),
            "episodes_by_task": dict(self.finished),
            "score_by_task": dict(self.scores),
            "reward_per_step": {
                task: {k: v / self.samples[task] for k, v in values.items()}
                for task, values in self.rewards.items()
            },
        }
        append_json(self.path, row)
        if self.num_timesteps % (self.model.n_steps * self.model.n_envs * 8) == 0:
            print(json.dumps({
                "event": "progress", "variant": self.name, "seed": self.seed,
                "steps": row["steps"], "seconds": row["seconds"],
                "episodes_by_task": row["episodes_by_task"], "score_by_task": row["score_by_task"],
            }), flush=True)
        self.rewards.clear()
        self.samples.clear()
        self.finished.clear()
        self.scores.clear()


def warm_start(model, prior):
    """Copy the trained 51-input/3-output actor into the augmented controller."""
    source = prior.policy
    dest = model.policy
    old_first = source.mlp_extractor.policy_net[0]
    new_first = dest.mlp_extractor.policy_net[0]
    if old_first.in_features != 51 or new_first.in_features != 69:
        raise ValueError("Unexpected actor feature mapping")
    with torch.no_grad():
        new_first.weight.zero_()
        new_first.weight[:, :51].copy_(old_first.weight)
        new_first.bias.copy_(old_first.bias)
        dest.mlp_extractor.policy_net[2].load_state_dict(source.mlp_extractor.policy_net[2].state_dict())
        dest.action_net.weight.zero_()
        dest.action_net.bias.zero_()
        dest.action_net.weight[:3].copy_(source.action_net.weight)
        dest.action_net.bias[:3].copy_(source.action_net.bias)
        dest.log_std[:3].copy_(source.log_std)
    probe = np.random.default_rng(10).normal(0, 0.1, (4, 69)).astype(np.float32)
    old_action, _ = prior.predict(probe[:, :51], deterministic=True)
    new_action, _ = model.predict(probe, deterministic=True)
    np.testing.assert_allclose(old_action, new_action[:, :3], atol=1e-6)
    np.testing.assert_array_equal(new_action[:, 3:], 0.0)


def train(output, name, settings, prior, seed, workers, steps):
    output.mkdir()
    constructors = [lambda: Monitor(CourseEnv(dense=settings["dense"])) for _ in range(workers)]
    env = SubprocVecEnv(constructors, start_method="spawn")
    try:
        model = DiagnosticsPPO(
            "MlpPolicy", env, device="cpu", seed=seed, n_steps=256,
            batch_size=128, n_epochs=6, learning_rate=settings["learning_rate"],
            gamma=0.992, gae_lambda=0.95, ent_coef=0.001, vf_coef=settings["vf_coef"],
            policy_kwargs={"net_arch": [48, 48], "log_std_init": -1.3},
        )
        warm_start(model, prior)
        model.diagnostic_file = output / "ppo.jsonl"
        model.learn(total_timesteps=steps, callback=RewardLog(output, name, seed))
        model.save(output / "final.zip")
        return model
    finally:
        env.close()


def evaluate_trial(env, trial, action):
    observation, _ = env.reset(options={"trial": trial})
    walked = Counter()
    while True:
        observation, _, terminated, truncated, info = env.step(action(observation))
        walked.update(info["reward_components"])
        if terminated or truncated:
            return {
                "trial": asdict(trial), "steps": env.step_count, **info,
                "reward_components": dict(walked),
            }


def summarize(records):
    per_task = {}
    for kind in KINDS:
        rows = [r for r in records if r["trial"]["kind"] == kind]
        max_points = MAX_POINTS["bar" if kind.startswith("bar") else kind]
        per_task[kind] = {
            "episodes": len(rows),
            "full_score": sum(r["score"] == max_points for r in rows),
            "partial_score": sum(0 < r["score"] < max_points for r in rows),
            "average_points": float(np.mean([r["score"] for r in rows])),
            "falls": sum(r["fallen"] for r in rows),
            "contacts": sum(bool(r["bar_contacts"] or r["baffle_contacts"]) for r in rows),
            "off_course": sum(r["off_course"] for r in rows),
            "timeouts": sum(r["timeout"] for r in rows),
            "finished_crossing": sum(r["finished"] for r in rows),
            "bar_airborne": sum(r["bar_airborne"] for r in rows),
            "stair_top_feet_mean": float(np.mean([r["stairs_top_feet"] for r in rows])),
            "stair_body_contacts": sum(r["stairs_body_contact"] for r in rows),
            "mean_seconds": float(np.mean([r["steps"] for r in rows]) * 0.02),
        }
    return {
        "motion_subscore_of_80": sum(r["average_points"] for r in per_task.values()),
        "total_falls": sum(r["falls"] for r in per_task.values()),
        "total_contacts": sum(r["contacts"] for r in per_task.values()),
        "off_course": sum(r["off_course"] for r in per_task.values()),
        "numeric_failures": sum(r["numeric_failure"] for r in records),
        "tasks": per_task,
    }


def evaluate(directory, name, split, model, *, round1=False, smoke=False):
    env = CourseEnv(dense=True)

    def action(observation):
        if model is None:
            return np.zeros(7, dtype=np.float32)
        if round1:
            return np.concatenate((model.predict(observation[:51], deterministic=True)[0], np.zeros(4)))
        return model.predict(observation, deterministic=True)[0]

    cases = panel(split)
    if smoke:
        cases = [next(case for case in cases if case.kind == kind) for kind in KINDS]
    records = [evaluate_trial(env, trial, action) for trial in cases]
    result = summarize(records)
    save_json(directory / f"{split}_{name}.json", {"summary": result, "episodes": records})
    print(json.dumps({
        "event": "evaluation", "split": split, "policy": name,
        "motion_subscore_of_80": result["motion_subscore_of_80"], "falls": result["total_falls"],
        "contacts": result["total_contacts"],
        "full_score": {kind: result["tasks"][kind]["full_score"] for kind in KINDS},
    }), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=65_536)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261209, 20261210])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.steps < 256 or args.steps % (args.workers * 256):
        parser.error("steps must be positive and divisible by workers × 256, with 1–8 workers")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("duplicate seed or variant")
    torch.set_num_threads(1)
    destination = args.output
    destination.mkdir(parents=True, exist_ok=False)
    prior = PPO.load(args.prior, device="cpu")
    save_json(destination / "config.json", {
        "workers": args.workers, "steps": args.steps, "seeds": args.seeds,
        "variants": {name: VARIANTS[name] for name in args.variants},
        "prior": str(args.prior), "smoke": args.smoke,
    })
    val = {
        "reference": evaluate(destination, "reference", "validation", None, smoke=args.smoke),
        "round1": evaluate(destination, "round1", "validation", prior, round1=True, smoke=args.smoke),
    }
    for name in args.variants:
        for seed in args.seeds:
            run_name = f"{name}_{seed}"
            print(json.dumps({"event": "training", "variant": name, "seed": seed}), flush=True)
            model = train(destination / run_name, name, VARIANTS[name], prior, seed, args.workers, args.steps)
            val[run_name] = evaluate(destination, run_name, "validation", model, smoke=args.smoke)
            save_json(destination / "validation.json", val)
    cohorts = {name: (name,) for name in ("reference", "round1")}
    cohorts.update({name: tuple(f"{name}_{seed}" for seed in args.seeds) for name in args.variants})
    ranking = {
        name: {
            metric: float(np.mean([val[run][metric] for run in runs]))
            for metric in ("motion_subscore_of_80", "total_falls", "total_contacts", "off_course")
        }
        for name, runs in cohorts.items()
    }
    choice = min(ranking, key=lambda k: (
        -ranking[k]["motion_subscore_of_80"], ranking[k]["total_falls"], ranking[k]["total_contacts"],
        ranking[k]["off_course"],
    ))
    test = {}
    if not args.smoke:
        for name in dict.fromkeys(("reference", "round1", *cohorts[choice])):
            model = None if name == "reference" else prior if name == "round1" else PPO.load(
                destination / name / "final.zip", device="cpu"
            )
            test[name] = evaluate(destination, name, "test", model, round1=name == "round1")
    save_json(destination / "summary.json", {
        "selected_on_validation": choice, "validation_ranking": ranking,
        "validation": val, "test": test,
    })
    print(json.dumps({"event": "complete", "selected": choice}), flush=True)


if __name__ == "__main__":
    main()
