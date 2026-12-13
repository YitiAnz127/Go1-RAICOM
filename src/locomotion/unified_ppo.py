"""Continue locomotion policies with one hardware profile and paired full-start tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from course_experiment import RewardLog
from descent_rehearsal import RehearsalEnv, courses
from experiment import episode, summarize, save_json
from go1_limits import limits_for
from inspection_env import InspectionEnv, sample_trial, make_panel
from joint_data import TRAIN_SEED
from joint_experiment import JointPPO

PRIOR = {
    "walk": Path("runs/round1_20261209/balanced/final.zip"),
    "stairs": Path("runs/descent_rehearsal_20261210/final.zip"),
}


class Walk(InspectionEnv):
    def __init__(self):
        super().__init__()
        limits = limits_for(self.sim.model)
        self.sim.model.actuator_ctrlrange[:] = limits

    def step(self, action):
        obs, value, done, timeout, info = super().step(action)
        error = info["target"] - info["measured"]
        components = {"tracking": value, "moving": 0.0, "stationary": 0.0, "drift": 0.0}
        if not done:
            if info["stopping"]:
                if self.brake_origin is None:
                    self.brake_origin = info["xy"].copy()
                drift = np.linalg.norm(info["xy"] - self.brake_origin)
                components["drift"] = -0.55 * min(drift / 0.08, 2.0)
                components["stationary"] = -0.18 * min(np.linalg.norm(error[:2]) / 0.16, 2.0)
            else:
                self.brake_origin = None
                components["moving"] = -0.32 * min(np.linalg.norm(error[:2]) / 0.25, 2.0)
        info.update(kind="walk", score=0, reward_components=components)
        return obs, float(sum(components.values())), done, timeout, info

    def reset(self, **kwargs):
        self.brake_origin = None
        return super().reset(**kwargs)


class Down(RehearsalEnv):
    go1_limits = True


def make_env(task, bank, worker, workers):
    if task == "walk":
        return Monitor(Walk())
    return Monitor(Down(bank=bank[worker::workers], rank=worker))


def worker_setup(task, paths):
    global environment, policies
    torch.set_num_threads(1)
    environment = Walk() if task == "walk" else Down()
    policies = {k: PPO.load(path, device="cpu") for k, path in paths.items()}


def scenario(job):
    task, case = job
    paired = {}
    for name, model in policies.items():
        if task == "walk":
            row = episode(environment, lambda obs: model.predict(obs, deterministic=True)[0], case)
        else:
            tr, delay = case
            reached = environment.run_approach(tr, delay)
            if reached:
                obs = environment.features()
                while True:
                    obs, _, done, timeout, _ = environment.step(
                        model.predict(obs, deterministic=True)[0]
                    )
                    if done or timeout:
                        break
            row = {
                k: environment.last_info[k]
                for k in (
                    "score",
                    "fallen",
                    "off_course",
                    "timeout",
                    "numeric_failure",
                    "stairs_top_feet",
                )
            }
            row.update(
                case=tr.to_json(), delay=delay, reached=reached, clips=environment.sim.limit_clips
            )
        paired[name] = row
    return paired


def panel(task, split):
    if task == "walk":
        if split == "validation":
            return make_panel("validation")
        rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, 8304]))
        return [
            sample_trial(rng, profile)
            for profile in ("approach", "turn", "sidestep", "reverse")
            for _ in range(18)
        ]
    rows = courses(split, 36 if split == "validation" else 96)
    if split == "test":
        rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, 8405]))
        rows = [
            (
                replace(
                    c,
                    case_id="unified-" + c.case_id,
                    trial=replace(
                        c.trial,
                        start_y=float(rng.uniform(-0.12, 0.12)),
                        start_yaw=float(rng.uniform(-0.21, 0.21)),
                        friction=float(rng.uniform(0.45, 1.15)),
                        payload_kg=float(rng.uniform(0.02, 1.05)),
                    ),
                ),
                d,
            )
            for c, d in rows
        ]
    return rows


def assess(task, split, paths, workers, root):
    with ProcessPoolExecutor(
        max_workers=workers, initializer=worker_setup, initargs=(task, paths)
    ) as pool:
        rows = list(pool.map(scenario, [(task, c) for c in panel(task, split)]))
    measures = {}
    for name in paths:
        part = [row[name] for row in rows]
        if task == "walk":
            measures[name] = summarize(part)
        else:
            measures[name] = {
                "n": len(rows),
                "full": sum(r["score"] == 30 for r in part),
                "partial": sum(r["score"] == 20 for r in part),
                "falls": sum(r["fallen"] for r in part),
                "numeric": sum(r["numeric_failure"] for r in part),
                "reached": sum(r["reached"] for r in part),
                "clips": sum(r["clips"] for r in part),
            }
    save_json(root / f"{split}.json", {"metrics": measures, "episodes": rows})
    print(json.dumps({"event": split, "metrics": measures}), flush=True)
    return measures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=PRIOR, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=98304)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    if (
        not 1 <= a.workers <= 16
        or a.steps % (128 * a.workers)
        or a.steps < 128 * a.workers
        or a.epochs < 1
    ):
        p.error("Invalid training budget")
    torch.set_num_threads(1)
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("Select a checked physical GPU by UUID")
    bank = []
    if a.task == "stairs":
        bank = json.loads((PRIOR["stairs"].parent / "reached_states.json").read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    factories = [lambda i=i: make_env(a.task, bank, i, a.workers) for i in range(a.workers)]
    vec = SubprocVecEnv(factories, start_method="fork")
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA isolation failed")
        torch.cuda.set_per_process_memory_fraction(0.065)
        prior = PPO.load(PRIOR[a.task], device="cpu")
        model = JointPPO(
            "MlpPolicy",
            vec,
            device="cuda:0",
            seed=TRAIN_SEED,
            n_steps=128,
            batch_size=256,
            n_epochs=a.epochs,
            learning_rate=0.00012 if a.task == "walk" else 0.00008,
            policy_kwargs=prior.policy_kwargs,
            gamma=prior.gamma,
            gae_lambda=prior.gae_lambda,
            vf_coef=0.34,
            ent_coef=0.0006,
            target_kl=0.019,
            clip_range=0.16,
            max_grad_norm=0.5,
        )
        model.policy.load_state_dict(prior.policy.state_dict())
        model.diagnostic_file = a.output / "ppo.jsonl"
        model.checkpoint_directory = a.output
        model.checkpoints = (a.steps // 2,)
        config = {
            "task": a.task,
            "seed": TRAIN_SEED,
            "steps": a.steps,
            "n_epochs": a.epochs,
            "device": str(model.device),
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "prior": str(PRIOR[a.task]),
            "prior_bank_size": len(bank),
        }
        save_json(a.output / "config.json", config)
        print(json.dumps(config), flush=True)
        model.learn(total_timesteps=a.steps, callback=RewardLog(a.output, a.task, TRAIN_SEED))
        model.save(a.output / "final.zip")
        config["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    finally:
        vec.close()
    paths = {
        "prior": PRIOR[a.task],
        "middle": a.output / f"step_{a.steps//2:07d}.zip",
        "final": a.output / "final.zip",
    }
    validation = assess(a.task, "validation", paths, a.workers, a.output)

    def rank(k):
        m = validation[k]
        if a.task == "walk":
            return (m["failed"], float("inf") if m["selection_cost"] is None else m["selection_cost"])
        return (-m["full"], -m["partial"], m["falls"])

    selected = min(paths, key=rank)
    contender = min(("middle", "final"), key=rank)
    save_json(a.output / "selection.json", {"selected": selected, "contender": contender})
    tests = assess(a.task, "test", {k: paths[k] for k in ("prior", contender)}, a.workers, a.output)
    save_json(
        a.output / "summary.json",
        {
            "config": config,
            "selected": selected,
            "contender": contender,
            "validation": validation,
            "test": tests,
        },
    )


if __name__ == "__main__":
    main()
