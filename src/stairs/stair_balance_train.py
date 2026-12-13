"""Fixed-seed continuation for hind-foot support on high stairs."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from bar_tune import Hop
from course_scene import CourseTrial, SceneGeometry
from experiment import save_json
from joint_benchmark import DelayedEnv, shifted_panel
from joint_data import JointCase, TRAIN_SEED, training_cases
from joint_env import SpeedGuide
from joint_experiment import CurriculumLog, JointPPO, episode, rank, summarize
from joint_policy import JointPolicy, actor_weights, policy_kwargs, weight_delta
from stair_balance import BalanceSettings, StairBalanceEnv

PRIOR_RUN = Path("runs/joint_stairs_20261209")
PRIOR_WEIGHTS = PRIOR_RUN / "weight_mix_25.zip"


def hard_bank(small=False):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, 909]))
    bank = training_cases("stairs", case_count=24 if small else 1536)
    heights = ((0.043, 0.052, 0.060), (0.054, 0.064, 0.072, 0.078),
               (0.065, 0.074, 0.081, 0.087, 0.095))
    return [
        replace(case, geometry=replace(case.geometry, height=float(rng.choice(heights[case.stage]))))
        for case in bank
    ]


def test_panel(split):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, {"validation": 941, "test": 947}[split]]))
    cases = []
    repeats = 3 if split == "validation" else 8
    for level, height in enumerate((0.061, 0.074, 0.083, 0.090)):
        for i in range(repeats):
            trial = CourseTrial(
                "stairs", level, (-1, 1)[i % 2], float(rng.uniform(0.47, 1.13)),
                float(rng.uniform(0.03, 0.9)), float(rng.uniform(-0.105, 0.105)),
                float(rng.uniform(-0.19, 0.19)),
            )
            case = JointCase(f"rear-{split}-{level}-{i}", 2, trial,
                             SceneGeometry(height, (0.538, 0.599)[i % 2], (0.124, 0.138)[i % 2], True),
                             height_bias=float(rng.uniform(-0.008, 0.008)), height_noise=0.004)
            cases.append((case, (i // 2) % 2))
    return cases


def assess(directory, env, model, name, split, cases):
    rows = []
    for case, lag in cases:
        env.lag = lag
        rows.append({**episode(env, case, model), "lag_ticks": lag})
    metrics = summarize(rows, "stairs")
    metrics["by_height"] = [
        {"height_cm": 100*height, **summarize(
            [r for r in rows if r["case"]["geometry"]["height"] == height], "stairs")}
        for height in sorted({case.geometry.height for case, _ in cases})
    ]
    if "rear_tiers" in rows[0]:
        metrics["both_rear_above_floor"] = sum(min(row["rear_tiers"]) >= 1 for row in rows)
    save_json(directory / f"{split}_{name}.json", {"metrics": metrics, "episodes": rows})
    print(json.dumps({"event": split, "policy": name, "n": metrics["cases"], "full": metrics["full_score"],
                      "partial": metrics["partial_score"], "falls": metrics["falls"],
                      "rear_support": metrics.get("both_rear_above_floor")}), flush=True)
    return metrics


class BalanceLog(CurriculumLog):
    def __init__(self, directory, steps):
        super().__init__(directory, "stairs", steps)
        self.rehearsed = set()

    def _on_step(self):
        self.rehearsed.update(row["case_id"] for row in self.locals["infos"] if row["rehearsed"])
        return super()._on_step()

    def _on_training_end(self):
        super()._on_training_end()
        save_json(self.output / "rehearsed_cases.json", sorted(self.rehearsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=294912)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rollout = args.workers * 256
    if not 1 <= args.workers <= 16 or args.steps < rollout or args.steps % rollout:
        parser.error("steps must be a positive multiple of workers × 256")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((PRIOR_RUN / "config.json").read_text(encoding="utf-8"))
    with np.load(PRIOR_RUN / "speed_guide.npz") as f:
        speed = SpeedGuide(f)
    hop = Hop(**cfg["hop_parameters"])
    bank = hard_bank(args.smoke)
    settings = BalanceSettings()
    save_json(args.output / "training_cases.json", [case.to_json() for case in bank])
    save_json(args.output / "config.json", {
        "training_seed": TRAIN_SEED, "steps": args.steps, "workers": args.workers, "settings": asdict(settings),
        "prior": str(PRIOR_WEIGHTS), "learning_rate": 3.0e-5, "target_kl": 0.017, "n_epochs": 5,
    })
    prior = PPO.load(PRIOR_WEIGHTS, device="cpu")
    initial = actor_weights(prior.policy)
    shared = {"task": "stairs", "speed_guide": speed, "hop": hop}
    factories = [
        lambda i=i: Monitor(StairBalanceEnv(**shared, bank=bank, rank=i, workers=args.workers,
                                           settings=settings, rehearse=True))
        for i in range(args.workers)
    ]
    vec = SubprocVecEnv(factories, start_method="spawn")
    try:
        model = JointPPO(
            JointPolicy, vec, seed=TRAIN_SEED, device="cpu", n_steps=256, batch_size=256, n_epochs=5,
            learning_rate=3.0e-5, gamma=0.993, gae_lambda=0.95, clip_range=0.16, target_kl=0.017,
            vf_coef=0.37, ent_coef=0.0004, max_grad_norm=0.5, policy_kwargs=policy_kwargs(),
        )
        model.policy.load_state_dict(prior.policy.state_dict())
        sample = np.random.default_rng(TRAIN_SEED).normal(0, 0.1, (4, 96)).astype(np.float32)
        np.testing.assert_allclose(prior.predict(sample, deterministic=True)[0],
                                   model.predict(sample, deterministic=True)[0], atol=1e-7)
        model.diagnostic_file = args.output / "ppo.jsonl"
        model.checkpoint_directory = args.output
        model.checkpoints = (max(1, round(args.steps / rollout * 0.57))*rollout,)
        model.learn(total_timesteps=args.steps, callback=BalanceLog(args.output, args.steps))
        model.save(args.output / "final.zip")
    finally:
        vec.close()

    reference_env = DelayedEnv(**shared, bank=())
    focused_env = StairBalanceEnv(**shared, bank=(), settings=settings)
    midpoint = f"step_{model.checkpoints[0]:07d}"
    policies = {
        "previous": (reference_env, prior),
        "rear_support_method": (focused_env, prior),
        midpoint: (focused_env, PPO.load(args.output / f"{midpoint}.zip", device="cpu")),
        "final": (focused_env, PPO.load(args.output / "final.zip", device="cpu")),
    }
    cases = test_panel("validation")
    if args.smoke:
        cases = cases[:2]
    validation = {
        k: assess(args.output, env, actor, k, "validation", cases) for k, (env, actor) in policies.items()
    }
    best = min((midpoint, "final"), key=lambda k: rank(validation[k], "stairs"))
    test = {}
    if not args.smoke:
        legacy = [(case, lag) for case, lag in shifted_panel("stairs") if case.trial.level == 2]
        for split, cases in (("legacy_high", legacy), ("fresh_high", test_panel("test"))):
            test[split] = {
                k: assess(args.output, *policies[k], k, split, cases)
                for k in ("previous", "rear_support_method", best)
            }
    stats = json.loads((args.output / "visited_cases.json").read_text(encoding="utf-8"))
    rehearsed = json.loads((args.output / "rehearsed_cases.json").read_text(encoding="utf-8"))
    save_json(args.output / "summary.json", {
        "training_seed": TRAIN_SEED, "steps": args.steps, "catalog": len(bank), "visited": len(stats),
        "rehearsed": len(rehearsed), "best_trainable": best, "validation": validation, "test": test,
        "actor_weight_delta": weight_delta(policies[best][1].policy, initial),
    })
    print(json.dumps({"event": "complete", "selected": best, "visited": len(stats)}), flush=True)


if __name__ == "__main__":
    main()
