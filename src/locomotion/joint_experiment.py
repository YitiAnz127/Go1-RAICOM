"""Fixed-seed Go1 joint-weight fine-tuning with expanded course curricula."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from bar_tune import Hop
from course_experiment import DiagnosticsPPO, PRIOR, RewardLog
from experiment import save_json
from joint_data import CASES_PER_STAGE, TRAIN_SEED, new_cases, previous_cases, training_cases
from joint_env import JointCourseEnv, ROUGH_POLICY, SpeedGuide
from joint_policy import JOINTS, JointPolicy, actor_weights, initialize_actor, policy_kwargs, weight_delta
from inspection_env import POLICY
from vendor.weeble.eval.sim import Policy

HOP_PATH = Path("runs/bar_landing_20261209/summary.json")


def export_speed_guide(directory):
    model = PPO.load(PRIOR, device="cpu")
    layers = (model.policy.mlp_extractor.policy_net[0], model.policy.mlp_extractor.policy_net[2],
              model.policy.action_net)
    data = {}
    for index, layer in enumerate(layers):
        data[f"w{index}"] = layer.weight.detach().cpu().numpy().copy()
        data[f"b{index}"] = layer.bias.detach().cpu().numpy().copy()
    sample = np.random.default_rng(TRAIN_SEED).normal(0, 0.1, (8, 51)).astype(np.float32)
    predicted = model.predict(sample, deterministic=True)[0]
    np.testing.assert_allclose(predicted, np.asarray([SpeedGuide(data)(row) for row in sample]), atol=2e-6)
    np.savez(directory / "speed_guide.npz", **data)
    return SpeedGuide(data)


class JointPPO(DiagnosticsPPO):
    checkpoint_directory = None
    checkpoints = ()

    def train(self):
        super().train()
        if self.checkpoint_directory is not None and self.num_timesteps in self.checkpoints:
            path = self.checkpoint_directory / f"step_{self.num_timesteps:07d}.zip"
            self.save(path)
            print(json.dumps({"event": "checkpoint", "steps": self.num_timesteps, "file": path.name}), flush=True)


class CurriculumLog(RewardLog):
    def __init__(self, directory, task, total_steps):
        super().__init__(directory, task, TRAIN_SEED)
        self.output = directory
        self.total_steps = total_steps
        self.stage = -1
        self.visits = Counter()

    def _on_rollout_start(self):
        ratio = self.num_timesteps / self.total_steps
        stage = 0 if ratio < 0.22 else 1 if ratio < 0.53 else 2
        if stage == self.stage:
            return
        self.stage = stage
        self.training_env.env_method("set_stage", stage)
        print(json.dumps({"event": "curriculum", "stage": stage, "steps": self.num_timesteps}), flush=True)

    def _on_step(self):
        for info in self.locals["infos"]:
            self.visits[info["case_id"]] += 1
        return super()._on_step()

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if self.num_timesteps % (self.model.n_steps * self.model.n_envs * 8) == 0:
            save_json(self.output / "visited_cases.json", dict(self.visits))

    def _on_training_end(self):
        save_json(self.output / "visited_cases.json", dict(self.visits))


def episode(env, case, model):
    observation, _ = env.reset(seed=TRAIN_SEED, options={"case": case})
    while True:
        if model is None:
            action = observation[-2 * JOINTS:-JOINTS]
        else:
            action, _ = model.predict(observation, deterministic=True)
        observation, _, ended, timeout, info = env.step(action)
        if ended or timeout:
            return {"case": case.to_json(), "steps": env.step_count, **info}


def summarize(records, task):
    points = 30 if task == "stairs" else 10
    return {
        "cases": len(records),
        "mean_points": float(np.mean([r["score"] for r in records])),
        "full_score": sum(r["score"] == points for r in records),
        "partial_score": sum(0 < r["score"] < points for r in records),
        "falls": sum(r["fallen"] for r in records),
        "bar_contacts": sum(r["bar_contacts"] > 0 for r in records),
        "bar_crossed_cleanly": sum(r["bar_crossed_cleanly"] for r in records),
        "bar_landed": sum(r["bar_landed"] for r in records),
        "stairs_top_feet": sum(r["stairs_top_feet"] for r in records),
        "timeouts": sum(r["timeout"] for r in records),
        "numeric_failures": sum(r["numeric_failure"] for r in records),
    }


def evaluate(directory, task, speed, hop, name, split, cases, model):
    env = JointCourseEnv(task=task, bank=(), speed_guide=speed, hop=hop)
    records = [episode(env, case, model) for case in cases]
    metrics = summarize(records, task)
    save_json(directory / f"{split}_{name}.json", {"metrics": metrics, "episodes": records})
    print(json.dumps({"event": "evaluation", "task": task, "split": split, "policy": name, **metrics}), flush=True)
    return metrics


def mean_action_parity(model, reference):
    rng = np.random.default_rng(773)
    samples = rng.normal(0, 0.25, (25, model.observation_space.shape[0])).astype(np.float32)
    samples[:, :48] = reference.mean + reference.std * samples[:, :48]
    samples[:, -JOINTS:] = reference.action(samples[:, :48])
    samples[:, -2*JOINTS:-JOINTS] = samples[:, -JOINTS:] + samples[:, 48:60] * 0.16
    action = model.predict(samples, deterministic=True)[0]
    error = float(np.max(np.abs(action - samples[:, -2*JOINTS:-JOINTS])))
    if error > 5e-5:
        raise ValueError(f"Imported actor must reproduce the nominal targets, got {error:g}")
    return error


def rank(metrics, task):
    common = (-metrics["mean_points"], metrics["falls"])
    if task == "stairs":
        return (*common, -metrics["stairs_top_feet"], metrics["timeouts"])
    return (*common, metrics["bar_contacts"], -metrics["bar_crossed_cleanly"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("stairs", "bar"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=589_824)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    n_steps = 256
    per_rollout = args.workers * n_steps
    if not 1 <= args.workers <= 16 or args.steps < per_rollout or args.steps % per_rollout:
        parser.error("steps must be a positive multiple of workers × 256 and workers must be 1–16")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    policy_path = ROUGH_POLICY if args.task == "stairs" else POLICY
    reference = Policy.load(policy_path)
    hop_parameters = json.loads(HOP_PATH.read_text(encoding="utf-8"))["parameters"]
    hop = Hop(**hop_parameters)
    speed = export_speed_guide(args.output)
    bank = training_cases(args.task, case_count=CASES_PER_STAGE if not args.smoke else 24)
    save_json(args.output / "training_cases.json", [case.to_json() for case in bank])
    save_json(args.output / "config.json", {
        "task": args.task, "training_seed": TRAIN_SEED, "workers": args.workers,
        "steps_budget": args.steps, "scenario_catalog_size": len(bank),
        "pretrained": str(policy_path.relative_to(Path.cwd())) if policy_path.is_relative_to(Path.cwd()) else str(policy_path),
        "pretrained_sha256": sha256(policy_path.read_bytes()).hexdigest(),
        "speed_guide_source": str(PRIOR), "hop_parameters": asdict(hop),
        "network": "48-state pretrained actor extended with terrain samples, guide targets and task observations",
        "start_lr": 0.000075, "final_lr": 0.000036, "clip_range": 0.18, "target_kl": 0.022,
    })
    factories = [
        lambda i=i: Monitor(JointCourseEnv(task=args.task, bank=bank, speed_guide=speed, hop=hop,
                                          rank=i, workers=args.workers))
        for i in range(args.workers)
    ]
    vec = SubprocVecEnv(factories, start_method="spawn")
    try:
        model = JointPPO(
            JointPolicy, vec, seed=TRAIN_SEED, device="cpu", n_steps=n_steps, batch_size=256,
            n_epochs=5, learning_rate=lambda progress: 0.000036 + 0.000039 * progress,
            gamma=0.993, gae_lambda=0.95, clip_range=0.18, target_kl=0.022,
            vf_coef=0.37, ent_coef=0.0004, max_grad_norm=0.55, policy_kwargs=policy_kwargs(),
        )
        initialize_actor(model.policy, reference)
        parity = mean_action_parity(model, reference)
        initial = actor_weights(model.policy)
        model.diagnostic_file = args.output / "ppo.jsonl"
        print(json.dumps({"event": "training", "task": args.task, "steps": args.steps, "parity_error": parity,
                          "catalog": len(bank)}), flush=True)
        steps = args.steps // per_rollout
        checkpoints = sorted({round(steps * fraction) * per_rollout for fraction in (0.25, 0.55, 0.82)
                              if 0 < round(steps * fraction) < steps})
        model.checkpoint_directory = args.output
        model.checkpoints = tuple(checkpoints)
        model.learn(total_timesteps=args.steps, callback=CurriculumLog(args.output, args.task, args.steps))
        model.save(args.output / "final.zip")
    finally:
        vec.close()
    deltas = {"final": weight_delta(model.policy, initial)}
    cand = {"guide": None, "final": args.output / "final.zip"}
    cand.update({f"step_{s:07d}": args.output / f"step_{s:07d}.zip" for s in checkpoints})
    validation_cases = new_cases(args.task, "validation")
    if args.smoke:
        validation_cases = validation_cases[:2]
    validation = {}
    for name, path in cand.items():
        chosen = PPO.load(path, device="cpu") if path is not None else None
        validation[name] = evaluate(args.output, args.task, speed, hop, name, "validation", validation_cases, chosen)
        if chosen is not None and name != "final":
            deltas[name] = weight_delta(chosen.policy, initial)
    best_name = min(validation, key=lambda n: rank(validation[n], args.task))
    best_trainable = min((name for name in cand if name != "guide"), key=lambda n: rank(validation[n], args.task))
    test = {}
    if not args.smoke:
        test_model = PPO.load(cand[best_trainable], device="cpu")
        for label, cases in (("previous_test", previous_cases(args.task)), ("new_test", new_cases(args.task, "test"))):
            test[label] = {
                "guide": evaluate(args.output, args.task, speed, hop, "guide", label, cases, None),
                best_trainable: evaluate(args.output, args.task, speed, hop, best_trainable, label, cases, test_model),
            }
    visited = json.loads((args.output / "visited_cases.json").read_text(encoding="utf-8"))
    save_json(args.output / "summary.json", {
        "task": args.task, "training_seed": TRAIN_SEED, "train_steps": args.steps, "parity_error": parity,
        "scenario_catalog": len(bank), "unique_train_scenes_visited": len(visited),
        "validation_winner": best_name, "best_trainable_checkpoint": f"{best_trainable}.zip",
        "validation": validation, "test": test, "actor_weight_changes": deltas,
    })
    print(json.dumps({"event": "complete", "task": args.task, "winner": best_name,
                      "best_trainable": best_trainable, "unique_cases_visited": len(visited)}), flush=True)


if __name__ == "__main__":
    main()
