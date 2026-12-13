"""Validate weight-space interpolation between the released actor and fine-tuning."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from bar_tune import Hop
from experiment import save_json
from joint_data import new_cases
from joint_env import SpeedGuide
from joint_experiment import evaluate, rank
from joint_policy import actor_weights, initialize_actor, weight_delta
from vendor.weeble.eval.sim import Policy

FACTORS = (0.25, 0.55, 0.80)


def interpolate_actor(policy, prior, tuned, factor):
    if not 0.0 <= factor <= 1.0 or prior.keys() != tuned.keys():
        raise ValueError("Need matching actors and interpolation in [0, 1]")
    parameters = dict(policy.named_parameters())
    with torch.no_grad():
        for name, start in prior.items():
            parameters[name].copy_(torch.lerp(start, tuned[name], factor))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    fit = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    task = config["task"]
    original = fit["best_trainable_checkpoint"]
    policy = PPO.load(args.run / original, device="cpu")
    tuned = actor_weights(policy.policy)
    initialize_actor(policy.policy, Policy.load(config["pretrained"]))
    prior = actor_weights(policy.policy)
    with np.load(args.run / "speed_guide.npz") as data:
        speed = SpeedGuide(data)
    cases = new_cases(task, "validation")
    choices = {
        Path(original).stem: {"factor": 1.0, "metrics": fit["validation"][Path(original).stem],
                              "weights": fit["actor_weight_changes"][Path(original).stem]},
    }
    for factor in FACTORS:
        interpolate_actor(policy.policy, prior, tuned, factor)
        name = f"weight_mix_{round(100 * factor):02d}"
        policy.save(args.run / f"{name}.zip")
        evaluation = evaluate(args.run, task, speed, Hop(**config["hop_parameters"]),
                              name, "validation", cases, policy)
        choices[name] = {"factor": factor, "metrics": evaluation, "weights": weight_delta(policy.policy, prior)}
    chosen = min(choices, key=lambda entry: rank(choices[entry]["metrics"], task))
    save_json(args.run / "weight_selection.json", {
        "original_checkpoint": original,
        "selected_checkpoint": f"{chosen}.zip",
        "validation": choices,
    })
    print(json.dumps({"event": "weight_selection", "task": task, "weights": f"{chosen}.zip",
                      "factor": choices[chosen]["factor"]}), flush=True)


if __name__ == "__main__":
    main()
