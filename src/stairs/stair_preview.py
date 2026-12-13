"""Pair a learned Go1 gait with short physics previews at stair risers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path

import numpy as np
import torch

import hard_course_search as search
from experiment import save_json
from joint_data import TRAIN_SEED
from joint_experiment import episode

MODES = (
    None,
    np.array([.61, .47, .00, .00, .15, .35, 1.]),
    np.array([.71, .55, .00, .00, .31, .18, 1.]),
    np.array([.46, .36, .00, .00, .38, .46, 1.]),
    np.array([.55, .45, .30, .065, .28, .38, 1.]),
    np.array([.55, .45, -.30, -.065, .28, .38, 1.]),
)
HORIZON = 21
COMMIT = 9


def clone_environment(env):
    branch = copy.copy(env)
    branch.last = env.last.copy()
    branch.previous_speed = env.previous_speed.copy()
    branch.judge = copy.deepcopy(env.judge)
    branch.pending_targets = copy.copy(env.pending_targets)
    branch._np_random = copy.deepcopy(env.np_random)
    branch.sim = copy.copy(env.sim)
    branch.sim.data = copy.copy(env.sim.data)
    for name in ("command", "last_action", "observation_last_action", "phase", "observation_phase"):
        value = getattr(env.sim, name)
        if value is not None:
            setattr(branch.sim, name, value.copy())
    return branch


class JointActorNumpy:
    def __init__(self, policy):
        layers = [layer for layer in policy.mlp_extractor.policy_net if isinstance(layer, torch.nn.Linear)]
        self.layers = [(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy()) for l in (*layers, policy.action_net)]

    def __call__(self, observation):
        x = observation
        for weights, bias in self.layers[:-1]:
            x = weights @ x + bias
            x = x / (1 + np.exp(-np.clip(x, -45, 45)))
        weights, bias = self.layers[-1]
        reference = observation[-24:-12]
        final = np.tanh(weights @ x + bias)
        corrected = reference + np.clip(final - observation[-12:], -.48, .48)
        return np.clip(corrected, -2, 2)


actor = None


def setup():
    search.setup("stairs")
    global actor
    actor = JointActorNumpy(search.prior.policy)


def progress(env):
    x, y = env.sim.data.qpos[:2]
    if env.path_index:
        return 1.05 + env.trial.side*y
    return float(x)


def choose(env, tier_record):
    start = progress(env)
    plans = list(MODES)
    values = []
    for parameter in plans:
        branch = clone_environment(env)
        branch.parameters = parameter
        obs = branch._observation()
        tier_best = tier_record.copy()
        for _ in range(HORIZON):
            obs, _, ended, timeout, info = branch.step(actor(obs))
            tier_best = np.maximum(tier_best, branch.sim.contact_levels)
            if ended or timeout:
                break
        tilt = float(branch.sim.data.xmat[branch.trunk, 8])
        rear_delta = int((tier_best[2:]-tier_record[2:]).sum())
        front_delta = int((tier_best[:2]-tier_record[:2]).sum())
        penalty = max(.955-tilt, 0.)
        fitness = (31*(progress(branch)-start) + 1.8*rear_delta + .6*front_delta
                   - 22*penalty - 3.8*abs(float(branch.sim.data.qpos[1]))
                   + 3*(info["score"] / 10)
                   - 29*int(info["fallen"] or info["off_course"] or info["numeric_failure"]))
        values.append(fitness)
    return int(np.argmax(values))


def run_trial(case_and_delay):
    case, delay = case_and_delay
    env = search.env
    env.parameters = None
    env.lag = delay
    original = episode(env, case, search.prior)
    obs, _ = env.reset(seed=TRAIN_SEED, options={"case":case})
    predictions = np.zeros(len(MODES), dtype=int)
    tiers = np.zeros(4, dtype=np.int8)
    expire = env.step_count
    while True:
        x = env.sim.data.qpos[0]
        active = env.layout.entry_x-.13 < x < 1.03 and env.path_index == 0
        if active and env.step_count >= expire:
            selected = choose(env, tiers)
            predictions[selected] += 1
            env.parameters = MODES[selected]
            obs = env._observation()
            expire = env.step_count + COMMIT
        elif not active and env.parameters is not None:
            env.parameters = None
            obs = env._observation()
        obs, _, ended, timeout, info = env.step(actor(obs))
        tiers = np.maximum(tiers, env.sim.contact_levels)
        if ended or timeout:
            break
    keys = ("score", "fallen", "timeout", "off_course", "stairs_top_feet")
    return {
        "case":case.to_json(), "delay":delay,
        "reference": {key:original[key] for key in keys},
        "preview": {key:info[key] for key in keys},
        "rear_levels":list(map(int,tiers[2:])),
        "selected_modes":list(map(int,predictions)),
    }


def summary(rows):
    result = {}
    for name in ("reference","preview"):
        data = [r[name] for r in rows]
        result[name] = {
            "n":len(data), "full":sum(r["score"]==30 for r in data), "partial":sum(r["score"]==20 for r in data),
            "falls":sum(r["fallen"] for r in data), "timeouts":sum(r["timeout"] for r in data),
            "top_feet":sum(r["stairs_top_feet"] for r in data),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be in [1, 16]")
    args.output.mkdir(parents=True,exist_ok=False)
    # No parameter or mode selection uses these evaluation cases.
    cases = search.make_panel("stairs","landing_test",10)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
        for row in pool.map(run_trial,cases):
            results.append(row)
            if len(results) % 8 == 0:
                print(json.dumps(summary(results)),flush=True)
    save_json(args.output/"summary.json",{"seed":TRAIN_SEED,"preview_steps":HORIZON,"commit_steps":COMMIT,
                                          "metrics":summary(results),"episodes":results})


if __name__ == "__main__":
    main()
