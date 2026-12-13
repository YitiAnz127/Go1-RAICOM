"""Tune a short Go1 hop in simulation against the same bar contact judge."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from course_env import CourseEnv
from course_experiment import PRIOR
from course_scene import panel, sample_course
from experiment import save_json

LOW = np.array([0.29, 2, 3, 4, 0.38, -1.52, -0.23])
HIGH = np.array([0.60, 8, 11, 15, 1.06, -0.83, 0.23])
INITIAL = np.array([0.40, 5, 6, 8, 0.69, -1.12, 0.0])


@dataclass(frozen=True)
class Hop:
    trigger_m: float
    crouch_ticks: int
    push_ticks: int
    tuck_ticks: int
    push_thigh: float
    push_knee: float
    pitch_bias: float

    @classmethod
    def from_data(cls, values):
        trigger, crouch, push, tuck, thigh, knee, bias = values
        return cls(float(trigger), round(float(crouch)), round(float(push)), round(float(tuck)),
                   float(thigh), float(knee), float(bias))


def hop_action(sim, plan, tick, walking_action):
    """Compute the original hop template as normalized joint targets."""
    crouch_end = plan.crouch_ticks
    push_end = crouch_end + plan.push_ticks
    tuck_end = push_end + plan.tuck_ticks
    default = sim.default_pose
    scale = float(sim.spec["control"]["action_scale"])
    targets = default.copy().reshape(4, 3)
    if tick < crouch_end:
        targets[:, 1] = 1.18 + 0.35 * plan.pitch_bias
        targets[:, 2] = -2.31
    elif tick < push_end:
        targets[:, 1] = plan.push_thigh + np.array([1, 1, -1, -1]) * plan.pitch_bias
        targets[:, 2] = plan.push_knee
    elif tick < tuck_end:
        targets[:, 1] = 1.09
        targets[:, 2] = -2.19
    else:
        alpha = (tick - tuck_end + 1) / 6.0
        actor_target = default + scale * walking_action
        targets[:, 1] = 1.06
        targets[:, 2] = -2.06
        targets = (1.0 - alpha) * targets + alpha * actor_target.reshape(4, 3)
    motor_target = np.clip(targets.ravel(), sim.model.actuator_ctrlrange[:, 0],
                           sim.model.actuator_ctrlrange[:, 1])
    return (motor_target - default) / scale


class HopEnv(CourseEnv):
    hop = None

    def reset(self, *, seed=None, options=None):
        self.hop_tick = None
        self.peak_x = 0.0
        return super().reset(seed=seed, options=options)

    def _actuate(self, action, xy, yaw, to_body):
        plan = self.hop
        self.peak_x = max(self.peak_x, float(xy[0]))
        if plan is None or (self.hop_tick is None and xy[0] < self.layout.bar_x - plan.trigger_m):
            return super()._actuate(action, xy, yaw, to_body)
        tick = 0 if self.hop_tick is None else self.hop_tick
        tuck_end = plan.crouch_ticks + plan.push_ticks + plan.tuck_ticks
        self.hop_tick = tick + 1
        if tick >= tuck_end + 6:
            return super()._actuate(action, xy, yaw, to_body)
        reference = self._reference(xy, yaw, to_body)
        walking_action = self.policy.action(self.sim.observe(reference)) if tick >= tuck_end else None
        applied = hop_action(self.sim, plan, tick, walking_action)
        self.sim.step(command=reference, action=applied)
        return reference


def landing_stable(env, act):
    for _ in range(18):
        xy, _, yaw, to_body = env._kinematics()
        env._actuate(act(env._observation()), xy, yaw, to_body)
        data = env.sim.data
        if (data.xmat[env.trunk, 8] < 0.65 or data.qpos[2] < 0.15
                or env.sim.hard_floor or env.sim.touched_bars or np.any(data.warning.number)):
            return False
    return True


def run_case(env, case, act, hop, *, fall_penalty=1.6, landing_weight=0.0, check_landing=False):
    env.hop = hop
    observation, _ = env.reset(options={"trial": case})
    while True:
        observation, _, ended, timed_out, info = env.step(act(observation))
        if ended or timed_out:
            advance = max(env.peak_x, float(env.sim.data.qpos[0])) - env.layout.bar_x
            fitness = (info["score"] + 1.6 * info["bar_airborne"] + float(np.clip(advance, -0.6, 0.5))
                       - 1.1 * bool(info["bar_contacts"]) - fall_penalty * info["fallen"] - info["off_course"])
            stable = landing_stable(env, act) if (check_landing or landing_weight) and info["score"] == 10 else None
            if stable is not None:
                fitness += landing_weight if stable else -landing_weight
            return {
                "trial": asdict(case), "score": info["score"], "airborne": info["bar_airborne"],
                "bar_contacts": info["bar_contacts"], "fallen": info["fallen"], "timed_out": timed_out,
                "cleared_without_flight": info["finished"] and not info["bar_airborne"],
                "off_course": info["off_course"], "advance_from_bar_m": advance,
                "seconds": env.step_count * 0.02, "fitness": fitness, "landing_stable": stable,
            }


def compare(env, cases, act, hop):
    records = [run_case(env, trial, act, hop, check_landing=True) for trial in cases]
    return {
        "full_score": sum(row["score"] == 10 for row in records),
        "trials": len(records),
        "airborne": sum(row["airborne"] for row in records),
        "contacts": sum(bool(row["bar_contacts"]) for row in records),
        "falls": sum(row["fallen"] for row in records),
        "stable_landings": sum(row["landing_stable"] is True for row in records),
        "records": records,
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--iterations", type=int, default=5)
    args.add_argument("--population", type=int, default=24)
    args.add_argument("--fall-penalty", type=float, default=1.6)
    args.add_argument("--landing-weight", type=float, default=0.0)
    args.add_argument("--test-seed", type=int, default=261231)
    args.add_argument("--previous", type=Path, help="compare an earlier hop on a fresh paired test panel")
    args = args.parse_args()
    if args.iterations < 1 or args.population < 6 or min(args.fall_penalty, args.landing_weight) < 0.0:
        raise ValueError("Need at least one generation of six candidates and nonnegative penalty weights")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    prior = PPO.load(PRIOR, device="cpu")
    rng = np.random.default_rng(20261217)
    tune_cases = [sample_course(rng, kind, level) for kind in ("bar_start", "bar_finish") for level in range(2)]
    env = HopEnv()

    def act(observation):
        return np.concatenate((prior.predict(observation[:51], deterministic=True)[0], np.zeros(4)))

    mean = INITIAL.copy()
    spread = (HIGH - LOW) * 0.27
    best = mean.copy()
    best_score = -np.inf
    trace = []
    for generation in range(args.iterations):
        candidates = np.clip(rng.normal(mean, spread, (args.population, len(mean))), LOW, HIGH)
        candidates[0] = best
        values = []
        for candidate in candidates:
            hop = Hop.from_data(candidate)
            episodes = [
                run_case(env, trial, act, hop, fall_penalty=args.fall_penalty, landing_weight=args.landing_weight)
                for trial in tune_cases
            ]
            values.append(float(np.mean([episode["fitness"] for episode in episodes])))
        elite = np.argsort(values)[-max(4, args.population // 5):]
        if values[elite[-1]] > best_score:
            best_score = values[elite[-1]]
            best = candidates[elite[-1]].copy()
        mean = np.mean(candidates[elite], axis=0)
        spread = np.maximum(np.std(candidates[elite], axis=0), 0.055 * (HIGH - LOW))
        row = {"generation": generation + 1, "mean_fitness": float(np.mean(values)), "best_fitness": best_score}
        trace.append(row)
        print(json.dumps(row), flush=True)
    selected = Hop.from_data(best)
    validation_cases = [trial for trial in panel("validation") if trial.kind.startswith("bar")]
    previous = None
    if args.previous:
        old = json.loads(args.previous.read_text(encoding="utf-8"))
        previous = Hop(**old["parameters"])
        fresh = np.random.default_rng(args.test_seed)
        test_cases = [sample_course(fresh, kind, level, side)
                      for kind in ("bar_start", "bar_finish") for level in range(3)
                      for side in (-1, 1, -1, 1, -1, 1)]
    else:
        test_cases = [trial for trial in panel("test") if trial.kind.startswith("bar")]
    output = {
        "parameters": asdict(selected), "seed": 20261217,
        "population": args.population, "tuning_trials": len(tune_cases), "fall_penalty": args.fall_penalty,
        "landing_weight": args.landing_weight, "test_seed": args.test_seed if previous else 261210,
        "training": trace,
        "validation": {"round1": compare(env, validation_cases, act, None),
                       "hop": compare(env, validation_cases, act, selected)},
        "test": {"round1": compare(env, test_cases, act, None),
                 "hop": compare(env, test_cases, act, selected)},
    }
    if previous:
        output["validation"]["previous_hop"] = compare(env, validation_cases, act, previous)
        output["test"]["previous_hop"] = compare(env, test_cases, act, previous)
    save_json(args.output / "summary.json", output)
    for split in ("validation", "test"):
        print(json.dumps({split: {
            name: {key: value for key, value in metrics.items() if key != "records"}
            for name, metrics in output[split].items()
        }}), flush=True)


if __name__ == "__main__":
    main()
