"""Go1 docking calibration with physically measured foot clearance and a locked test panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np

from course_env import CourseEnv, MAX_STEPS
from course_rules import all_feet_inside
from course_scene import CourseTrial, FOOT_RADIUS, sample_course
from mini2_go1 import Gains, save

SEED = 20261209
ZERO = np.zeros(7, dtype=np.float32)


@dataclass(frozen=True)
class Centering:
    speed: float = 0.245
    brake_s: float = 0.125
    stance_rad: float = 0.13
    feedback: float = 1.2
    correction: float = 0.11
    stop_bias: float = 0.035
    lateral_gain: float = 4.0
    lateral_offset: float = -0.045
    body_lean: float = 0.13


class DockCenter(CourseEnv):
    go1_limits = True

    def __init__(self, gains):
        super().__init__(dense=True)
        self.gains = gains
        self.params = Centering()

    def reset(self, *, seed=None, options=None):
        self.braking = False
        self.retry_ticks = 0
        obs, info = super().reset(seed=seed, options=options)
        if self.kind != "dock" or self.sim.command_limits is None:
            raise RuntimeError("Require the limited Go1 docking scene")
        if self.judge.hold_ticks != 25 or self.max_steps != MAX_STEPS["dock"] or self.max_steps != 460:
            raise RuntimeError("Docking time limits changed")
        if abs(self.sim.spec["control_dt"] - 0.02) > 1e-9:
            raise RuntimeError("Docking control period changed")
        return obs, info

    def _actuate(self, action, xy, yaw, to_body):
        target = self.path[-1]
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        center = 0.5 * (feet.min(axis=0) + feet.max(axis=0))
        inside = all_feet_inside(feet, target, self.layout.dock_half, FOOT_RADIUS)
        p = self.params
        compensated = target + np.array([p.stop_bias, 0.0])
        unfiltered = compensated - center
        delta = to_body @ (compensated - 0.3 * center - 0.7 * xy)
        velocity = to_body @ self.sim.data.qvel[:2]
        offset = delta - p.brake_s * velocity
        if self.braking:
            self.retry_ticks += 1
            if not inside and self.retry_ticks >= 42:
                self.braking = False
                self.retry_ticks = 0
        elif abs(float(xy[0] - compensated[0])) < 0.016 and abs(yaw) < 0.23:
            self.braking = True
            self.retry_ticks = 0
        if self.braking:
            desired = 0.0
            yaw_cmd = 0.0
        else:
            desired = float(np.clip(1.65 * offset[0], -p.speed, p.speed))
            if abs(unfiltered[0]) > 0.009 and abs(desired) < p.correction:
                desired = float(np.copysign(p.correction, unfiltered[0]))
            lateral = (
                p.lateral_gain
                * (target[1] + p.lateral_offset - xy[1])
                * np.clip(delta[0] / 0.3, 0.0, 1.0)
            )
            yaw_cmd = float(np.clip(-2.2 * yaw + lateral, -0.65, 0.65))
        cmd, thigh = self.gains.command(desired, yaw_cmd, velocity[0])
        action = self.sim.policy.action(self.sim.observe(cmd))
        action[1::3] += thigh * p.feedback / max(self.gains.thigh_feedback, 0.01)
        if self.braking:
            # Rate-limited, symmetric standing targets shorten the fore-aft support polygon.
            stance = np.zeros(12)
            thigh_angles = p.body_lean + p.stance_rad * np.array([1, 1, -1, -1])
            stance[1::3] = thigh_angles / self.sim.spec["control"]["action_scale"]
            action = self.sim.last_action + np.clip(stance - self.sim.last_action, -0.092, 0.092)
        self.send(cmd, np.clip(action, -1.0, 1.0))
        return np.asarray(cmd)

    def send(self, target, action):
        self.sim.step(command=target, action=action)


def make_panel(split, repeats):
    part = {"calibration": 98401, "validation": 98409, "test": 98413}[split]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, part]))
    return [
        replace(
            sample_course(rng, "dock", level, (-1, 1)[i % 2]), payload_kg=float(rng.uniform(0.12, 1.1))
        )
        for level in range(3)
        for i in range(repeats)
    ]


def run(env, trial, prior=False):
    env.reset(options={"trial": trial})
    window = []
    while True:
        _, _, ended, timed_out, info = env.step(np.zeros(3) if prior else ZERO)
        if not prior:
            if env.judge.holding_ticks:
                feet = env.sim.data.geom_xpos[env.sim.feet_ids, :2]
                margin = env.layout.dock_half - abs(feet - env.path[-1]) - FOOT_RADIUS
                rotation = env.sim.data.xmat[env.trunk].reshape(3, 3)
                speed = float(np.linalg.norm((rotation.T @ env.sim.data.qvel[:3])[:2]))
                window.append([float(margin.min()), speed, float(abs(env.sim.data.qvel[5]))])
            else:
                window.clear()
        if ended or timed_out:
            if info["score"] and not prior:
                assert len(window) == env.judge.hold_ticks
                assert all(
                    clearance >= 0.0 and speed < 0.058 and yaw < 0.14 for clearance, speed, yaw in window
                )
            feet = env.sim.data.geom_xpos[env.sim.feet_ids, :2]
            edge = np.asarray(env.layout.dock_half) - abs(feet - env.path[-1]) - FOOT_RADIUS
            return {
                "score": info["score"],
                "fallen": info["fallen"],
                "timeout": timed_out,
                "numeric_failure": info["numeric_failure"],
                "ticks": env.step_count,
                "angle_clips": env.sim.limit_clips,
                "goal_error_m": info["goal_error_m"],
                "hold_ticks": info["dock_hold_ticks"],
                "margin_m": float(edge.min()),
                "final_feet_xy": feet.tolist(),
                "hold_margin_speed_yaw": window,
            }


def aggregate(records):
    return {
        "n": len(records),
        "passed": sum(r["score"] == 10 for r in records),
        "falls": sum(r["fallen"] for r in records),
        "timeouts": sum(r["timeout"] for r in records),
        "numeric": sum(r["numeric_failure"] for r in records),
        "clips": sum(r["angle_clips"] for r in records),
        "mean_seconds": float(np.mean([r["ticks"] for r in records]) * 0.02),
        "mean_error_m": float(np.mean([r["goal_error_m"] for r in records])),
        "mean_margin_m": float(np.mean([r["margin_m"] for r in records])),
    }


def initialize(gains):
    global env, prior_env
    import torch
    from precision_ppo import Precision

    torch.set_num_threads(1)
    env = DockCenter(gains)
    prior_env = Precision()


def evaluate_task(job):
    trial, parameters = job
    if parameters is None:
        return run(prior_env, trial, prior=True)
    env.params = parameters
    return run(env, trial)


def rank(metrics):
    return (
        -metrics["passed"],
        metrics["falls"],
        metrics["numeric"],
        -metrics["mean_margin_m"],
        metrics["mean_error_m"],
        metrics["mean_seconds"],
    )


def evaluate_group(pool, trials, candidates):
    jobs = [(trial, params) for params in candidates for trial in trials]
    records = list(pool.map(evaluate_task, jobs, chunksize=2))
    return [records[i : i + len(trials)] for i in range(0, len(records), len(trials))]


def paired(pool, trials, selected, output, name):
    previous, new = evaluate_group(pool, trials, [None, selected])
    assert all(r["ticks"] <= MAX_STEPS["dock"] for r in previous + new)
    report = {
        "prior": aggregate(previous),
        "centered": aggregate(new),
        "wins": sum(r["score"] < s["score"] for r, s in zip(previous, new)),
        "losses": sum(r["score"] > s["score"] for r, s in zip(previous, new)),
        "by_level": {
            level: {
                "prior": aggregate([r for t, r in zip(trials, previous) if t.level == level]),
                "centered": aggregate([r for t, r in zip(trials, new) if t.level == level]),
            }
            for level in range(3)
        },
    }
    save(
        output / f"{name}.json",
        {
            "metrics": report,
            "records": [
                {"trial": asdict(t), "prior": a, "centered": b} for t, a, b in zip(trials, previous, new)
            ],
        },
    )
    print(
        json.dumps({"panel": name, "prior": report["prior"], "centered": report["centered"]}), flush=True
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=Path("runs/mini2_go1_20261212/fit.json"))
    parser.add_argument(
        "--reference", type=Path, default=Path("runs/unified_precision_20261212/test.json")
    )
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    gains = Gains(**json.loads(args.fit.read_text(encoding="utf-8"))["winner"]["parameters"])
    args.output.mkdir(parents=True, exist_ok=False)
    plans = [
        Centering(stance_rad=stance, body_lean=lean, stop_bias=bias)
        for stance in (0.115, 0.145, 0.175)
        for lean in (0.090, 0.125)
        for bias in (0.020, 0.036)
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, initargs=(gains,)
    ) as pool:
        development = make_panel("calibration", 6)
        validation = make_panel("validation", 8)
        training = evaluate_group(pool, development, plans)
        candidates = sorted(range(len(plans)), key=lambda i: rank(aggregate(training[i])))[:3]
        checks = evaluate_group(pool, validation, [plans[i] for i in candidates])
        winner = candidates[min(range(len(checks)), key=lambda i: rank(aggregate(checks[i])))]
        selected = plans[winner]
        save(
            args.output / "selection.json",
            {
                "selected": asdict(selected),
                "gains": asdict(gains),
                "winner": winner,
                "calibration": [
                    {"params": asdict(p), "metrics": aggregate(rows)} for p, rows in zip(plans, training)
                ],
                "validation": [
                    {"index": i, "metrics": aggregate(rows)} for i, rows in zip(candidates, checks)
                ],
            },
        )
        print(
            json.dumps({"event": "validation", "winner": winner, "parameters": asdict(selected)}),
            flush=True,
        )
        fresh = paired(pool, make_panel("test", 24), selected, args.output, "test")
        original = json.loads(args.reference.read_text(encoding="utf-8"))["episodes"]
        legacy = [CourseTrial(**r["trial"]) for r in original if r["trial"]["kind"] == "dock"]
        replay = paired(pool, legacy, selected, args.output, "previous_48")
        archived = [r["results"]["prior"] for r in original if r["trial"]["kind"] == "dock"]
        actual = json.loads((args.output / "previous_48.json").read_text(encoding="utf-8"))["records"]
        if any(
            saved["score"] != restored["prior"]["score"] or saved["ticks"] != restored["prior"]["ticks"]
            for saved, restored in zip(archived, actual)
        ):
            raise ValueError("Archived prior scores or durations changed")
    save(
        args.output / "summary.json",
        {
            "seed": SEED,
            "foot_radius_m": FOOT_RADIUS,
            "hold_ticks": 25,
            "max_ticks": MAX_STEPS["dock"],
            "control_dt_s": 0.02,
            "sdk_urdf_intersection": True,
            "parameters": asdict(selected),
            "test": fresh,
            "previous_48": replay,
            "limits": "Uses simulated foot position, base pose and velocity feedback.",
        },
    )


if __name__ == "__main__":
    main()
