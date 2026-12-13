"""Tune Go1 stair transitions and compare against the frozen December controller.

From go1/, run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1.
Registration errors only affect the estimated stair surface and planned edges.
The plant, scoring, motor limits, waypoint conditions and time budget are unchanged.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict, replace
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from course_scene import CourseTrial, SceneGeometry
from joint_data import JointCase, TRAIN_SEED
from stair_support_dynamics import SupportController
from unified_ppo import Down


HEIGHTS = (48, 56, 64, 73, 82, 90)
SEEDS = {"screen": 121231, "val": 121241, "test": 121249, "shift": 121259}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


@dataclass(frozen=True)
class Transition:
    lead_m: float = .31
    lateral_limit_m: float = 0.
    shift: int = 10
    swing: int = 11
    lean: float = .5499942296654419
    height: float = .286854549890177
    clearance: float = .06130987876249924
    down_speed: float = .47
    extension: float = .23
    turn_gate: float = .6
    extra_margin: float = 0.


class StairApproach(SupportController):
    def __init__(self, env, settings):
        super().__init__(env, settings)
        self.tip_x += env.bias[0]

    def select_foot(self):
        super().select_foot()
        limit = self.env.option.lateral_limit_m
        if limit and not self.handoff:
            # Limit individual lateral reaches when the body is offset or rotated.
            self.end[1] = np.clip(self.end[1], self.start[1] - limit, self.start[1] + limit)


class StairController(Down):
    audit_limits = True

    def __init__(self, manifest):
        super().__init__()
        self.initial_up = self.ascent
        self.initial_down = self.profile
        self.servo_profile = manifest["motion_profiles"]["stairs"]
        self.option = Transition()
        self.bias = (0., 0., 0.)

    def configure(self, option, bias):
        self.option = option
        self.bias = bias
        self.ascent = replace(
            self.initial_up, shift_ticks=option.shift, swing_ticks=option.swing,
            lean=option.lean, clearance=option.clearance, body_height=option.height,
        )
        self.profile = replace(
            self.initial_down, downhill_command=option.down_speed,
            extension=option.extension, move_threshold=option.turn_gate,
        )

    def _surface_height(self, feet_xy):
        if self.bias == (0., 0., 0.):
            return super()._surface_height(feet_xy)
        dx, dy, dh = self.bias
        levels = super()._surface_height(feet_xy - (dx, dy)) / self.layout.riser
        return levels * (self.layout.riser + dh)

    def control(self, obs, gait, settings):
        if self.controller is None and not self.retired:
            entry = self.layout.entry_x + self.bias[0]
            if self.sim.data.qpos[0] >= entry - self.option.lead_m:
                self.controller = StairApproach(self, settings)
        return super().control(obs, gait, settings)

    def features(self):
        obs = super().features()
        if self.bias != (0., 0., 0.):
            dx, dy, dh = self.bias
            obs[51] -= dx
            obs[52] += self.trial.side * dy
            obs[53] += 8 * dh
        return obs

    def begin_exit(self):
        if self.option.extra_margin:
            p = self.servo_profile
            self.sim.configure_servo(dict(p, margin=p["margin"] + self.option.extra_margin))


def panel(split, repeats):
    rng = np.random.default_rng(SEEDS[split])
    result = []
    for j in range(repeats):
        for level, mm in enumerate(HEIGHTS):
            def uniform(a, b):
                return float(rng.uniform(a, b))

            trial = CourseTrial(
                "stairs", level, (-1, 1)[j % 2], uniform(.46, 1.12),
                uniform(.04, 1.10), uniform(-.11, .11), uniform(-.205, .205),
            )
            geometry = SceneGeometry(
                mm / 1000., float(rng.choice((.539, .570, .602))),
                float(rng.choice((.119, .132, .142))), True,
            )
            case = JointCase(
                f"transition-{split}-{level}-{j}", 2, trial, geometry,
                height_bias=uniform(-.008, .008), height_noise=.005,
            )
            lag = ((j // 2) + level + j % 2) % 2
            noisy = split == "shift" or (split in ("screen", "val") and (j + level // 2) % 2)
            bias = (uniform(-.013, .013), uniform(-.013, .013), uniform(-.004, .004))
            result.append(dict(case=case.to_json(), delay=lag, bias=bias if noisy else (0., 0., 0.)))
    return result


def initialize(manifest):
    global env, actor
    torch.set_num_threads(1)
    env = StairController(manifest)
    actor = PPO.load(manifest["stairs"], device="cpu")


@torch.inference_mode()
def rollout(job):
    row, option = job
    case = JointCase.from_json(row["case"])
    env.configure(option, tuple(row["bias"]))
    reached = env.run_approach(case, row["delay"])
    up_steps = env.step_count
    sim = env.sim
    inherited_angle = int(sim.angle_excess)
    if reached:
        env.begin_exit()
        obs = env.features()
        while True:
            obs, _, done, timeout, _ = env.step(actor.predict(obs, deterministic=True)[0])
            if done or timeout:
                break
    info = env.last_info
    passed = info["score"] == 30
    failed_limits = bool(sim.angle_excess or sim.rate_excess or sim.peak_effort > 1.00001)
    assert sim.audit_steps > 0 and sim.model.opt.timestep == .002
    if reached:
        phase = "turn" if abs(env._kinematics()[2] - env.layout.exit_yaw) > .55 and (
            abs(sim.data.qpos[1]) < env.layout.stair_halves[-1]
        ) else "descent"
    elif env.path_index or env.retired or len(env.judge.top_feet) == 4:
        phase = "handoff"
    elif not env.judge.second_feet and not env.judge.top_feet:
        phase = "before_second"
    else:
        phase = "ascent"
    return dict(
        case_id=case.case_id, mm=round(case.geometry.height * 1000), lag=row["delay"],
        strict=bool(passed and not failed_limits), passed=bool(passed), score=int(info["score"]),
        reached=bool(reached), fallen=bool(info["fallen"]), timeout=bool(info["timeout"]),
        off_course=bool(info["off_course"]), numeric=bool(info["numeric_failure"]),
        phase=phase, contact_top=int(info["stairs_top_feet"]), up_steps=up_steps,
        steps=env.step_count, angle_ticks=int(sim.angle_excess), angle_up_ticks=inherited_angle,
        speed_ticks=int(sim.rate_excess), peak_effort=float(sim.peak_effort),
        peak_rate=float(sim.peak_rate), violations=failed_limits, ticks=int(sim.audit_steps),
        x=float(sim.data.qpos[0]), y=float(sim.data.qpos[1]),
    )


def summarize(rows):
    result = {"n": len(rows)}
    for key in (
        "strict", "passed", "reached", "fallen", "violations", "angle_ticks", "speed_ticks",
        "timeout", "numeric", "off_course", "steps",
    ):
        result[key] = sum(r[key] for r in rows)
    result["fall_phase"] = dict(Counter(r["phase"] for r in rows if r["fallen"]))
    result["by_mm"] = {
        str(mm): {
            k: sum(r[k] for r in rows if r["mm"] == mm)
            for k in ("strict", "passed", "fallen", "reached", "violations")
        } for mm in HEIGHTS
    }
    result["hard"] = sum(r["strict"] for r in rows if r["mm"] >= 82)
    return result


def rank(m):
    return (
        -m["numeric"], m["strict"] - .35 * m["fallen"] - .25 * m["violations"],
        m["hard"], m["reached"], -m["steps"],
    )


def compare(a, b):
    assert len(a) == len(b) and all(x["case_id"] == y["case_id"] for x, y in zip(a, b))
    gains = sum(y["strict"] and not x["strict"] for x, y in zip(a, b))
    losses = sum(x["strict"] and not y["strict"] for x, y in zip(a, b))
    n = gains + losses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / (2 ** n))
    return dict(baseline=summarize(a), candidate=summarize(b), gained=gains, lost=losses,
                paired_exact_p=p)


def evaluate(pool, cases, configs):
    rows = list(pool.map(rollout, ((row, cfg) for cfg in configs for row in cases)))
    return [rows[i:i + len(cases)] for i in range(0, len(rows), len(cases))]


def candidates():
    old = Transition()
    gentle = dict(down_speed=.38, extension=.18, turn_gate=.42, extra_margin=.026)
    support = dict(lead_m=.37, lateral_limit_m=.055)
    started = dict(lead_m=.65, lateral_limit_m=.06, shift=8, swing=10)
    return [
        old, replace(old, **gentle),
        replace(old, **support),
        replace(old, **support, **gentle),
        replace(old, **started),
        replace(old, **started, **gentle),
        replace(old, lead_m=.41, lateral_limit_m=.07, height=.277, lean=.69, clearance=.068),
        replace(old, lead_m=.35, lateral_limit_m=.065, shift=9, swing=12, lean=.63,
                extension=.25, down_speed=.50, extra_margin=.019),
        replace(old, **started, height=.28, lean=.68, clearance=.07, extra_margin=.02),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10, choices=range(1, 25))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screen", type=int, default=4)
    parser.add_argument("--validation", type=int, default=8)
    parser.add_argument("--test", type=int, default=16)
    parser.add_argument("--shift", type=int, default=12)
    parser.add_argument("--replay", type=Path, help="Apply a frozen selection without fitting")
    args = parser.parse_args()
    if min(args.screen, args.validation, args.test, args.shift) <= 0:
        parser.error("Each split needs at least one repeat")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    manifest = read("runs/active_go1.json")
    prior = Transition()
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(manifest,)) as pool:
        if args.replay:
            selection = read(args.replay)
        else:
            options = candidates()
            screen = panel("screen", args.screen)
            train = evaluate(pool, screen, options)
            metrics = [summarize(x) for x in train]
            save(out / "screen.json", dict(cases=screen, trials=train, metrics=metrics,
                                          options=[asdict(x) for x in options]))
            leaders = sorted(range(1, len(options)), key=lambda i: rank(metrics[i]), reverse=True)[:3]
            print("screen", [(m["strict"], m["fallen"], m["violations"]) for m in metrics], flush=True)
            val = panel("val", args.validation)
            indices = [0, *leaders]
            trials = evaluate(pool, val, [options[i] for i in indices])
            val_scores = {i: summarize(x) for i, x in zip(indices, trials)}
            save(out / "validation.json", dict(cases=val, trials=dict(zip(indices, trials))))
            best = max(leaders, key=lambda i: rank(val_scores[i]))
            selection = dict(index=best, selected=asdict(options[best]), metrics=val_scores,
                             beats_prior=rank(val_scores[best]) > rank(val_scores[0]),
                             policy=manifest["stairs"], servo=manifest["motion_profiles"]["stairs"])
            print("validation", json.dumps(selection), flush=True)
        save(out / "selection.json", selection)
        chosen = Transition(**selection["selected"])
        results = {}
        for split in ("test", "shift", "historical"):
            if split == "historical":
                previous = read(Path(manifest["servo_results"]) / "stairs.json")
                cases = [dict(**r["final"], bias=(0., 0., 0.)) for r in previous["cases"]]
                baseline, candidate = evaluate(pool, cases, [prior, chosen])
                for a, b in zip(baseline, previous["trials"]["selected"]):
                    for key in ("passed", "strict", "fallen", "angle_ticks", "speed_ticks"):
                        if a[key] != b[key]:
                            raise RuntimeError(f"Baseline differs at {a['case_id']} for {key}")
            else:
                cases = panel(split, getattr(args, split))
                baseline, candidate = evaluate(pool, cases, [prior, chosen])
            results[split] = compare(baseline, candidate)
            save(out / (split + ".json"), dict(cases=cases, baseline=baseline, candidate=candidate))
            save(out / "summary.json", results)
            print(split, json.dumps(results[split]), flush=True)


if __name__ == "__main__":
    main()
