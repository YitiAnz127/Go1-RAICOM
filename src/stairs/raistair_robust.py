"""Fit a slower, aligned approach and contact transition to the Go1 stair skill.

Uses the current PPO weights and the original course judge. Only the controller
changes. The old benchmark is replayed after selection and never used for fitting.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

import raistair_fit as prior
from course_scene import FOOT_RADIUS
from raistair_fit import Transition, StairController, StairApproach, read, save, compare


SEEDS = {"coarse": 354017, "fine": 354031, "val": 354041, "test": 354073, "shift": 354091}


@dataclass(frozen=True)
class Alignment(Transition):
    approach: float = 0.
    near_speed: float = 0.
    side_gain: float = 0.
    yaw_gain: float = 0.
    ground: float = 0.
    settle: int = 3
    damping: float = 1.0579140551466764
    exit_lead: float = .018
    exit_spring: float = 2.7


class Landing(StairApproach):
    def select_foot(self):
        super().select_foot()
        if self.handoff or self.n_moves > 2:
            return
        # A pair of feet may still be airborne when the trot hands over to support.
        # Do not leave the planned stance anchors at their airborne heights.
        heights = self.env._surface_height(self.stance[:, :2]) + FOOT_RADIUS
        gap = np.clip(self.stance[:, 2] - heights, 0., .055)
        gap[self.leg] = 0.
        self.stance[:, 2] -= self.env.option.ground * gap


class AlignedStairs(StairController):
    def configure(self, option, bias):
        super().configure(option, bias)
        self.ascent = replace(self.ascent, settle_ticks=option.settle, damping=option.damping)
        self.handover = None

    def _stair_command(self, command, xy, yaw):
        base = super()._stair_command(command, xy, yaw)
        p = self.option
        if p.approach and not self.path_index and self.controller is None and not self.retired:
            dx, dy, _ = self.bias
            distance = self.layout.entry_x + dx - xy[0] - p.lead_m
            # Keep the normal switch condition, decelerate over the last 12 cm.
            fraction = float(np.clip(distance / .12, 0., 1.))
            forward = p.near_speed + (p.approach - p.near_speed) * fraction
            side = np.clip((dy - xy[1]) * p.side_gain, -.19, .19)
            c, s = np.cos(yaw), np.sin(yaw)
            base[0] = c * forward + s * side
            base[1] = -s * forward + c * side
            base[2] = np.clip(-p.yaw_gain * yaw, -.55, .55)
        return base

    def control(self, obs, gait, settings):
        if self.controller is None and not self.retired:
            entry = self.layout.entry_x + self.bias[0]
            if self.sim.data.qpos[0] >= entry - self.option.lead_m:
                if self.option.ground:
                    self.controller = Landing(self, settings)
        output = super().control(obs, gait, settings)
        if self.controller is not None and self.handover is None:
            d = self.sim.data
            self.handover = dict(
                tick=self.step_count, vx=float(d.qvel[0]), vy=float(d.qvel[1]),
                offset=float(d.qpos[1]), yaw=float(self._kinematics()[2]),
                grounded=int(np.count_nonzero(self.sim.contact_levels >= 0)),
            )
        return output

    def begin_exit(self):
        p = self.option
        if p.extra_margin:
            servo = self.servo_profile
            self.sim.configure_servo(dict(
                servo, margin=servo["margin"] + p.extra_margin,
                lead=p.exit_lead, spring=p.exit_spring,
            ))


def setup(manifest):
    torch.set_num_threads(1)
    prior.env = AlignedStairs(manifest)
    prior.actor = PPO.load(manifest["stairs"], device="cpu")


def rollout(job):
    row = prior.rollout(job)
    row["handover"] = prior.env.handover
    return row


def panel(split, count):
    # Reuse the physical generator but draw unseen, independent seeds per stage.
    key = {"coarse": "screen", "fine": "screen"}.get(split, split)
    seed = prior.SEEDS[key]
    try:
        prior.SEEDS[key] = SEEDS[split]
        cases = prior.panel(key, count // 6)
    finally:
        prior.SEEDS[key] = seed
    for n, row in enumerate(cases):
        row["case"]["case_id"] = f"aligned-{split}-{n:04d}"
    return cases


def measures(rows):
    m = prior.summarize(rows)
    switches = [r["handover"] for r in rows if r["handover"] is not None]
    m["switch_abs_mean"] = {
        k: float(np.mean([abs(s[k]) for s in switches])) if switches else None
        for k in ("vx", "vy", "offset", "yaw", "grounded")
    }
    m["by_delay"] = {
        str(lag): sum(r["strict"] for r in rows if r["lag"] == lag)
        for lag in (0, 1)
    }
    return m


def quality(m):
    return (
        m["strict"] + .30 * m["hard"] - .35 * m["fallen"] - .37 * m["violations"]
        + .12 * m["reached"] - .25 * m["timeout"] - 10 * m["numeric"]
        + .12 * min(m["by_delay"].values())
    )


def approach_options():
    yield Alignment()
    # Compare control of forward speed and cross-track error at fixed takeover distance.
    for speeds in (
        (.48, .34, 2.7, 3.8), (.43, .22, 2.1, 3.2), (.38, .16, 2.8, 4.4),
        (.34, .25, 3.6, 4.5), (.31, .18, 2.4, 3.5), (.40, .31, 1.6, 4.8),
        (.28, .20, 1.5, 2.5),
    ):
        opt = Alignment(approach=speeds[0], near_speed=speeds[1],
                        side_gain=speeds[2], yaw_gain=speeds[3])
        yield opt
        yield replace(opt, ground=.8, lateral_limit_m=.076, damping=1.11)
    yield Alignment(ground=1., damping=1.14)


def refine(options, ranking):
    # Cross two leading approaches with exit guard and high-step support variants.
    yield Alignment()
    for i in ranking[:2]:
        base = options[i]
        if base != Alignment():
            yield base
        yield replace(base, extra_margin=.036, exit_lead=.021, exit_spring=3.1)
        yield replace(base, height=.282, lean=.655, swing=12, clearance=.066,
                      settle=3, extra_margin=.027, exit_lead=.020)
        yield replace(base, damping=1.15, lean=.59, lateral_limit_m=.078,
                      extra_margin=.022, down_speed=.44, turn_gate=.52, extension=.20)


def evaluate(pool, cases, options):
    rows = list(pool.map(rollout, ((case, op) for op in options for case in cases)))
    return [rows[i:i+len(cases)] for i in range(0, len(rows), len(cases))]


def sweep(pool, out, split, n, options):
    scenes = panel(split, n)
    batches = evaluate(pool, scenes, options)
    scores = [measures(rows) for rows in batches]
    order = sorted(range(len(scores)), key=lambda i: quality(scores[i]), reverse=True)
    save(out / f"{split}.json", dict(seed=SEEDS[split], cases=scenes,
         options=[asdict(p) for p in options], scores=scores, order=order, trials=batches))
    print(split, "strict/falls/violations/hard", [
        (s["strict"], s["fallen"], s["violations"], s["hard"]) for s in scores
    ], "ranking", order, flush=True)
    return order, scores


def train(pool, out, manifest):
    coarse = list(approach_options())
    order, _ = sweep(pool, out, "coarse", 36, coarse)
    refined = list(dict.fromkeys(refine(coarse, order)))
    order, _ = sweep(pool, out, "fine", 48, refined)
    choices = [Alignment(), *[refined[i] for i in order if i != 0][:4]]
    order, scores = sweep(pool, out, "val", 96, choices)
    # Evaluate the leading alternative even if it fails the original-controller gate.
    i = next(i for i in order if i != 0)
    base, best = scores[0], scores[i]
    better = (
        best["strict"] > base["strict"] and best["fallen"] <= base["fallen"]
        and best["violations"] <= base["violations"] and best["hard"] >= base["hard"]
        and not best["numeric"]
    )
    return dict(
        selected=asdict(choices[i]), validation_index=i, validation_gate=better,
        validation=dict(baseline=base, candidate=best), seeds=SEEDS,
        policy=manifest["stairs"], servo=manifest["motion_profiles"]["stairs"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16, choices=range(1, 25))
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    manifest = read("runs/active_go1.json")
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(manifest,)) as pool:
        selection = read(args.replay) if args.replay else train(pool, out, manifest)
        if selection["policy"] != manifest["stairs"] or selection["servo"] != manifest["motion_profiles"]["stairs"]:
            raise ValueError("Replay requires the original policy and servo profile")
        save(out / "selection.json", selection)
        chosen = Alignment(**selection["selected"])
        report = {}
        for name, count in (("test", 144), ("shift", 96), ("historical", 96)):
            if name == "historical":
                previous = read(Path(manifest["servo_results"]) / "stairs.json")
                cases = [dict(**r["final"], bias=(0., 0., 0.)) for r in previous["cases"]]
            else:
                cases = panel(name, count)
            a, b = evaluate(pool, cases, [Alignment(), chosen])
            result = compare(a, b)
            result.update(baseline=measures(a), candidate=measures(b))
            if name == "historical":
                keys = ("passed", "strict", "fallen", "angle_ticks", "speed_ticks", "ticks")
                old = previous["trials"]["selected"]
                changes = {
                    x["case_id"]: {k: [y[k], x[k]] for k in keys if x[k] != y[k]}
                    for x, y in zip(a, old) if any(x[k] != y[k] for k in keys)
                }
                save(out / "historical_differences.json", changes)
                result.update(archive_strict=sum(r["strict"] for r in old),
                              archive_rows=len(old), archive_differences=len(changes))
            report[name] = result
            save(out / f"{name}.json", dict(cases=cases, baseline=a, candidate=b))
            save(out / "summary.json", report)
            print(name, "base", result["baseline"]["strict"], "candidate", result["candidate"]["strict"],
                  "gains", result["gained"], "losses", result["lost"], flush=True)


if __name__ == "__main__":
    main()
