"""Run Robot's terrain, fault and navigation criteria with the Go1 plant."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from go1_terrain import (
    FROZEN,
    Go1Walk,
    Go1Stress,
    acceptance,
    stress,
    transfer_panel,
    transfer_validation,
)
from go1_ground.crossing_release import Controller as DepthControl
from go1_ground.evaluate import CASES, run_one
from go1_ground.policy import project


def scenarios(group):
    if group == "fixed":
        for suite, (seeds, layouts) in acceptance.PANELS.items():
            for seed in seeds:
                for layout in layouts:
                    yield suite, layout, acceptance.MIXED_CASES.get(layout, layout), seed
    elif group in ("4900", "5200"):
        module = transfer_panel if group == "4900" else transfer_validation._panel
        for seed in module.SEEDS:
            for layout, case in module.LAYOUTS.items():
                yield f"transfer{group}", layout, case, seed
    elif group in ("dev", "unseen", "val", "final", "locked", "calibrate", "rate_val", "rate_test"):
        offset = {
            "dev": 310,
            "val": 411,
            "unseen": 564,
            "final": 815,
            "locked": 962,
            "calibrate": 740,
            "rate_val": 1130,
            "rate_test": 1290,
        }[group]
        for index in range(4 if group == "dev" else 3 if group == "val" else 6):
            seed = 7230000 + offset + index
            for case in CASES:
                yield ("unseen" if group not in ("dev", "val") else group), case, case, seed
            for case in stress.STRESS_CASES:
                yield "dev_stress", case, case, seed
            for layout, case in acceptance.MIXED_CASES.items():
                yield "mixed8", layout, case, seed
    else:
        raise ValueError(group)


class Go1Control(DepthControl):
    """Use the Go1 camera and local direction estimate, without a map or scene type."""

    def __init__(self, path, mode, profile):
        super().__init__(path, mode)
        self.profile = profile
        self.crossing_until = 0.0
        self.person_hold = 0.0
        self.footprint_latched = False
        self.grade_until = -1.0
        self.clear_since = None
        self.seen_person = False
        self.grade_frames = 0

    def act(self, obs):
        vx, wz, lift = super().act(obs)
        if not self.profile:
            return vx, wz, lift
        grade = self.profile.get("grade_cruise", 0.0)
        if grade:
            valid = obs["valid"] & (obs["depth"] > 0)
            if valid.any():
                roll, pitch = self._capture_pose_for_reacquire(obs)
                x, y, z = project(obs["depth"], valid, roll, pitch).T
                corridor = (abs(y) < 0.28) & (x > 0.42) & (x < 1.95)
                heights = []
                for low, high in ((0.44, 0.76), (0.76, 1.06), (1.06, 1.43), (1.43, 1.94)):
                    band = z[corridor & (x > low) & (x <= high)]
                    if len(band) >= 2:
                        heights.append(float(np.median(band)))
                rising = (
                    len(heights) >= 3
                    and heights[-1] - heights[0] > 0.121
                    and max(heights) < 0.31
                    and min(np.diff(heights)) > -0.025
                    and np.count_nonzero(np.diff(heights) > 0.021) >= 2
                )
                self.grade_frames = self.grade_frames + 1 if rising else max(0, self.grade_frames - 1)
                if self.grade_frames >= 2:
                    self.grade_until = obs["t"] + 4.25
        if self.last_reason == "crossing_person":
            self.person_hold = obs["t"] + self.profile.get("extra_wait", 0.0)
            self.seen_person = True
        if self.profile.get("pedestrian_realign") and self.seen_person:
            valid = np.asarray(obs["valid"], bool)
            if np.mean(valid[-4:, 6:18]) > 0.70:
                x, y, z = project(obs["depth"], valid, obs["roll"], obs["pitch"]).T
                ahead = (x > 0.27) & (x < 1.75) & (abs(y) < 0.36)
                clear = (
                    np.count_nonzero(ahead & (z > 0.18)) == 0
                    and np.count_nonzero(ahead & (abs(z) < 0.10)) >= 10
                )
                if not clear:
                    self.clear_since = None
                elif self.clear_since is None:
                    self.clear_since = obs["t"]
                if (
                    self.clear_since is not None
                    and obs["t"] - self.clear_since > 0.83
                    and self.last_reason not in ("missing_depth", "downward_edge", "reacquire_clearance")
                    and abs(obs["bearing"]) < 0.46
                ):
                    self.last_reason = "observed_clear_passage"
                    vx, wz = 0.34, float(np.clip(2.1 * obs["bearing"], -0.50, 0.50))
            else:
                self.clear_since = None
        if (
            self.last_reason == "downward_edge"
            and self.profile.get("lock_edge")
            and obs["speed"] < 0.075
        ):
            self.footprint_latched = True
        if self.footprint_latched or self.last_reason in (
            "crossing_person",
            "missing_depth",
            "downward_edge",
            "reacquire_clearance",
        ):
            return 0.0, 0.0, 0.0
        if obs["t"] < self.person_hold and self.last_reason != "observed_clear_passage":
            self.last_reason = "wait_for_clearance"
            return 0.0, 0.0, 0.0
        if grade and self.grade_until > obs["t"] and vx > 0.055 and abs(obs["bearing"]) < 0.56:
            self.last_reason = "ramp_cruise"
            return (
                grade,
                float(np.clip(1.7 * obs["bearing"], -0.43, 0.43)),
                self.profile.get("grade_lift", 0.0),
            )
        if self.profile.get("crossing_speed"):
            if self.profile.get("incline_speed"):
                if (
                    self.surface == "incline"
                    and self.traversing_until > obs["t"]
                    and obs["pitch"] < -0.04
                ):
                    self.grade_until = obs["t"] + 0.65
                if self.grade_until > obs["t"] and vx > 0.06 and abs(wz) < 0.55:
                    self.last_reason = "incline_stance"
                    return (
                        self.profile["incline_speed"],
                        float(np.clip(1.7 * obs["bearing"], -0.39, 0.39)),
                        0.008,
                    )
            if lift > 0.007:
                self.crossing_until = obs["t"] + 1.3
            if obs["t"] < self.crossing_until and vx > 0.06 and abs(wz) < 0.53:
                vx = self.profile["crossing_speed"]
                lift = max(lift, self.profile.get("step_lift", 0.025))
                wz *= self.profile.get("step_turn_gain", 0.6)
        if self.profile.get("steer") and vx > 0.0:
            d = obs["depth"]
            valid = obs["valid"] & np.isfinite(d) & (d > 0)
            pts = project(d, valid, obs["roll"], obs["pitch"])
            x, y, z = pts.T
            blocked = (z > 0.23) & (z < 1.3) & (x > 0.28) & (x < 1.25) & (np.abs(y) < 0.41)
            if np.any(blocked):
                nearby = y[blocked]
                left = nearby[nearby > 0]
                right = nearby[nearby < 0]
                if len(left) and len(right):
                    correction = (left.min() + right.max()) * 0.5
                else:
                    side = np.sign(nearby.mean())
                    correction = -side * max(0.0, 0.34 - float(np.abs(nearby).min()))
                wz = np.clip(wz + self.profile["steer"] * correction, -0.78, 0.78)
        return vx, wz, lift


def plant_parameters(profile):
    return {
        k: profile[k]
        for k in (
            "lift_gain",
            "speed_gain",
            "yaw_gain",
            "brace",
            "flat",
            "low_speed_bias",
            "integration_ms",
            "hip_lift",
            "bend_bias",
            "velocity_damping",
            "rate_guard",
            "brake_at",
            "slew_fraction",
        )
        if k in profile
    }


def selected_control(path, mode, profile):
    if profile.get("grade_velocity"):
        from outdoor_incline import InclineControl
        return InclineControl(path, mode, profile)
    if profile.get("restore_heading") or profile.get("slope_speed"):
        from outdoor_fit import OutdoorControl
        return OutdoorControl(path, mode, profile)
    return Go1Control(path, mode, profile)


def execute(job):
    root, spec, model, profile = job
    suite, layout, case, seed = spec
    folder = root / suite / layout
    folder.mkdir(exist_ok=True, parents=True)
    parameters = plant_parameters(profile)
    factory = Go1Walk if suite in ("regular24", "dev", "val", "unseen") else Go1Stress
    env = factory(case, seed, mode="test", suite=suite, tuning=parameters)
    result = run_one(
        case,
        seed,
        "learned",
        model,
        folder,
        False,
        env_factory=lambda *args, **kw: env,
        controller_factory=partial(selected_control, profile=profile),
    )
    plant = env.robot
    result.update(
        suite=suite,
        layout=layout,
        go1_limit_clips=plant.saturations,
        speed_exceeded_ticks=plant.speed_exceeded,
        physics_ticks=plant.physics_steps,
        max_speed_ratio=plant.max_speed,
        max_effort_ratio=plant.max_effort,
        hazards=sorted(plant.contact_names),
    )
    return result


def summarize(rows):
    keys = sorted({x["layout"] for x in rows})
    return {
        "n": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "falls": sum(r["fallen"] for r in rows),
        "passed_within_rate": sum(r["passed"] and not r["speed_exceeded_ticks"] for r in rows),
        "collisions": sum(r["collision"] for r in rows),
        "go1_limit_clips": sum(r["go1_limit_clips"] for r in rows),
        "speed_exceeded_ticks": sum(r["speed_exceeded_ticks"] for r in rows),
        "max_effort_ratio": max(r["max_effort_ratio"] for r in rows),
        "mean_time_s": float(np.mean([r["time_s"] for r in rows])),
        "by_layout": {
            name: [
                sum(r["passed"] for r in rows if r["layout"] == name),
                sum(r["layout"] == name for r in rows),
            ]
            for name in keys
        },
        "failed_checks": dict(
            Counter(k for r in rows for k, passed in r["checks"].items() if not passed)
        ),
    }


def run_panel(out, model, profile, groups, workers):
    jobs = [(out, s, model, profile) for group in groups for s in scenarios(group)]
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(execute, jobs, chunksize=1))
    report = {
        "summary": summarize(rows),
        "model": str(model),
        "profile": profile,
        "groups": groups,
        "episodes": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({"out": str(out), **report["summary"]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", default=["dev"])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--model", type=Path, default=FROZEN)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be 1–16")
    profile = json.loads(args.profile.read_text()) if args.profile else {}
    run_panel(args.output, args.model, profile, args.groups, args.workers)


if __name__ == "__main__":
    main()
