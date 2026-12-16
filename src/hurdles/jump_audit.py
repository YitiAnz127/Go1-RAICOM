"""Go1 running jump evaluation. All scores are from contact dynamics in MuJoCo."""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from src import ROOT
from course_env import CourseEnv, MAX_STEPS
from course_scene import CourseTrial, SceneGeometry
from joint_data import JointCase, TRAIN_SEED
from jump_adapt import Jump, bound, strategy


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_servo():
    """The frozen pre-study servo is also available in a clean viewer checkout."""
    archived = ROOT/"runs/go1_walk_1213/candidate.json"
    profile = dict(dt=.002, iterations=10, fraction=.42, brake=3.35, margin=.10,
                   lead=.018, spring=2.7)
    if archived.exists() and read(archived)["motion_profiles"]["hurdle"] != profile:
        raise ValueError("The pre-study actuator profile changed")
    return profile


def scenarios(seed, count, distribution="regular"):
    """Paired physical trials. Stratify height and alternate both course directions."""
    rng = np.random.default_rng(seed)
    shift = distribution == "shift"
    low = distribution == "slippery"
    for j in range(count):
        level = j % 6
        kind = ("bar_start", "bar_finish")[(level + j//12) % 2]
        lo, hi = (.39, .57) if low else (.39 if shift else .47, 1.14)
        tr = CourseTrial(kind, level, (-1, 1)[j//6 % 2], float(rng.uniform(lo, hi)),
                         float(rng.uniform(.02, 1.32 if shift or low else 1.05)),
                         float(rng.uniform(-.115, .115)), float(rng.uniform(-.21, .21)))
        h = float(.045 + (level+rng.random())*.008)
        bx = rng.uniform(.705, .81) if kind == "bar_start" else rng.uniform(.885, 1.02)
        geometry = SceneGeometry(h, 0., 0., False, float(bx))
        scale = 1.4 if shift or low else 1.
        yield JointCase(f"takeoff-{seed}-{j}", 2, tr, geometry,
                        height_bias=float(rng.uniform(-.01, .01)*scale), height_noise=.006,
                        trigger_offset=float(rng.uniform(-.026, .026)*scale)), int(rng.integers(2))


class JudgeEnv(CourseEnv):
    """Lightweight simulation using the competition scene, reset, contact and gate logic."""
    go1_limits = True
    audit_limits = True

    def __init__(self, servo):
        super().__init__(dense=True)
        self.servo_profile = servo

    def _observation(self):
        return self.sim.observe()

    def start(self, case, delay):
        if len(self.simulators) > 64:
            self.simulators.clear()
        self.reset(seed=TRAIN_SEED, options={"trial": case.trial, "geometry": case.geometry})
        self.queue = collections.deque()
        self.lag = delay
        self.cross_step = None
        self.landed = False
        self.clearance = [.5, .5]
        self.air = 0
        self.max_vz = 0.
        self.max_z = 0.
        self.leg_contacts = 0

    def send(self, cmd, action):
        self.queue.append(action)
        self.sim.step(command=cmd, action=self.queue[0] if len(self.queue) <= self.lag
                      else self.queue.popleft())

    def advance(self, cmd, action, detail=False):
        self.send(cmd, action)
        sim = self.sim
        self.step_count += 1
        xy, rot, yaw, _ = self._kinematics()
        d = sim.data
        failed = bool(rot[2, 2] < .65 or d.qpos[2] < .15 or sim.hard_floor or abs(xy[1]) > .42)
        self.peak_tilt = max(self.peak_tilt, math.degrees(math.acos(bound_unit(rot[2, 2]))))
        self.air = max(self.air, sim.air_ticks)
        self.leg_contacts += int(bool(sim.leg_floor))
        self.max_z = max(self.max_z, d.qpos[2])
        self.max_vz = max(self.max_vz, d.qvel[2])
        if detail:
            for foot, geom in enumerate(sim.feet_ids):
                x, _, z = d.geom_xpos[geom]
                if abs(x-self.layout.bar_x) <= .055:
                    self.clearance[foot // 2] = min(self.clearance[foot // 2], z-.023-self.layout.bar_height)
        # Preserve the two gates, airborne, all-feet crossing and all substep contacts.
        finished = super()._update_judge(xy, yaw, None, failed)
        if self.cross_step is None and finished:
            if self.judge.score != 10:
                return True
            self.cross_step = self.step_count
        if self.cross_step is not None and self.step_count-self.cross_step >= 18:
            self.landed = self.judge.score == 10 and not failed
            return True
        return failed or bool(sim.touched_bars) or self.step_count >= MAX_STEPS["bar"]+18


def bound_unit(x):
    return min(1., max(-1., x))


def violations(sim):
    return bool(sim.angle_excess or sim.rate_excess or sim.peak_effort > 1.00001)


def rollout(env, case, delay, params, detail=False, *, capture=None, features=None):
    env.start(case, delay)
    if capture:
        capture.open(env.sim)
    controller = Jump(env.policy, params, delay)
    d = env.sim.data
    while True:
        xy, _, yaw, _ = env._kinematics()
        # Registration bias enters both the lead decision and the reference gait.
        cmd, action = controller.action(env.sim.observe(), env.layout.bar_x-xy[0]-case.trigger_offset,
                                        env.layout.bar_height+case.height_bias, xy[1], yaw)
        done = env.advance(cmd, action, detail)
        if capture:
            phase = ("approach" if controller.tick < 0 else "crouch" if controller.tick < controller.compression
                     else "thrust" if controller.tick < controller.compression+controller.plan.thrust else "airborne"
                     if env.sim.air_ticks > 0 else "landing")
            capture.capture(env.sim, phase, tuple(cmd))
        if done:
            break
    if np.any(d.warning.number) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
        raise FloatingPointError("Invalid MuJoCo state")
    sim = env.sim
    if features is not None:
        features.append(controller.features)
    fall = bool(d.xmat[env.trunk, 8] < .65 or d.qpos[2] < .15 or sim.hard_floor)
    return dict(strict=bool(env.landed and not violations(sim)), landed=bool(env.landed),
                fall=fall, touch=bool(env.judge.bar_contacts), limit=violations(sim),
                x=float(d.qpos[0]-env.layout.bar_x), y=float(d.qpos[1]),
                max_tilt=float(env.peak_tilt), peak_rate=float(sim.peak_rate), tick=controller.tick,
                vy=float(d.qvel[1]), vz=float(env.max_vz), z=float(env.max_z),
                pitch=float(-d.xmat[env.trunk, 6]), air=env.air,
                front=float(env.clearance[0]), rear=float(env.clearance[1]),
                leg_contacts=env.leg_contacts, launch_v=controller.trigger_velocity,
                trigger=controller.trigger, steps=env.step_count, angle_ticks=sim.angle_excess,
                rate_ticks=sim.rate_excess, effort=float(sim.peak_effort), clips=sim.limit_clips,
                choice=controller.selected, target_saturation=controller.clipped)


def follow_through(env, capture=None):
    """Continue on the same plant. The original servo, gait history and queue stay live."""
    sim = env.sim
    d = sim.data
    start_x = float(d.qpos[0])
    start_stop = None
    speeds = []
    peak = 0.
    failed = off = touched = False
    step = 0
    for step in range(100):
        if step < 50:
            xy, _, yaw, _ = env._kinematics()
            cmd = (.38, bound(-1.25*xy[1], -.10, .10), bound(-2.*yaw, -.38, .38))
        else:
            if step == 50:
                start_stop = d.qpos[:2].copy()
            cmd = (0., 0., 0.)
        action = sim.policy.action(sim.observe(cmd))
        env.send(cmd, action)
        if capture:
            capture.capture(sim, "continue" if step < 50 else "stand", cmd)
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("Invalid landing continuation")
        up = d.xmat[env.trunk, 8]
        peak = max(peak, math.degrees(math.acos(bound_unit(up))))
        speeds.append(float(np.linalg.norm(d.qvel[:2])))
        failed = bool(sim.hard_floor or d.qpos[2] < .15 or up < .65)
        off = bool(abs(d.qpos[1]) > .42)
        touched = bool(sim.touched_bars)
        if failed or off or touched:
            break
    speed = float(np.mean(speeds[-10:]))
    travel = float(np.linalg.norm(d.qpos[:2]-start_stop)) if start_stop is not None else None
    advance = float(d.qpos[0]-start_x)
    stable = bool(step == 99 and not (failed or off or touched or violations(sim))
                  and speed <= .14 and up >= .9 and travel is not None and travel <= .30
                  and advance >= .15)
    return dict(stable=stable, fall=failed, off=off, touch=touched, limit=violations(sim),
                elapsed=(step+1)*.02, speed=speed, travel=travel, advance=advance, max_tilt=peak)


def run_case(case, delay, config, *, capture=None):
    """Run the selected policy. No neural training dependencies are needed for inference."""
    if isinstance(case, dict):
        case = JointCase.from_json(case)
    if not isinstance(delay, int) or delay not in (0, 1, 2):
        raise ValueError("Expected 0, 1 or 2 command ticks of latency")
    if config["servo"] != reference_servo():
        raise ValueError("Unsupported Go1 hurdle actuator profile")
    params = strategy(config)
    env = JudgeEnv(config["servo"])
    report = rollout(env, case, delay, params, True, capture=capture)
    hold = follow_through(env, capture) if report["landed"] else None
    return dict(**report, stable=bool(report["strict"] and hold and hold["stable"]),
                continuation=hold, total_s=env.sim.data.time, delay=delay, case=case.to_json())


def summary(rows):
    return dict(n=len(rows), **{k: sum(int(r[k]) for r in rows)
                for k in ("strict", "landed", "fall", "touch", "limit")},
                tilt_p95=float(np.percentile([r["max_tilt"] for r in rows],95)),
                speed_p95=float(np.percentile([r["peak_rate"] for r in rows],95)),
                leg=sum(bool(r["leg_contacts"]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "runs/jump_1214/selected.json")
    p.add_argument("--seed", type=int, default=186701)
    p.add_argument("--index", type=int, choices=range(12), default=5)
    p.add_argument("--distribution", choices=("regular", "shift", "slippery"), default="regular")
    a = p.parse_args()
    case, delay = list(scenarios(a.seed,12,a.distribution))[a.index]
    print(json.dumps(run_case(case, delay, read(a.config)), allow_nan=False))
