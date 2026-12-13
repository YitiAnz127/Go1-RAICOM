"""Reproduce the original Mini2 locomotion tasks with a simulated Unitree Go1."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from course_scene import ContactSimulator, add_box
from inspection_env import POLICY, VENDOR
from mini2_go1_protocol import (
    COMMANDS,
    COURSES,
    EVALUATION_SEEDS,
    FOOTPRINT_MARGIN,
    GOAL_TOLERANCE,
    START,
    TRACKING_LIMITS,
    course_command,
    furniture_path,
    score_commands,
)
from vendor.weeble.eval.sim import Policy

FIT_SEED = 20261209
DEVELOPMENT = (61039, 61067, 61191)
CALIBRATION = (
    ((1.5, 0.078, 0.0), (1.6, 0.161, 0.0), (1.2, 0.112, 0.0)),
    ((1.5, 0.128, 0.41), (1.6, 0.125, -0.61), (1.2, 0.135, 0.0)),
    ((1.3, 0.09, -0.45), (1.7, 0.15, 0.11), (1.3, 0.11, 0.59)),
)
JOINT_ORDER = tuple(
    f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")
)
TRACE_COLUMNS = (
    "time_s",
    "segment",
    "vx_cmd",
    "wz_cmd",
    "vx_body",
    "vy_body",
    "wz_body",
    "base_x",
    "base_y",
    "yaw",
    "distance_step_m",
    "fan_min_range_m",
    "collision",
    "fallen",
    "gait_vx_cmd",
    "gait_wz_cmd",
    "thigh_delta_rad",
)


def save(path, value):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


@dataclass(frozen=True)
class Gains:
    vx_intercept: float
    turn_discount: float
    yaw_scale: float
    thigh_feedback: float

    def command(self, vx, wz, measured_vx):
        bias = max(0.0, self.vx_intercept - self.turn_discount * abs(wz))
        vx_cmd = vx + bias * np.clip(vx / 0.065, -1.0, 1.0)
        command = (
            float(np.clip(vx_cmd, -0.45, 0.45)),
            0.0,
            float(np.clip(self.yaw_scale * wz, -1.1, 1.1)),
        )
        feedback = self.thigh_feedback * (vx - measured_vx)
        return command, float(np.clip(feedback, -0.26, 0.26))


@lru_cache(maxsize=3)
def simulation(obstacles):
    """Keep Go1 dynamics and check body, legs and feet at every physics step."""
    root = ET.parse(VENDOR / "assets/go1/walk.xml").getroot()
    world = root.find("worldbody")
    for body in world.find("body").iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                body.remove(geom)
            else:
                geom.attrib.update(contype="2", conaffinity="0", condim="3")
    for mesh in root.findall("asset/mesh"):
        root.find("asset").remove(mesh)
    root.find(".//geom[@name='floor']").set("conaffinity", "2")
    for i, (x, y, hx, hy) in enumerate(obstacles):
        # Use the existing substep contact logger for the original 19 cm boxes.
        add_box(world, f"baffle_furniture_{i}", (x, y, 0.095), (hx, hy, 0.095), ".46 .32 .19 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    order = tuple(model.joint(int(i)).name for i in model.actuator_trnid[:, 0])
    if order != JOINT_ORDER:
        raise RuntimeError(f"Incompatible Go1 motor order {order}")
    return ContactSimulator(Policy.load(POLICY), model)


def initialize(sim, seed):
    rng = np.random.default_rng(seed)
    qpos = np.array(sim.spec["default_qpos"])
    qpos[:2] = START[:2]
    qpos[7:] += rng.uniform(-0.012, 0.012, 12)
    sim.reset(qpos=qpos)
    sim.air_ticks = 0
    sim.data.ctrl[:] = sim.default_pose
    mujoco.mj_step(sim.model, sim.data, nstep=round(0.15 / sim.model.opt.timestep))


def record(case, seed, gains, segments=None, trace=None):
    navigation = case in COURSES
    obstacles, goal = COURSES.get(case, ((), None))
    segments = COMMANDS.get(case) if segments is None else segments
    sim = simulation(obstacles)
    initialize(sim, seed)
    dt = float(sim.spec["control_dt"])
    duration = 75.0 if navigation else sum(seg[0] for seg in segments)
    horizon = round(duration / dt)
    path = furniture_path(obstacles, goal=goal) if navigation else []
    until = np.cumsum([seg[0] for seg in segments]) if not navigation else None
    waypoint = 1
    xy = sim.data.qpos[:2].copy()
    start = xy.copy()
    torso = sim.model.body("trunk").id
    yaw = math.atan2(sim.data.xmat[torso, 3], sim.data.xmat[torso, 0])
    rotation = sim.data.xmat[torso].reshape(3, 3)
    vx = float((rotation.T @ sim.data.qvel[:3])[0])
    rows = []
    for step in range(horizon):
        if navigation:
            if waypoint < len(path) - 1 and math.dist(xy, path[waypoint]) < 0.13:
                waypoint += 1
            target, sensed = course_command(xy, yaw, path[waypoint], obstacles)
            segment = waypoint
        else:
            segment = min(int(np.searchsorted(until, step * dt, side="right")), len(segments) - 1)
            target = segments[segment][1:]
            sensed = None
        cmd, offset = gains.command(*target, vx)
        action = sim.policy.action(sim.observe(cmd))
        action[1::3] += offset
        sim.step(command=cmd, action=np.clip(action, -1.0, 1.0))
        new_xy = sim.data.qpos[:2].copy()
        rotation = sim.data.xmat[torso].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        vx, vy = (float(v) for v in (rotation.T @ sim.data.qvel[:3])[:2])
        wz = float(rotation[2] @ sim.data.qvel[3:6])
        collision = bool(sim.touched_baffles)
        fallen = bool(sim.hard_floor or rotation[2, 2] < 0.65 or sim.data.qpos[2] < 0.15)
        if np.any(sim.data.warning.number) or not np.isfinite(sim.data.qvel).all():
            raise FloatingPointError("MuJoCo reported invalid dynamics")
        reached = navigation and math.dist(new_xy, goal) <= GOAL_TOLERANCE
        rows.append(
            (
                (step + 1) * dt,
                segment,
                *target,
                vx,
                vy,
                wz,
                *new_xy,
                yaw,
                math.dist(xy, new_xy),
                sensed,
                collision,
                fallen,
                cmd[0],
                cmd[2],
                offset * sim.spec["control"]["action_scale"],
            )
        )
        xy = new_xy
        if collision or fallen or reached:
            break
    if trace is not None:
        with trace.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(TRACE_COLUMNS)
            writer.writerows(rows)
    score = score_commands(rows, dt, horizon)
    passed = (reached if navigation else score["command_ok"]) and not (fallen or collision)
    return {
        "case": case,
        "seed": seed,
        "passed": bool(passed),
        "fallen": fallen,
        "collision": collision,
        "elapsed_s": len(rows) * dt,
        "goal_reached": reached if navigation else None,
        "goal_error_m": math.dist(xy, goal) if navigation else None,
        "start_xy_m": start.tolist(),
        "final_xy_m": xy.tolist(),
        "path": path,
        "goal": goal,
        "trace": trace.name if trace else None,
        **score,
    }


def calibration_loss(gains):
    scores = [
        record("calibration", seed, gains, segments) for seed, segments in zip(DEVELOPMENT, CALIBRATION)
    ]
    return float(
        np.mean(
            [
                r["vx_mae_m_s"] / TRACKING_LIMITS["vx_mae_m_s"]
                + 0.55 * r["wz_mae_rad_s"] / TRACKING_LIMITS["wz_mae_rad_s"]
                + 3.0 * (not r["passed"])
                + 10.0 * r["fallen"]
                for r in scores
            ]
        )
    )


def train(pool, output):
    """Fit a bounded feedback map by cross-entropy search on disjoint trajectories."""
    rng = np.random.default_rng(FIT_SEED)
    low = np.array([0.07, 0.03, 0.92, 0.1])
    high = np.array([0.185, 0.25, 1.45, 2.30])
    mean = np.array([0.13, 0.11, 1.20, 1.25])
    spread = 0.27 * (high - low)
    history = []
    for epoch in range(4):
        proposals = np.clip(rng.normal(mean, spread, (10, 4)), low, high)
        proposals[0] = mean
        batch = [Gains(*map(float, values)) for values in proposals]
        losses = list(pool.map(calibration_loss, batch))
        history.extend(
            {"epoch": epoch + 1, "parameters": asdict(gains), "loss": loss}
            for gains, loss in zip(batch, losses)
        )
        keep = proposals[np.argsort(losses)[:3]]
        mean = keep.mean(axis=0)
        spread = np.maximum(keep.std(axis=0), 0.035 * (high - low))
        print(json.dumps({"epoch": epoch + 1, "minimum_loss": min(losses)}), flush=True)
    winner = min(history, key=lambda r: r["loss"])
    save(
        output / "fit.json",
        {
            "seed": FIT_SEED,
            "calibration_seeds": DEVELOPMENT,
            "profiles": CALIBRATION,
            "history": history,
            "winner": winner,
        },
    )
    return Gains(**winner["parameters"])


def evaluate(job):
    case, seed, label, gains, output = job
    trace = output / f"{label}_{case}_{seed}.csv"
    return {"controller": label, **record(case, seed, gains, trace=trace)}


def summarize(rows):
    walking = [r for r in rows if r["case"] in COMMANDS]
    navigation = [r for r in rows if r["case"] in COURSES]
    return {
        "command_pass": sum(r["passed"] for r in walking),
        "command_total": len(walking),
        "navigation_pass": sum(r["passed"] for r in navigation),
        "navigation_total": len(navigation),
        "vx_mae_m_s": float(np.mean([r["vx_mae_m_s"] for r in walking])),
        "wz_mae_rad_s": float(np.mean([r["wz_mae_rad_s"] for r in walking])),
        "falls": sum(r["fallen"] for r in rows),
        "collisions": sum(r["collision"] for r in rows),
        "navigation_elapsed_s": [r["elapsed_s"] for r in navigation],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--replay-fit", type=Path, help="Use a previously selected fit.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.replay_fit:
            fit = json.loads(args.replay_fit.read_text(encoding="utf-8"))
            tuned = Gains(**fit["winner"]["parameters"])
        else:
            tuned = train(pool, args.output)
        policies = {"original": Gains(0.0, 0.0, 1.0, 0.0), "calibrated": tuned}
        jobs = [
            (case, seed, name, gains, args.output)
            for seed in EVALUATION_SEEDS
            for case in (*COMMANDS, *COURSES)
            for name, gains in policies.items()
        ]
        episodes = list(pool.map(evaluate, jobs))
    summary = {name: summarize([r for r in episodes if r["controller"] == name]) for name in policies}
    save(
        args.output / "summary.json",
        {
            "robot": "Unitree Go1",
            "joint_order": JOINT_ORDER,
            "gait": POLICY.name,
            "policies": {name: asdict(gains) for name, gains in policies.items()},
            "commands": COMMANDS,
            "courses": COURSES,
            "test_seeds": EVALUATION_SEEDS,
            "assumptions": "Known furniture map and simulated localization, ideal five-ray range fan. "
            "Go1 phase-free actor with seeded joint perturbations of ±0.012 rad.",
            "tracking_limits": TRACKING_LIMITS,
            "goal_radius_m": GOAL_TOLERANCE,
            "time_limit_s": 75,
            "footprint_margin_m": FOOTPRINT_MARGIN,
            "summary": summary,
            "episodes": episodes,
        },
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
