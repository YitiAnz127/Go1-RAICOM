"""Go1 MuJoCo closed-loop test of chin-camera line following and inspection-point stopping.

The only vision inputs to the controller are rendered RGB samples. The lane geometry
and robot pose feed rendering and scoring, and stay outside the feedback interface.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from go1_limits import hardware, limits_for
from course_scene import ContactSimulator
from mini2_go1 import Gains, initialize, simulation
from raicom_mission import Camera, SEED, SIDE, network, save_json


@dataclass(frozen=True)
class Lane:
    case_id: str
    perturbation_seed: int
    amplitude: float
    frequency: float
    phase: float
    width: float
    crossing_x: float
    stop_x: float
    start_error_y: float
    start_error_yaw: float
    friction: float
    extra_mass: float
    frame_delay: int
    stress: bool

    def center(self, x):
        return self.amplitude * (np.sin(self.frequency * x + self.phase) - math.sin(self.phase))

    def slope(self, x):
        return self.amplitude * self.frequency * np.cos(self.frequency * x + self.phase)


def cases(split, n, panel=0):
    keys = [SEED, {"development": 7331, "test": 7357}[split]]
    if panel:
        keys.append(panel)
    rng = np.random.default_rng(np.random.SeedSequence(keys))
    result = []
    for i in range(n):
        stress = i % 2 == 1
        amplitude = rng.uniform(0.09, 0.17) if stress else rng.uniform(0.06, 0.13)
        result.append(
            Lane(
                f"lane-{split}-{panel}-{i:03d}",
                int(rng.integers(2**29)),
                float(amplitude),
                float(rng.uniform(1.85, 2.55)),
                float(rng.uniform(-math.pi, math.pi)),
                float(rng.uniform(0.090, 0.110)),
                float(rng.uniform(1.10, 1.89)),
                float(rng.uniform(3.15, 3.60)),
                float(rng.uniform(-0.085, 0.085)),
                float(rng.uniform(-0.19, 0.19)),
                float(rng.uniform(0.50, 1.12)),
                float(rng.uniform(0.45, 0.95) if stress else rng.uniform(0.0, 0.4)),
                int(stress),
                stress,
            )
        )
    return result


class GroundCamera:
    """Ray-plane projection of matte lane paint using the simulated trunk SE(3)."""

    def __init__(self, case):
        self.case = case
        self.camera = Camera(
            "cpu", "stress" if case.stress else "mission", case.perturbation_seed, "go1_chin"
        )
        self.offset = np.array(hardware()["cameras"]["mounts"]["chin"]["xyz_m"])
        dx, dy = self.camera.lens["tan_half_fov"]
        # The decoded image is rotated to put vehicle-forward at the upper edge.
        self.rays = np.stack(
            (-dy * self.camera.v.numpy(), -dx * self.camera.u.numpy(), -np.ones((SIDE, SIDE))), -1
        )
        self.white = torch.tensor([0.88, 0.875, 0.86])[:, None, None]
        self.ink = torch.tensor([0.057, 0.06, 0.062])[:, None, None]
        self.red = torch.tensor([0.86, 0.07, 0.065])[:, None, None]

    def frame(self, body_position, orientation):
        origin = body_position + orientation @ self.offset
        rays = self.rays @ orientation.T
        depth = -origin[2] / np.minimum(rays[:, :, 2], -0.02)
        x, y = (origin[:2] + rays[:, :, :2] * depth[:, :, None]).transpose(2, 0, 1)
        lane = self.case
        distance = (y - lane.center(x)) / np.sqrt(1 + lane.slope(x) ** 2)
        crossing = x - lane.crossing_x + (y - lane.center(lane.crossing_x)) * lane.slope(lane.crossing_x)
        paint = (np.abs(distance) < lane.width / 2) | (np.abs(crossing) < 0.05)
        marker = (x - lane.stop_x) ** 2 + (y - lane.center(lane.stop_x)) ** 2 < 0.053**2
        if lane.stress:
            paint &= np.abs(x - 0.692) > 0.009
        rgb = torch.where(torch.from_numpy(paint)[None], self.ink, self.white)
        rgb = torch.where(torch.from_numpy(marker)[None], self.red, rgb)
        return self.camera.light(rgb[None])


@dataclass(frozen=True)
class Feedback:
    forward: float
    cross_track_gain: float
    yaw_gain: float
    lead: float
    range_blend: float
    side_gain: float = 0.0
    slew_fraction: float = 1.0
    damping: float = 0.0
    damping_angle_cap: float | None = None


class MonitoredGo1(ContactSimulator):
    """Apply state-dependent rate feedback using measured dq at each 4 ms tick."""

    def __init__(self, policy, model):
        super().__init__(policy, model)
        self.dq_limit = np.asarray(hardware()["velocity_limits_rad_s"])
        self.effort_limit = np.asarray(hardware()["effort_limits_nm"])
        self.angle_limit = limits_for(model)
        self.kp = model.actuator_gainprm[:, 0]
        self.settings = None
        self.n_substeps = 1

    def physics_step(self):
        command = self.data.ctrl.copy()
        hard_contact = leg_contact = False
        self.speed_ratio = self.effort_ratio = 0.0
        self.excess_steps = 0
        self.position_excess = 0
        for _ in range(self.spec["n_substeps"]):
            dq = self.data.qvel[6:]
            over = np.maximum(np.abs(dq) - 0.42 * self.dq_limit, 0.0)
            correction = self.settings.damping * np.sign(dq) * over / self.kp
            if self.settings.damping_angle_cap is not None:
                correction = np.clip(
                    correction, -self.settings.damping_angle_cap, self.settings.damping_angle_cap
                )
            self.data.ctrl[:] = np.clip(command - correction, *self.angle_limit.T)
            super().physics_step()
            speed = float(np.max(np.abs(self.data.qvel[6:]) / self.dq_limit))
            self.speed_ratio = max(self.speed_ratio, speed)
            self.excess_steps += int(speed > 1.00001)
            self.effort_ratio = max(
                self.effort_ratio, float(np.max(np.abs(self.data.actuator_force) / self.effort_limit))
            )
            angles = self.data.qpos[7:]
            self.position_excess += int(
                np.any((angles < self.angle_limit[:, 0]) | (angles > self.angle_limit[:, 1]))
            )
            hard_contact |= self.hard_floor
            leg_contact |= self.leg_floor
        self.hard_floor, self.leg_floor = hard_contact, leg_contact
        self.data.ctrl[:] = command


class LineTracker:
    def __init__(self, model, feedback):
        self.model = model
        self.feedback = feedback
        self.confirmations = 0
        self.remaining = None
        self.stop = False
        self.command = (0.0, 0.0)
        self.first_view = None
        self.filter = None
        self.side_speed = 0.0
        self.profile = hardware()["cameras"]["mounts"]["chin"]["xyz_m"]
        self.nominal_height = hardware()["simulation"]["reset_z_m"]["flat_policy"]
        self.fov = hardware()["cameras"]["gazebo_plugin_only"]

    def odometry(self, longitudinal_speed, dt):
        if self.remaining is not None:
            self.remaining -= dt * longitudinal_speed
            if self.remaining <= self.feedback.lead:
                self.stop = True
                self.command = (0.0, 0.0)

    def observe(self, image, tick, up_body):
        if self.stop:
            return
        result = self.model(image)[0].numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Invalid Go1 lane network prediction")
        redness = image[0, 0] - torch.maximum(image[0, 1], image[0, 2])
        candidate = result[3] > 1.1 and int((redness > 0.19).sum()) >= 5
        self.confirmations = self.confirmations + 1 if candidate else 0
        if self.confirmations >= 3:
            distance = float(np.clip(result[4] * 0.6, 0.10, 0.62))
            if self.remaining is None:
                self.remaining = distance
                self.first_view = tick
            elif self.remaining > 0.24:
                blend = self.feedback.range_blend
                self.remaining = (1 - blend) * self.remaining + blend * distance
        estimate = result[:3] * np.array([0.15, 0.45, 1.7])
        self.filter = estimate if self.filter is None else 0.78 * estimate + 0.22 * self.filter
        lateral, yaw, curvature = self.filter
        speed = self.feedback.forward
        correction = -lateral
        if self.remaining is not None:
            speed = min(speed, max(0.11, 0.85 * self.remaining))
            if candidate:
                # Image centroid and IMU up vector give a relative measurement
                # using the nominal trunk height rather than simulation pose.
                v, u = (redness > 0.19).nonzero().float().mean(0).numpy() * (2 / (SIDE - 1)) - 1.0
                width, height = self.fov["resolution_px"]
                scale = math.tan(self.fov["horizontal_fov_rad"] / 2)
                ray = np.array([-v * scale * height / width, -u * scale, -1.0])
                camera_origin = np.asarray(self.profile)
                depth = -(self.nominal_height + camera_origin @ up_body) / min(-0.2, ray @ up_body)
                marker = camera_origin + ray * depth
                correction = 0.55 * marker[1] - 0.45 * lateral
        self.side_speed = float(np.clip(self.feedback.side_gain * correction, -0.17, 0.17))
        omega = (
            speed * curvature - self.feedback.cross_track_gain * lateral - self.feedback.yaw_gain * yaw
        )
        self.command = (speed, float(np.clip(omega, -0.85, 0.85)))


def initialize_worker(weights, fit_file):
    global model, gains, original_mass, original_inertia, physical_sim
    torch.set_num_threads(1)
    model = network(5)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    gains = Gains(**json.loads(Path(fit_file).read_text(encoding="utf-8"))["winner"]["parameters"])
    loaded = simulation(())
    physical_sim = MonitoredGo1(loaded.policy, loaded.model)
    trunk = physical_sim.model.body("trunk")
    original_mass, original_inertia = float(trunk.mass[0]), trunk.inertia.copy()


@torch.inference_mode()
def trial(item):
    case, feedback = item
    sim = physical_sim
    sim.settings = feedback
    data = sim.data
    torso = sim.model.body("trunk")
    torso.mass[:] = original_mass + case.extra_mass
    torso.inertia[:] = original_inertia * (1 + case.extra_mass / original_mass)
    sim.model.geom("floor").friction[0] = case.friction
    mujoco.mj_setConst(sim.model, data)
    initialize(sim, case.perturbation_seed)
    initial_yaw = case.start_error_yaw + math.atan(case.slope(0.0))
    data.qpos[1] = case.start_error_y
    data.qpos[3:7] = (math.cos(initial_yaw / 2), 0.0, 0.0, math.sin(initial_yaw / 2))
    mujoco.mj_forward(sim.model, data)
    limits = limits_for(sim.model)
    speed_limits = np.array(hardware()["velocity_limits_rad_s"])
    scale = float(sim.spec["control"]["action_scale"])
    dt = float(sim.spec["control_dt"])
    camera = GroundCamera(case)
    tracker = LineTracker(model, feedback)
    max_lateral = max_pitch = max_roll = max_speed_ratio = max_torque_ratio = 0.0
    hold_ticks = limit_ticks = nonfoot_ticks = excess_speed_ticks = 0
    position_excess = rate_limited_ticks = 0
    frames = []
    errors = []
    stop_center = np.array([case.stop_x, case.center(case.stop_x)])
    camera_height_min = math.inf
    camera_height_max = -math.inf
    goal_half_extents = np.array(hardware()["geometry"]["trunk_collision_box_lwh_m"][:2]) / 2
    fail = "timeout"
    crossed = False
    for tick in range(round(26.0 / dt)):
        rotation = data.xmat[torso.id].reshape(3, 3)
        measured = float(rotation[:, 0] @ data.qvel[:3])
        if tick % 5 == 0 and not tracker.stop:
            camera_z = float(data.xpos[torso.id, 2] + rotation[2] @ camera.offset)
            camera_height_min = min(camera_height_min, camera_z)
            camera_height_max = max(camera_height_max, camera_z)
            frames.append((camera.frame(data.xpos[torso.id], rotation), rotation[2].copy()))
            if len(frames) > case.frame_delay:
                frame, up = frames.pop(0)
                tracker.observe(frame, tick, up)
        target_v, target_w = tracker.command
        command, thigh = gains.command(target_v, target_w, measured)
        command = (command[0], tracker.side_speed, command[2])
        if tracker.stop:
            command, thigh = (0.0, 0.0, 0.0), 0.0
        action = sim.policy.action(sim.observe(command))
        action[1::3] += thigh
        request = sim.default_pose + scale * np.clip(action, -1.0, 1.0)
        clipped = np.clip(request, limits[:, 0], limits[:, 1])
        limit_ticks += int(np.any(clipped != request))
        if feedback.slew_fraction < 1.0:
            max_delta = feedback.slew_fraction * speed_limits * dt
            limited = np.clip(clipped, data.ctrl - max_delta, data.ctrl + max_delta)
            rate_limited_ticks += int(np.any(limited != clipped))
            clipped = limited
        sim.step(command=command, action=(clipped - sim.default_pose) / scale)
        if not np.isfinite(data.qpos).all() or np.any(data.warning.number):
            raise FloatingPointError(f"Invalid Go1 physics in {case.case_id}")
        rotation = data.xmat[torso.id].reshape(3, 3)
        tracker.odometry(float(rotation[:, 0] @ data.qvel[:3]), dt)
        max_speed_ratio = max(max_speed_ratio, sim.speed_ratio)
        max_torque_ratio = max(max_torque_ratio, sim.effort_ratio)
        excess_speed_ticks += sim.excess_steps
        position_excess += sim.position_excess
        nonfoot_ticks += int(sim.leg_floor)
        x, y = data.qpos[:2]
        cross_error = abs(y - case.center(x)) / math.sqrt(1 + case.slope(x) ** 2)
        errors.append(float(cross_error))
        crossed |= bool(x > case.crossing_x)
        max_lateral = max(max_lateral, float(cross_error))
        max_pitch = max(max_pitch, abs(math.asin(np.clip(rotation[2, 0], -1.0, 1.0))))
        max_roll = max(max_roll, abs(math.atan2(rotation[2, 1], rotation[2, 2])))
        if sim.hard_floor or rotation[2, 2] < 0.65 or data.qpos[2] < 0.15:
            fail = "fall"
            break
        if cross_error > 0.21:
            fail = "lost_line"
            break
        if x > case.stop_x + 0.40:
            fail = "missed_marker"
            break
        stopped = tracker.stop and np.linalg.norm(data.qvel[:2]) < 0.058 and abs(data.qvel[5]) < 0.14
        hold_ticks = hold_ticks + 1 if stopped else 0
        if hold_ticks >= 25:
            fail = "stopped"
            break
    # Horizontal projection of the central trunk face. The point must lie in
    # the projected rectangle even when the trunk is pitched and rolled.
    local = np.linalg.solve(rotation[:2, :2], stop_center - data.qpos[:2])
    coverage = bool(np.all(np.abs(local) <= goal_half_extents))
    if fail == "stopped" and not coverage:
        fail = "stopped_off_point"
    passed = crossed and coverage and fail == "stopped"
    return {
        "case": asdict(case),
        "passed": passed,
        "result": "pass" if passed else fail,
        "elapsed_s": (tick + 1) * dt,
        "marker_confirmed": tracker.first_view is not None,
        "confirmed_at_s": tracker.first_view * dt if tracker.first_view is not None else None,
        "crossed_intersection": crossed,
        "station_inside_trunk": coverage,
        "hold_ticks": hold_ticks,
        "end_point_error_body_m": local.tolist(),
        "center_error_m": float(np.linalg.norm(stop_center - data.qpos[:2])),
        "max_cross_track_m": max_lateral,
        "mean_cross_track_m": float(np.mean(errors)),
        "peak_pitch_deg": math.degrees(max_pitch),
        "peak_roll_deg": math.degrees(max_roll),
        "camera_height_m": [camera_height_min, camera_height_max],
        "joint_target_clipped_ticks": limit_ticks,
        "leg_floor_ticks": nonfoot_ticks,
        "max_speed_ratio": max_speed_ratio,
        "excess_speed_ticks": excess_speed_ticks,
        "max_torque_ratio": max_torque_ratio,
        "position_excess_ticks": position_excess,
        "rate_limited_control_ticks": rate_limited_ticks,
        "strict_pass": bool(
            passed and not excess_speed_ticks and not position_excess and max_torque_ratio <= 1.00001
        ),
    }


def summarize(rows):
    return {
        "trials": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "falls": sum(r["result"] == "fall" for r in rows),
        "line_losses": sum(r["result"] == "lost_line" for r in rows),
        "detected": sum(r["marker_confirmed"] for r in rows),
        "max_cross_track_m": max(r["max_cross_track_m"] for r in rows),
        "mean_cross_track_m": float(np.mean([r["mean_cross_track_m"] for r in rows])),
        "end_error_p95_m": float(np.percentile([r["center_error_m"] for r in rows], 95)),
        "mean_elapsed_s": float(np.mean([r["elapsed_s"] for r in rows])),
        "max_speed_ratio": max(r["max_speed_ratio"] for r in rows),
        "max_torque_ratio": max(r["max_torque_ratio"] for r in rows),
        "joint_target_clipped_ticks": sum(r["joint_target_clipped_ticks"] for r in rows),
        "excess_speed_ticks": sum(r["excess_speed_ticks"] for r in rows),
        "position_excess_ticks": sum(r["position_excess_ticks"] for r in rows),
        "strict_pass": sum(r["strict_pass"] for r in rows),
        "peak_pitch_deg": max(r["peak_pitch_deg"] for r in rows),
        "peak_roll_deg": max(r["peak_roll_deg"] for r in rows),
        "chin_z_range_m": [
            min(r["camera_height_m"][0] for r in rows),
            max(r["camera_height_m"][1] for r in rows),
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("runs/raicom_chin_20261212/lane.pt"))
    p.add_argument("--calibration", type=Path, default=Path("runs/mini2_go1_20261212/fit.json"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--development", type=int, default=12)
    p.add_argument("--trials", type=int, default=72)
    p.add_argument("--panel", type=int, default=3)
    p.add_argument(
        "--rate-study", action="store_true", help="Reproduce the original rate-feedback sweep"
    )
    p.add_argument("--tune", action="store_true", help="Fit capped damping on the development set")
    p.add_argument(
        "--frozen",
        type=Path,
        default=Path("runs/raicom_physical_lane_rates_20261212/summary.json"),
        help="Default mode uses saved parameters without tuning",
    )
    args = p.parse_args()
    if min(args.development, args.trials) < 2:
        p.error("Require at least two scenes per split")
    args.output.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.weights.parent / "summary.json").read_text(encoding="utf-8"))
    if source["camera_profile"]["camera"] != "camera_chin":
        p.error("Expected a model trained for camera_chin")
    candidates = (
        Feedback(0.22, 6.2, 2.6, 0.035, 0.45, 3.2),
        Feedback(0.22, 6.2, 2.6, 0.035, 0.45, 3.2, 0.65, 1.0),
        Feedback(0.21, 6.2, 2.6, 0.035, 0.45, 3.2, 0.55, 2.0),
        Feedback(0.19, 6.2, 2.6, 0.035, 0.45, 3.2, 0.45, 2.8),
    )
    if not args.rate_study:
        candidates = (
            Feedback(0.21, 6.2, 2.6, 0.035, 0.45, 3.2, 0.55, 2.0, 0.22),
            Feedback(0.20, 6.2, 2.6, 0.035, 0.45, 3.2, 0.47, 2.3, 0.25),
            Feedback(0.19, 6.2, 2.6, 0.035, 0.45, 3.2, 0.41, 2.5, 0.28),
        )
    with ProcessPoolExecutor(
        args.workers, initializer=initialize_worker, initargs=(args.weights, args.calibration)
    ) as pool:
        if args.tune or args.rate_study:
            development = cases("development", args.development, args.panel)
            tuning = []
            for settings in candidates:
                rows = list(pool.map(trial, [(case, settings) for case in development]))
                result = {"parameters": asdict(settings), "metrics": summarize(rows), "episodes": rows}
                tuning.append(result)
                print(
                    json.dumps(
                        {
                            "split": "development",
                            "parameters": result["parameters"],
                            "metrics": result["metrics"],
                        }
                    ),
                    flush=True,
                )
            best = min(
                tuning,
                key=lambda r: (
                    -r["metrics"]["strict_pass"],
                    -r["metrics"]["passed"],
                    r["metrics"]["excess_speed_ticks"],
                    r["metrics"]["falls"],
                    0.0 if args.rate_study else r["metrics"]["max_speed_ratio"],
                    r["metrics"]["end_error_p95_m"],
                    r["metrics"]["mean_cross_track_m"],
                ),
            )
            save_json(args.output / "development.json", {"tuning": tuning, "picked": best["parameters"]})
            chosen = Feedback(**best["parameters"])
        else:
            locked = json.loads(args.frozen.read_text(encoding="utf-8"))
            chosen = Feedback(**locked["parameters"])
        rows = list(pool.map(trial, [(case, chosen) for case in cases("test", args.trials, args.panel)]))
    summary = {
        "weights": str(args.weights),
        "gains": str(args.calibration),
        "camera": source["camera_profile"],
        "physics": "Go1 50 Hz commands and 250 Hz substeps, 10 Hz chin images, estimated body-speed odometry",
        "scope": "Procedural arc with one crossing and one inspection point. No complete mission or gesture execution.",
        "panel": args.panel,
        "parameters": asdict(chosen),
        "test": summarize(rows),
        "frozen_from": None if args.tune or args.rate_study else str(args.frozen),
        "nominal": summarize([r for r in rows if not r["case"]["stress"]]),
        "stress": summarize([r for r in rows if r["case"]["stress"]]),
        "episodes": rows,
    }
    save_json(args.output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("parameters", "test", "nominal", "stress")}), flush=True)


if __name__ == "__main__":
    main()
