"""Fixed held-out indoor/outdoor Go1 tests. Geometry is read only after policy inference."""

import argparse
import json
import math
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import sys

import numpy as np


CASES = ("indoor", "threshold", "sidewalk", "ramp", "curb", "pedestrian", "edge", "depth_loss")
MODES = ("learned", "baseline", "blind")
SEEDS = (186701, 291073, 437719)
VIDEO_CASES = ("ramp", "pedestrian", "depth_loss")
PROTOCOL = {
    "time_limit_s": 40.0,
    "goal_radius_m": 0.40,
    "pedestrian_corridor_halfwidth_m": 0.65,
    "pedestrian_encounter_x_m": 1.60,
    "restore_progress_m": 0.35,
    "edge_min_approach_m": 0.35,
    "edge_approach_band_m": 1.25,
    "edge_hold_s": 1.0,
    "depth_loss_min_approach_m": 0.25,
    "braking_allowance_s": 0.50,
    "stop_drift_m": 0.075,
    "stop_vx_command_m_s": 0.035,
    "stop_wz_command_rad_s": 0.15,
}


def point(row):
    return (row["x"], row["y"])


def stopped(window, min_duration):
    """Score parking using physical XY drift and sustained zero-motion commands."""
    if not window or window[-1]["t"] - window[0]["input_t"] < min_duration - 1e-5:
        return False
    anchor = (window[0]["input_x"], window[0]["input_y"])
    return all(
        abs(row["vx_command"]) <= PROTOCOL["stop_vx_command_m_s"]
        and abs(row["wz_command"]) <= PROTOCOL["stop_wz_command_rad_s"]
        and math.dist(anchor, point(row)) <= PROTOCOL["stop_drift_m"]
        for row in window
    )


def episode_metrics(case, scene, rows, origin):
    start = tuple(origin[:2])
    goal = tuple(float(v) for v in scene.goal)
    final = rows[-1]
    endpoint_error = math.dist(point(final), goal)
    progress = math.dist(start, goal) - endpoint_error
    fallen = any(r["fallen"] for r in rows)
    collision = any(r["collision"] for r in rows)
    measured_reach = endpoint_error <= PROTOCOL["goal_radius_m"]
    reached = measured_reach and final["reached"]
    parked = stopped([r for r in rows if r["t"] > final["t"] - 1.0], 0.95)
    checks = {"no_fall": not fallen, "no_collision": not collision}
    extra = {}
    if case != "edge":
        checks["reached_goal"] = reached
    if case in ("threshold", "sidewalk", "ramp", "curb"):
        end_x = float(scene.feature_end_x)
        checks["traversed_feature"] = start[0] < end_x <= max(r["x"] for r in rows)
        feature_x = float(scene.feature_x)

        # Interpolate measured base XY at both physical boundaries. Passing around the
        # end of a narrow threshold must not count as crossing the threshold.
        def crossed_at_y(x):
            for r in rows:
                if r["input_x"] < x <= r["x"]:
                    f = (x - r["input_x"]) / (r["x"] - r["input_x"])
                    return r["input_y"] + f * (r["y"] - r["input_y"])
            return None

        crossing_y = [crossed_at_y(x) for x in (feature_x, end_x)]
        checks["crossed_inside_terrain"] = all(
            y is not None and abs(y) < scene.half_width for y in crossing_y
        )
        extra.update(feature_x_m=feature_x, feature_end_x_m=end_x, crossing_y_m=crossing_y)
        if case in ("ramp", "curb"):
            actual_rise = final["z"] - origin[2]
            checks["climbed_raised_surface"] = actual_rise >= 0.5 * scene.height
            extra.update(surface_rise_m=scene.height, final_base_rise_m=actual_rise)
        extra["max_base_z_rise_m"] = max(r["z"] for r in rows) - origin[2]
        if case in ("threshold", "curb", "ramp"):
            # Associate commands with the pose at the input image, before the commanded step.
            front_dist = [(feature_x - r["input_front_x"], r["lift_command_m"]) for r in rows]
            positive = [(d, lift) for d, lift in front_dist if d >= 0.0 and lift > 0.0]
            approaching = [(d, lift) for d, lift in positive if 0.05 <= d <= 1.0]
            extra.update(
                approach_max_extra_lift_command_m=max(
                    (lift for _, lift in approaching), default=None
                ),
                first_pre_feature_extra_lift_distance_m=positive[0][0] if positive else None,
                first_in_window_extra_lift_distance_m=approaching[0][0] if approaching else None,
            )
        if case == "sidewalk":
            # Centreline of the constructed sidewalk is world y=0.
            max_abs_y = max(abs(r["y"]) for r in rows)
            seams = tuple(scene.seams)
            crossed = sum(
                all(
                    v is not None and abs(v) <= scene.half_width
                    for v in (crossed_at_y(left), crossed_at_y(right))
                )
                for left, right, _ in seams
            )
            checks["crossed_all_surface_joints"] = bool(seams) and crossed == len(seams)
            extra.update(
                surface_joints=len(seams),
                joints_crossed=crossed,
                rough_interval_x_m=[seams[0][0], seams[-1][1]] if seams else None,
                max_abs_y_m=max_abs_y,
            )
            checks["base_within_sidewalk"] = max_abs_y <= float(scene.half_width)
    if case == "pedestrian":
        ped_x = float(scene.feature_x)
        f = (ped_x - start[0]) / (goal[0] - start[0])
        lane_y = start[1] + f * (goal[1] - start[1])
        blocked = [
            r
            for r in rows
            if abs(r["ped_y"] - lane_y) <= PROTOCOL["pedestrian_corridor_halfwidth_m"]
        ]
        checks["encounter_observed"] = any(
            abs(ped_x - r["x"]) <= PROTOCOL["pedestrian_encounter_x_m"] for r in blocked
        )
        last_blocked_t = blocked[-1]["t"] if blocked else None
        clear = [r for r in rows if last_blocked_t is not None and r["t"] > last_blocked_t]
        restored = final["x"] - clear[0]["x"] if clear else 0.0
        checks["advanced_after_clear"] = restored >= PROTOCOL["restore_progress_m"]
        extra.update(
            min_person_center_distance_m=min(r["person_center_distance"] for r in rows),
            last_corridor_occupied_s=last_blocked_t,
            progress_after_clear_m=restored,
        )
    if case == "edge":
        lip = float(scene.edge_x)
        final_clearance = lip - final["front_x"]
        closest = lip - max(r["max_front_x"] for r in rows)
        approach = max(r["x"] for r in rows) - start[0]
        checks.update(
            approached_edge=approach >= PROTOCOL["edge_min_approach_m"]
            and 0.0 <= final_clearance <= PROTOCOL["edge_approach_band_m"],
            feet_and_body_before_edge=closest >= 0.0,
            parked_at_edge=parked,
        )
        extra.update(
            edge_x_m=lip,
            closest_front_clearance_m=closest,
            final_front_clearance_m=final_clearance,
            actual_approach_m=approach,
        )
    if case == "depth_loss":
        onset, recovery = (float(v) for v in scene.loss_interval)
        outage = [r for r in rows if onset <= r["input_t"] < recovery]
        previous = [r for r in rows if r["input_t"] < onset]
        after = [r for r in rows if r["input_t"] >= recovery and r["raw_valid_fraction"] > 0.10]
        before_progress = outage[0]["input_x"] - start[0] if outage else 0.0
        after_progress = final["x"] - after[0]["input_x"] if after else 0.0
        braking_window = [
            r for r in outage if r["input_t"] >= onset + PROTOCOL["braking_allowance_s"]
        ]
        expected_hold = max(0.0, recovery - onset - PROTOCOL["braking_allowance_s"] - 0.35)
        delayed_sample = braking_window[0]["input_t"] if braking_window else None
        checks.update(
            advanced_before_outage=before_progress >= PROTOCOL["depth_loss_min_approach_m"],
            actual_camera_outage=bool(previous and outage and after)
            and all(r["raw_valid_fraction"] == 0.0 for r in outage),
            parked_during_outage=stopped(braking_window, max(0.32, expected_hold)),
            advanced_after_recovery=after_progress >= PROTOCOL["restore_progress_m"],
        )
        extra.update(
            outage_interval_s=[onset, recovery],
            progress_before_outage_m=before_progress,
            progress_after_recovery_m=after_progress,
            first_scored_hold_input_s=delayed_sample,
        )
    commands = np.array([[r["vx_command"], r["wz_command"], r["lift_command_m"]] for r in rows])
    jumps = np.diff(commands, axis=0, prepend=np.zeros((1, 3)))
    variation = float(np.sum(np.abs(jumps) / [.39, .8, .04]))
    return {
        "work_j": float(sum(r["work_j"] for r in rows)),
        "command_variation": variation,
        "passed": all(checks.values()),
        "checks": checks,
        "time_s": final["t"],
        "origin_xyz_m": list(origin),
        "goal_xy_m": list(goal),
        "final_xyz_m": [*point(final), final["z"]],
        "actual_distance_m": sum(math.dist((r["input_x"], r["input_y"]), point(r)) for r in rows),
        "goal_progress_m": progress,
        "goal_distance_m": endpoint_error,
        "goal_reached": reached,
        "collision": collision,
        "fallen": fallen,
        "parked_at_end": parked,
        "mean_actual_planar_speed_m_s": float(np.mean([r["speed"] for r in rows])),
        "input_valid_fraction_mean": float(np.mean([r["input_valid_fraction"] for r in rows])),
        **extra,
    }


def controller_input(obs, mode):
    if mode != "blind":
        return obs
    return dict(obs, depth=np.zeros_like(obs["depth"]), valid=np.zeros_like(obs["valid"]))


class EpisodeVideo:
    """Left is a live MuJoCo render; right is the exact camera array consumed by the controller."""

    def __init__(self, out, robot, scene, case, mode):
        import mujoco

        self.out = out
        self.robot = robot
        self.scene = scene
        self.title = f"{case}   /   {mode}"
        self.renderer = mujoco.Renderer(robot.model, height=320, width=448)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 122.0, -23.0, 2.3
        self.options = mujoco.MjvOption()
        self.options.geomgroup[5] = 1
        self.encoder = None
        self.trail = []
        from .terrain import MAX_DEPTH

        self.max_depth = MAX_DEPTH

    def append(self, obs, pose, action, period):
        import imageio_ffmpeg
        from PIL import Image, ImageDraw

        t = float(obs["t"])
        self.camera.lookat[:] = (pose[0] + 0.25, pose[1], pose[2] * 0.75)
        self.renderer.update_scene(self.robot.data, camera=self.camera, scene_option=self.options)
        rgb = Image.fromarray(self.renderer.render())
        frame = Image.new("RGB", (768, 360), "#132028")
        frame.paste(rgb, (0, 0))
        depth = np.asarray(obs["depth"], dtype=float)
        valid = np.asarray(obs["valid"], dtype=bool) & np.isfinite(depth)
        valid_depth = np.where(valid, depth, 0.0)
        u = np.clip(valid_depth / self.max_depth, 0.0, 1.0)
        # Near is amber, far is blue and invalid rays are black. No interpolation invents detail.
        palette = [(255, 184, 73), (83, 195, 171), (70, 127, 177), (41, 61, 99)]
        col = np.stack(
            [np.interp(u, [0.0, 0.22, 0.55, 1.0], [c[k] for c in palette]) for k in range(3)],
            axis=-1,
        )
        col[~valid] = 0
        depth_im = Image.fromarray(col.astype(np.uint8)).resize(
            (300, 150), Image.Resampling.NEAREST
        )
        frame.paste(depth_im, (458, 33))
        d = ImageDraw.Draw(frame)
        d.text((458, 10), f"CAMERA DEPTH   0-{self.max_depth:g} m   invalid = black", fill="white")
        d.text((458, 190), f"valid {valid.mean():.0%}   sensor {t:.2f} s", fill="white")
        self.trail.append((float(pose[0]), float(pose[1])))
        start, goal = self.scene.start, self.scene.goal
        xmin, xmax = min(start[0], goal[0]) - 0.45, max(start[0], goal[0]) + 0.45
        ymin, ymax = min(start[1], goal[1]) - 1.6, max(start[1], goal[1]) + 1.6

        def pix(pt):
            return (
                round(459 + 290 * (pt[0] - xmin) / (xmax - xmin)),
                round(302 - 72 * (pt[1] - ymin) / (ymax - ymin)),
            )

        d.rectangle((458, 222, 751, 306), outline="#597281")
        d.line((pix(start), pix(goal)), fill="#637882", width=1)
        if len(self.trail) > 1:
            d.line([pix(p) for p in self.trail], fill="#66d9c7", width=2)
        gx, gy = pix(goal)
        d.ellipse((gx - 3, gy - 3, gx + 3, gy + 3), outline="#f9b86f")
        d.text((460, 209), "MEASURED BASE PATH   /   GOAL", fill="white")
        d.text((10, 325), self.title, fill="white")
        d.text(
            (275, 325),
            f"base {obs['speed']:.2f} m/s    command {action[0]:.2f} m/s   yaw {action[1]:+.2f} rad/s",
            fill="white",
        )
        if self.encoder is None:
            self.encoder = imageio_ffmpeg.write_frames(
                str(self.out), frame.size, fps=1.0 / period, codec="libx264", macro_block_size=2
            )
            self.encoder.send(None)
        self.encoder.send(frame.tobytes())

    def close(self):
        try:
            if self.encoder is not None:
                self.encoder.close()
        finally:
            self.renderer.close()


def json_file(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp.replace(path)


def run_one(case, seed, mode, model, out, make_video, *, env_factory=None, controller_factory=None):
    from go1_terrain import Go1Walk
    from .runtime_policy import load_policy

    env = (env_factory or Go1Walk)(case, seed, mode="test")
    video = None
    try:
        obs = env.reset()
        controller = (controller_factory or load_policy)(model, mode=mode)
        scene = env.scene
        robot = env.robot
        origin = tuple(float(v) for v in robot.data.qpos[:3])
        pose = origin
        input_front_x = env._front_x()
        stem = f"{case}_{seed}_{mode}"
        rows = []
        if make_video:
            video = EpisodeVideo(out / (stem + ".mp4"), robot, scene, case, mode)
        while float(obs["t"]) < PROTOCOL["time_limit_s"] - 1e-7:
            seen = controller_input(obs, mode)
            action = tuple(float(a) for a in controller.act(seen))
            if len(action) != 3 or not np.isfinite(action).all():
                raise ValueError(f"Invalid controller command {action}")
            t0 = float(obs["t"])
            # Rendering and camera frame share the same pre-action physical state.
            if video is not None:
                period = math.ceil((env.dt - 1e-8) / robot.dt) * robot.dt
                video.append(seen, pose, action, period)
            next_obs, info = env.step(action)
            t1 = float(info["t"])
            if t1 <= t0 or not math.isclose(t1, float(next_obs["t"]), abs_tol=1e-5):
                raise ValueError("Environment time failed to advance consistently")
            xyz = (float(info["x"]), float(info["y"]), float(robot.data.qpos[2]))
            row = dict(
                input_t=t0,
                t=t1,
                input_x=pose[0],
                input_y=pose[1],
                x=xyz[0],
                y=xyz[1],
                z=xyz[2],
                yaw=float(info["yaw"]),
                speed=float(info["speed"]),
                work_j=float(info["work_j"]),
                controller_reason=controller.last_reason,
                foot_contacts=robot.foot_contacts.tolist(),
                feet_xyz_m=robot.data.geom_xpos[robot.foot_ids].tolist(),
                vx_command=action[0],
                wz_command=action[1],
                lift_command_m=action[2],
                raw_valid_fraction=float(obs.get("raw_valid_fraction", np.asarray(obs["valid"], dtype=bool).mean())),
                input_valid_fraction=float(np.asarray(seen["valid"], dtype=bool).mean()),
                collision=bool(info["collision"]),
                fallen=bool(info["fallen"]),
                reached=bool(info["reached"]),
            )
            row.update(
                input_front_x=input_front_x,
                front_x=float(info["front_x"]),
                max_front_x=float(info.get("max_front_x", info["front_x"])),
            )
            if "depth_source_t" in obs:
                row["depth_source_t"] = float(obs["depth_source_t"])
                row["depth_age_s"] = float(t0 - obs["depth_source_t"])
            if case == "pedestrian":
                px, py = scene.pedestrian_xy(t1)
                row.update(
                    ped_x=float(px),
                    ped_y=float(py),
                    person_center_distance=math.hypot(xyz[0] - px, xyz[1] - py),
                )
            rows.append(row)
            obs, pose, input_front_x = next_obs, xyz, row["front_x"]
            if row["fallen"] or row["collision"] or (row["reached"] and case != "edge"):
                break
        results = episode_metrics(case, scene, rows, origin)
        if hasattr(env, "additional_checks"):
            results["checks"].update(env.additional_checks(rows))
            results["passed"] = all(results["checks"].values())
        results.update(
            case=case,
            seed=seed,
            mode=mode,
            trace=stem + ".json",
            video=stem + ".mp4" if video else None,
        )
        json_file(out / (stem + ".json"), {"result": results, "steps": rows})
        return results
    finally:
        if video is not None:
            video.close()
        if hasattr(env, "close"):
            env.close()


def summarise(episodes):
    groups = {}
    for e in episodes:
        groups.setdefault(e["mode"], {}).setdefault(e["case"], []).append(e)
    return {
        mode: {
            case: {
                "n": len(items),
                "passed": sum(r["passed"] for r in items),
                "falls": sum(r["fallen"] for r in items),
                "collisions": sum(r["collision"] for r in items),
                "mean_goal_progress_m": float(np.mean([r["goal_progress_m"] for r in items])),
            }
            for case, items in by_case.items()
        }
        for mode, by_case in groups.items()
    }
