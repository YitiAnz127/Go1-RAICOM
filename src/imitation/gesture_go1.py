"""Timestamped COCO-17 pose commands and closed-loop Go1 simulation checks."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Command:
    label: str
    valid: bool
    vx: float = 0.0
    wz: float = 0.0
    squat: float = 0.0


def bend_angle(a, b, c):
    incoming, outgoing = b - a, c - b
    norm = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
    if norm < 1e-6:
        return None
    return math.acos(float(np.clip(np.dot(incoming, outgoing) / norm, -1, 1)))


class PoseMapper:
    """Gesture features are relative to the observed torso, in robot camera coordinates."""

    def __init__(self):
        self.last_frame = -math.inf
        self.invalidate()

    def invalidate(self):
        self.identity = None
        self.neutral_started = None
        self.reference_hips = None
        self.reference_scale = None
        self.armed = False
        self.side = 0
        self.alternations = 0
        self.last_raise = -math.inf
        self.turn = 0
        self.turn_start = -math.inf
        self.amount = 0.0
        self.command = Command("invalid", False)
        return self.command

    def update(self, now, frame_time, keypoints, track_id=1, *, connected=True, emergency=False):
        if (
            emergency
            or not connected
            or not math.isfinite(frame_time)
            or not 0 <= now - frame_time <= 0.16
        ):
            return self.invalidate()
        if frame_time < self.last_frame:
            return self.invalidate()
        if frame_time == self.last_frame:
            return self.command
        if frame_time - self.last_frame > 0.16:
            self.invalidate()
        self.last_frame = frame_time
        if keypoints is None or track_id is None:
            return self.invalidate()
        if self.identity is not None and track_id != self.identity:
            return self.invalidate()
        points = np.asarray(keypoints, dtype=float)
        if points.shape != (17, 3) or not np.isfinite(points[5:]).all() or points[5:, 2].min() < 0.52:
            return self.invalidate()
        xy = points[:, :2]
        hips = xy[11:13].mean(axis=0)
        shoulder = xy[5:7].mean(axis=0)
        length = float(np.linalg.norm(hips - shoulder))
        if length < 8:
            return self.invalidate()
        if self.reference_hips is not None and (
            np.linalg.norm(hips - self.reference_hips) > 0.90 * self.reference_scale
            or not 0.60 <= length / self.reference_scale <= 1.55
        ):
            return self.invalidate()
        self.reference_hips = hips.copy()
        self.reference_scale = length
        down = (hips - shoulder) / length
        right = np.array([down[1], -down[0]])
        bends = [bend_angle(xy[i], xy[i + 2], xy[i + 4]) for i in (11, 12)]
        if None in bends:
            return self.invalidate()
        self.identity = track_id
        squat = float(np.clip((min(bends) - math.radians(15)) / math.radians(85), 0, 1))
        self.amount += 0.42 * (squat - self.amount)
        raised = [i for i in (9, 10) if (xy[i] - shoulder) @ down < -0.46 * length]
        if len(raised) > 1:
            return self.invalidate()
        if not self.armed:
            # Reacquire a stable, neutral full-body pose before accepting commands.
            leg_offset = abs(float((xy[15] - xy[16]) @ down / length))
            if raised or squat > 0.09 or leg_offset > 0.12:
                return self.invalidate()
            if self.neutral_started is None:
                self.neutral_started = frame_time
            if frame_time - self.neutral_started < 0.32 - 1e-8:
                self.command = Command("acquiring", False)
                return self.command
            self.armed = True
        direction = 0
        if raised:
            lateral = (xy[raised[0]] - shoulder) @ right
            if abs(lateral) >= 0.26 * length:
                direction = 1 if lateral < 0 else -1
        if direction != self.turn:
            self.turn = direction
            self.turn_start = now
        if self.amount > 0.09 or direction:
            self.side = self.alternations = 0
            self.last_raise = -math.inf
        if self.amount > 0.09:
            self.command = Command("squat", True, squat=self.amount)
        elif direction and now - self.turn_start >= 0.095:
            self.command = Command("left" if direction > 0 else "right", True, wz=0.45 * direction)
        else:
            difference = float((xy[15] - xy[16]) @ down / length)
            new_side = int(np.sign(difference)) if abs(difference) > 0.16 else 0
            if now - self.last_raise > 0.52:
                self.alternations = self.side = 0
            if new_side and new_side != self.side and now - self.last_raise >= 0.14 and not direction:
                self.alternations += int(self.side != 0)
                self.side, self.last_raise = new_side, now
            self.command = (
                Command("step", True, vx=0.13) if self.alternations >= 2 else Command("stand", True)
            )
        return self.command


def synthetic_pose(t, stage, rng, wobble):
    """A 2-D articulated projection, with jitter and a common camera transform."""
    p = np.zeros((17, 3))
    p[:, 2] = 0.96
    for j, sign in enumerate((1, -1)):
        p[5 + j, :2] = (sign * 0.34, -1)
        p[7 + j, :2] = (sign * 0.44, -0.5)
        p[9 + j, :2] = (sign * 0.45, -0.05)
        p[11 + j, :2] = (sign * 0.19, 0)
        angle = {"shallow": 0.42, "deep": 0.80}.get(stage, 0.0)
        raise_foot = 0.39 * max(0.0, sign * math.sin(2 * math.pi * 1.62 * t)) if stage == "step" else 0.0
        p[13 + j, :2] = (
            sign * 0.19 + 0.84 * math.sin(angle),
            0.84 * math.cos(angle) - 0.40 * raise_foot,
        )
        p[15 + j, :2] = (sign * 0.19, 1.68 * math.cos(angle) - raise_foot)
    if stage in ("left", "right"):
        arm = 10 if stage == "left" else 9
        p[arm, 1] = -1.62
        p[arm - 2, 1] = -1.24
    p[:5, :2] = (0, -1.32)
    roll = 0.18 * math.sin(6.4 * t) if wobble else 0.0
    size = 103.0 + (14.0 * math.sin(4.3 * t) if wobble else 0.0)
    rot = np.array([[math.cos(roll), math.sin(roll)], [-math.sin(roll), math.cos(roll)]])
    p[:, :2] = (p[:, :2] @ rot) * size
    p[:, :2] += [
        323 + (38 * math.cos(5 * t) if wobble else 0),
        230 + (47 * math.sin(7 * t) if wobble else 0),
    ]
    p[:, :2] += rng.normal(0, 1.25, size=(17, 2))
    if stage == "occluded":
        p[13:17, 2] = 0.07
    return None if stage == "missing" else p


class GestureRobot:
    def __init__(self, gains, seed):
        from mini2_go1 import initialize, simulation

        self.sim = simulation(())
        initialize(self.sim, seed)
        self.gains = gains
        self.amount = 0.0
        self.body = self.sim.model.body("trunk").id
        self.dt = self.sim.spec["control_dt"]

    def step(self, command):
        sim = self.sim
        rotation = sim.data.xmat[self.body].reshape(3, 3)
        vx = float((rotation.T @ sim.data.qvel[:3])[0])
        self.amount += float(np.clip(command.squat - self.amount, -0.031, 0.031))
        body, offset = self.gains.command(command.vx, command.wz, vx)
        action = sim.policy.action(sim.observe(body))
        if command.vx or command.wz:
            action[1::3] += offset
        if self.amount > 0.01:
            # Rate-limited symmetric standing pose; the robot moves through contact dynamics.
            pose = np.tile([0.0, 0.42 * self.amount, -0.84 * self.amount], 4)
            weight = min(1.0, self.amount / 0.10)
            action = weight * pose + (1 - weight) * action
        sim.step(command=body, action=np.clip(action, -1.0, 1.0))
        rot = sim.data.xmat[self.body].reshape(3, 3)
        if np.any(sim.data.warning.number) or not np.isfinite(sim.data.qvel).all():
            raise FloatingPointError("Invalid MuJoCo state")
        return {
            "x": float(sim.data.qpos[0]),
            "y": float(sim.data.qpos[1]),
            "height": float(sim.data.qpos[2]),
            "yaw": math.atan2(rot[1, 0], rot[0, 0]),
            "speed": float(np.linalg.norm(sim.data.qvel[:2])),
            "fallen": bool(sim.hard_floor or rot[2, 2] < 0.65 or sim.data.qpos[2] < 0.15),
        }


PROFILES = {
    "height": (("stand", 1.1), ("shallow", 1.6), ("deep", 1.8), ("stand", 1.6)),
    "steps": (("stand", 0.8), ("step", 3.0), ("stand", 2.0)),
    "turns": (("stand", 0.8), ("left", 1.3), ("stand", 0.9), ("right", 1.3), ("stand", 1.0)),
    "stationary_person": (("stand", 4.2),),
    **{
        name: (("stand", 0.6), ("step", 2.7), (name, 1.7), ("stand", 0.8))
        for name in ("occluded", "missing", "stale", "disconnect", "emergency")
    },
}


def evaluate(profile, rows):
    by_part = [[row for row in rows if row["stage_index"] == i] for i in range(len(PROFILES[profile]))]
    checks = {"upright": not any(r["fallen"] for r in rows)}
    metrics = {}
    if profile == "height":
        heights = [float(np.mean([r["height"] for r in part[-20:]])) for part in by_part]
        metrics["heights_m"] = heights
        checks.update(
            shallow_lower=heights[0] - heights[1] > 0.015,
            deep_lower=heights[1] - heights[2] > 0.015,
            upright_after=abs(heights[3] - heights[0]) < 0.025,
            stable_hold=max(np.ptp([r["height"] for r in p[-20:]]) for p in by_part[1:3]) < 0.010,
        )
    elif profile == "turns":
        turns = [part[-1]["yaw"] - part[0]["yaw"] for part in by_part[1::2]]
        metrics["turn_radians"] = turns
        checks.update(
            left=turns[0] > 0.22,
            right=turns[1] < -0.22,
            stopped=all(abs(r["wz"]) == 0 for r in rows[-20:]),
        )
    elif profile == "stationary_person":
        checks["no_false_move"] = all(r["label"] in ("stand", "acquiring") for r in rows)
        checks["tracked_neutral"] = all(r["label"] == "stand" for r in rows[-50:])
    else:
        motion = by_part[1]
        stop = by_part[2]
        advance = motion[-1]["x"] - motion[0]["x"]
        authorized = [r for r in motion if r["vx"] > 0]
        stopping = next((r for r in stop if r["vx"] == 0 and r["wz"] == 0), None)
        latency = stopping["time"] - stop[0]["time"] if stopping else None
        drift = max(math.hypot(r["x"] - stop[-40]["x"], r["y"] - stop[-40]["y"]) for r in stop[-40:])
        metrics.update(
            advance_m=advance,
            latency_s=latency,
            hold_drift_m=drift,
            start_latency_s=authorized[0]["time"] - motion[0]["time"] if authorized else None,
        )
        deadline = 0.60 if profile == "steps" else 0.18 if profile == "stale" else 0.05
        checks.update(
            advanced=advance >= 0.15 and bool(authorized),
            stopped=latency is not None and latency <= deadline + 1e-6,
            held=drift <= 0.04 and all(r["vx"] == 0 and r["wz"] == 0 for r in stop[-40:]),
        )
        if profile != "steps":
            checks["invalid_flag"] = all(not r["valid"] for r in stop[-40:])
            checks["reacquired_neutral"] = all(r["label"] == "stand" for r in by_part[-1][-15:])
    return {**metrics, "checks": {k: bool(v) for k, v in checks.items()}, "passed": all(checks.values())}


def write_trace(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulate(profile, gains, seed, output):
    rng = np.random.default_rng(seed)
    dog = GestureRobot(gains, seed)
    mapper = PoseMapper()
    rows = []
    for index, (stage, seconds) in enumerate(PROFILES[profile]):
        for step in range(round(seconds / dog.dt)):
            t = len(rows) * dog.dt
            if step % 2 == 0 and stage != "stale":
                frame_time = t
                points = synthetic_pose(t, stage, rng, profile == "stationary_person" or seed % 2 == 0)
            command = mapper.update(
                t, frame_time, points, connected=stage != "disconnect", emergency=stage == "emergency"
            )
            state = dog.step(command)
            rows.append(
                {
                    "time": t,
                    "frame_time": frame_time,
                    "stage_index": index,
                    "source": stage,
                    "label": command.label,
                    "valid": command.valid,
                    "vx": command.vx,
                    "wz": command.wz,
                    "squat": command.squat,
                    **state,
                }
            )
    trace = output / f"{profile}_{seed}.csv"
    write_trace(trace, rows)
    return {"profile": profile, "seed": seed, "trace": trace.name, **evaluate(profile, rows)}


def inspect_video(source, weights, output):
    """CPU-only inference on a local clip; no physical robot command path."""
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    mapper = PoseMapper()
    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not capture.isOpened() or fps <= 0:
        raise ValueError("Unreadable video or invalid timebase")
    stride = max(1, round(fps / 10))
    rows = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            result = model.predict(frame, device="cpu", imgsz=416, verbose=False)[0]
            poses = result.keypoints.data.cpu().numpy() if result.keypoints is not None else []
            points = poses[0] if len(poses) == 1 else None
            t = index / fps
            command = mapper.update(t, t, points)
            rows.append(
                {
                    "time": t,
                    "poses": len(poses),
                    "label": command.label,
                    "valid": command.valid,
                    "vx": command.vx,
                    "wz": command.wz,
                    "squat": command.squat,
                }
            )
        index += 1
    capture.release()
    if not rows:
        raise ValueError("No decoded frames")
    write_trace(output / "clip.csv", rows)
    return {
        "source": source.name,
        "weight": weights.name,
        "fps": fps,
        "decoded": index,
        "analyzed": len(rows),
        "output_counts": dict(Counter(r["label"] for r in rows)),
        "scope": "Unlabelled offline pose inference. No recognition accuracy is inferred.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=Path("runs/mini2_go1_20261212/fit.json"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if bool(args.video) != bool(args.weights):
        parser.error("Supply both --video and --weights")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.video:
        report = inspect_video(args.video, args.weights, args.output)
    else:
        from mini2_go1 import Gains

        gains = Gains(**json.loads(args.fit.read_text(encoding="utf-8"))["winner"]["parameters"])
        runs = [
            simulate(name, gains, seed, args.output)
            for name in PROFILES
            for seed in (72013, 72028, 72039)
        ]
        report = {
            "source": "Synthetic COCO-17 trajectories at 25 Hz, MuJoCo Go1 at 50 Hz",
            "passed": sum(r["passed"] for r in runs),
            "total": len(runs),
            "profiles": {
                name: sum(r["passed"] for r in runs if r["profile"] == name) for name in PROFILES
            },
            "episodes": runs,
        }
    (args.output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in report.items() if k != "episodes"}, ensure_ascii=False), flush=True
    )


if __name__ == "__main__":
    main()
