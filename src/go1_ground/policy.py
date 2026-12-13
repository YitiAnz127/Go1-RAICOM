"""Reactive depth navigation. No scene IDs, map geometry, world pose or future motion are inputs."""

from pathlib import Path
import math
import json
from dataclasses import dataclass, asdict
import numpy as np

from .avoidance import LocalAvoidance

SECTORS = np.radians([34, 17, 0, -17, -34])
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "runs/unified_depth_gpu_20261212/vision.onnx"


def project(depth, valid, roll, pitch):
    """Backproject valid optical-depth samples into a heading-aligned local frame."""
    h, w = depth.shape
    u = (2 * (np.arange(w) + 0.5) / w - 1) * np.tan(np.deg2rad(87 / 2))
    v = (1 - 2 * (np.arange(h) + 0.5) / h) * np.tan(np.deg2rad(58 / 2))
    u, v = np.meshgrid(u, v)
    angle = np.deg2rad(20)
    d = depth[valid]
    v = v[valid]
    u = u[valid]
    bx = 0.25228 + d * (np.cos(angle) + v * np.sin(angle))
    by = -0.00050 - d * u
    bz = 0.07410 + d * (-np.sin(angle) + v * np.cos(angle))
    sr, cr, sp, cp = np.sin(roll), np.cos(roll), np.sin(pitch), np.cos(pitch)
    py = cr * by - sr * bz
    pz = sr * by + cr * bz
    # Nominal settled trunk height. No world terrain height is supplied by the simulator.
    return np.column_stack((cp * bx + sp * pz, py, 0.32 - sp * bx + cp * pz))


@dataclass(frozen=True)
class CommandSettings:
    person_threshold: float = 0.34
    lift_factor: float = 1.0
    traversal_speed: float = 0.32
    cruise_speed: float = 0.39

    def __post_init__(self):
        limits = ((0.22, 0.46), (0.72, 1.28), (0.24, 0.36), (0.32, 0.43))
        for (key, value), (low, high) in zip(asdict(self).items(), limits):
            if not low <= value <= high:
                raise ValueError(f"{key} must be within [{low}, {high}]")

    @classmethod
    def for_model(cls, path):
        sidecar = Path(path).with_suffix(".controller.json")
        if sidecar.is_file():
            return cls(**json.loads(sidecar.read_text(encoding="utf-8"))["settings"])
        return cls()


class Controller:
    def __init__(self, model_path=None, mode="learned", settings=None):
        if mode not in ("learned", "baseline", "blind"):
            raise ValueError(mode)
        self.settings = settings or (
            CommandSettings.for_model(model_path or DEFAULT_MODEL)
            if mode == "learned"
            else CommandSettings()
        )
        self.mode = mode
        self.session = None
        if mode == "learned":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(model_path or DEFAULT_MODEL), opts, providers=["CPUExecutionProvider"]
            )
        self.avoidance = LocalAvoidance()
        self.person_until = -1.0
        self.lift_until = -1.0
        self.lift_value = 0.0
        self.approach_side = 0
        self.side_until = -1.0
        self.last_reason = ""

    def act(self, obs):
        d = np.asarray(obs["depth"], np.float32)
        valid = np.asarray(obs["valid"], bool) & (d > 0) & np.isfinite(d)
        t = obs["t"]
        if self.mode == "blind" or valid.mean() < 0.12 or valid[-4:, 6:18].mean() < 0.18:
            self.last_reason = "missing_depth"
            return (0.0, 0.0, 0.0)
        points = project(d, valid, obs["roll"], obs["pitch"])
        x, y, z = points.T
        angle = math.atan2(math.sin(obs["bearing"]), math.cos(obs["bearing"]))
        free = np.ones(5)
        lift = np.zeros(5)
        drop = np.zeros(5)
        person = np.zeros(5)
        if self.session:
            free, lift, drop, person = self.session.run(
                None,
                {
                    "depth": np.where(valid, d, 0)[None].astype(np.float32),
                    "angles": np.array([[obs["roll"], obs["pitch"]]], np.float32),
                },
            )[0][0]
        close = (x > 0.26) & (x < 1.20) & (abs(y) < 0.25)
        below = (z < -0.105) & close
        if below.sum() >= 3 or (drop[2] > 0.53 and np.any((z < -0.07) & close)):
            self.last_reason = "downward_edge"
            return (0.0, 0.0, 0.0)
        crossing = (x > 0.28) & (x < 1.60) & (abs(y) < 0.55) & (z > 0.16)
        if max(person[1:4]) > self.settings.person_threshold and np.any(crossing):
            self.person_until = t + 0.65
        if t < self.person_until:
            self.last_reason = "crossing_person"
            return (0.0, 0.0, 0.0)
        # Pick a local heading with clearance for trunk and feet. Elevated vertical
        # returns include chair tops and table legs; negative returns mark sidewalk edges.
        tall = (z > 0.235 + 0.025 * np.minimum(x, 2.0)) & (z < 1.35)
        drop_points = z < -0.105
        geometric = np.zeros(len(SECTORS))
        for i, a in enumerate(SECTORS):
            along = x * np.cos(a) + y * np.sin(a)
            lateral = -x * np.sin(a) + y * np.cos(a)
            hits = (along > 0.10) & (along < 1.56) & (abs(lateral) < 0.34) & (tall | drop_points)
            if hits.any():
                geometric[i] = np.clip((1.58 - along[hits].min()) / 1.25, 0, 1.15)
        combined = np.maximum(geometric, 0.83 * (1 - free))
        desired = float(np.clip(angle, -0.84, 0.84))
        if combined[2] > 0.13:
            cost = 2.7 * combined + 0.56 * abs(SECTORS - desired)
            if self.approach_side and t < self.side_until:
                cost += 0.25 * (self.approach_side * SECTORS < -0.01)
            i = int(np.argmin(cost))
            target = float(SECTORS[i])
            if abs(target) > 0.15:
                self.approach_side = int(np.sign(target))
                self.side_until = t + 0.9
        else:
            target = desired
        low_feature = close & (z > 0.030) & (z < 0.16)
        if self.mode == "learned" and lift[2] > 0.12 and low_feature.any():
            self.lift_value = float(
                self.settings.lift_factor * np.clip(0.012 + 0.022 * lift[2], 0.014, 0.032)
            )
            self.lift_until = t + 1.1
        elif self.mode == "baseline" and low_feature.sum() >= 2:
            self.lift_value = 0.036
            self.lift_until = t + 0.9
        gait_lift = self.lift_value if t < self.lift_until else 0.0
        front = (x < 0.60) & (abs(y) < 0.22) & tall
        velocity = min(self.settings.cruise_speed, max(0.12, 0.75 * obs["distance"])) * max(
            0.35, 1 - 0.7 * abs(target)
        )
        if combined[2] > 0.22:
            velocity *= 0.79
        if front.any():
            velocity = 0.0
            if abs(target) < 0.20:
                target = 0.60 * (self.approach_side or 1)
        if gait_lift:
            velocity = min(velocity, self.settings.traversal_speed)
        self.last_reason = (
            "cross_raised_surface" if gait_lift else ("avoid" if combined[2] > 0.13 else "walk")
        )
        return self.avoidance.apply(
            obs,
            points,
            (float(velocity), float(np.clip(1.45 * target, -0.77, 0.77)), float(gait_lift)),
        )
