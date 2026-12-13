"""Unitree Go1 velocity tracking with a frozen, pretrained joint controller."""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from vendor.weeble.eval.sim import Policy, Simulator

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor" / "weeble"
POLICY = VENDOR / "policies" / "go1-walk-s0.json"
RESIDUAL_LIMIT = np.array([0.18, 0.12, 0.25], dtype=np.float32)
COMMAND_LIMIT = np.array([0.55, 0.35, 0.95], dtype=np.float32)
ERROR_SCALE = np.array([0.24, 0.18, 0.55], dtype=np.float32)
PROFILES = ("approach", "turn", "sidestep", "reverse")


@dataclass(frozen=True)
class Trial:
    profile: str
    friction: float
    payload_kg: float
    initial_yaw: float
    # Each segment holds a body-frame vx, vy, yaw rate for a duration.
    segments: tuple[tuple[float, tuple[float, float, float]], ...]


def sample_trial(rng, profile=None, friction=None, payload=None):
    profile = profile or str(rng.choice(PROFILES))
    forward = rng.uniform(0.16, 0.39)
    lateral = rng.uniform(0.10, 0.22) * rng.choice([-1, 1])
    turn = rng.uniform(0.34, 0.76) * rng.choice([-1, 1])
    commands = {
        "approach": ((forward, 0, 0), (0.45 * forward, 0, 0)),
        "turn": ((0, 0, turn), (0.55 * forward, 0, -0.7 * turn)),
        "sidestep": ((0, lateral, 0), (0.55 * forward, -0.65 * lateral, 0)),
        "reverse": ((-0.65 * forward, 0, 0), (0.65 * forward, 0, turn * 0.4)),
    }[profile]
    stop = (0.0, 0.0, 0.0)
    return Trial(
        profile=profile,
        friction=float(rng.uniform(0.48, 1.12) if friction is None else friction),
        payload_kg=float(rng.uniform(0.0, 1.2) if payload is None else payload),
        initial_yaw=float(rng.uniform(-np.pi, np.pi)),
        segments=(
            (float(rng.uniform(1.40, 1.90)), commands[0]),
            (float(rng.uniform(1.02, 1.28)), stop),
            (float(rng.uniform(1.35, 1.75)), commands[1]),
            (float(rng.uniform(1.04, 1.32)), stop),
        ),
    )


def make_panel(split):
    if split == "validation":
        rng = np.random.default_rng(8911)
        conditions = ((0.58, 0.0), (0.74, 0.6), (0.96, 1.0))
    elif split == "test":
        rng = np.random.default_rng(9029)
        conditions = ((0.47, 0.0), (0.66, 0.4), (0.85, 0.85), (1.10, 1.2))
    else:
        raise ValueError(f"Unknown panel {split!r}")
    return [
        sample_trial(rng, profile, friction, payload)
        for profile in PROFILES
        for friction, payload in conditions
        for _ in range(2)
    ]


class InspectionEnv(gym.Env):
    """Learn velocity corrections, using the same joint policy in each trial."""

    def __init__(self, stop_weight=1.0):
        super().__init__()
        self.sim = Simulator(Policy.load(POLICY), root=VENDOR)
        self.dt = float(self.sim.spec["control_dt"])
        self.stop_weight = float(stop_weight)
        self.floor = self.sim.model.geom("floor").id
        self.trunk = self.sim.model.body("trunk").id
        self.feet = {self.sim.model.geom(name).id for name in ("FR", "FL", "RR", "RL")}
        self.trunk_mass = float(self.sim.model.body_mass[self.trunk])
        self.trunk_inertia = self.sim.model.body_inertia[self.trunk].copy()
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        observation_size = self.sim.observe().size + self.previous_action.size
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(observation_size,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        trial = options["trial"] if options and "trial" in options else sample_trial(self.np_random)
        model = self.sim.model
        model.geom_friction[self.floor, 0] = trial.friction
        payload_ratio = 1.0 + trial.payload_kg / self.trunk_mass
        # Added mass at the trunk center approximates a compact attached load.
        model.body_mass[self.trunk] = self.trunk_mass + trial.payload_kg
        model.body_inertia[self.trunk] = self.trunk_inertia * payload_ratio
        mujoco.mj_setConst(model, self.sim.data)
        qpos = np.array(self.sim.spec["default_qpos"], dtype=float)
        qpos[3:7] = (np.cos(trial.initial_yaw / 2), 0, 0, np.sin(trial.initial_yaw / 2))
        self.trial = trial
        self.durations = [round(duration / self.dt) for duration, _ in trial.segments]
        self.commands = np.asarray([cmd for _, cmd in trial.segments], dtype=np.float32)
        self.segment = 0
        self.segment_step = 0
        self.previous_action.fill(0.0)
        self.sim.reset(qpos=qpos, command=self.commands[0])
        for _ in range(15):
            self.sim.step(command=(0.0, 0.0, 0.0))
        return self._observation(), {}

    def _observation(self):
        return np.concatenate((self.sim.observe(self.commands[self.segment]), self.previous_action))

    def _floor_collision(self):
        for contact in self.sim.data.contact:
            if contact.geom1 == self.floor and contact.geom2 not in self.feet:
                return True
            if contact.geom2 == self.floor and contact.geom1 not in self.feet:
                return True
        return False

    def step(self, action):
        segment = self.segment
        target = self.commands[segment]
        stopping = not np.any(target)
        correction = np.clip(action, -1.0, 1.0)
        scale = 0.60 if stopping else 1.0
        command = np.clip(target + scale * RESIDUAL_LIMIT * correction, -COMMAND_LIMIT, COMMAND_LIMIT)
        self.sim.step(command=command)
        data = self.sim.data
        rotation = data.xmat[self.trunk].reshape(3, 3)
        velocity = (rotation.T @ data.qvel[:3])[:2]
        yaw_rate = float(data.qvel[5])
        up = float(np.clip(rotation[2, 2], -1.0, 1.0))
        contact = self._floor_collision()
        finite = np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        failed = bool(contact or not finite or np.any(data.warning.number) or data.qpos[2] < 0.15 or up < 0.65)
        measured = np.array([*velocity, yaw_rate])
        error = (target - measured) / ERROR_SCALE
        weight = self.stop_weight if stopping else 1.0
        tracking = np.exp(-weight * float(error @ error)) if finite else 0.0
        regularization = 0.03 * float(correction @ correction)
        change = correction - self.previous_action
        reward = tracking - regularization - 0.02 * float(change @ change) - 0.10 * (1.0 - up)
        self.previous_action[:] = correction
        self.segment_step += 1
        end_segment = self.segment_step >= self.durations[segment]
        finished = end_segment and segment == len(self.commands) - 1
        info = {
            "segment": segment,
            "end_segment": end_segment,
            "stopping": stopping,
            "target": target,
            "measured": measured,
            "xy": data.qpos[:2].copy(),
            "tilt_deg": float(np.degrees(np.arccos(up))),
            "floor_collision": contact,
        }
        if end_segment and not finished:
            self.segment += 1
            self.segment_step = 0
        if failed:
            return np.zeros(self.observation_space.shape, dtype=np.float32), -8.0, True, False, info
        return self._observation(), float(reward), False, finished, info
