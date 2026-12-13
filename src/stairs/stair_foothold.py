"""Stair ascent with sequential footholds and support-centered body targets."""

from dataclasses import dataclass

import numpy as np

from course_scene import FOOT_NAMES, FOOT_RADIUS
from joint_env import JointCourseEnv
from joint_policy import ACTION_LIMIT


def leg_ik(point, lateral, thigh, calf):
    """Solve normalized Go1 leg geometry in the hip frame, in joint radians."""
    x, y, z = point
    sagittal_z = -np.sqrt(max(1e-8, y*y + z*z - lateral*lateral))
    abduction = (np.arctan2(z, y) - np.arctan2(sagittal_z, lateral) + np.pi) % (2*np.pi) - np.pi
    distance2 = x*x + sagittal_z*sagittal_z
    knee = -np.arccos(np.clip((distance2 - thigh*thigh - calf*calf) / (2*thigh*calf), -0.995, 0.995))
    hip = np.arctan2(-x, -sagittal_z) - np.arctan2(calf*np.sin(knee), thigh + calf*np.cos(knee))
    return np.array([abduction, hip, knee])


def leg_forward(angles, lateral, thigh, calf):
    abduction, hip, knee = angles
    sagittal_z = -thigh*np.cos(hip) - calf*np.cos(hip+knee)
    return np.array([
        -thigh*np.sin(hip) - calf*np.sin(hip+knee),
        lateral*np.cos(abduction) - sagittal_z*np.sin(abduction),
        lateral*np.sin(abduction) + sagittal_z*np.cos(abduction),
    ])


def smoothstep(progress):
    t = np.clip(progress, 0.0, 1.0)
    return t*t*(3.0 - 2.0*t)


def swing_point(start, target, t, clearance):
    """Lift before moving forward, then lower at the completed foothold."""
    high = max(start[2], target[2]) + clearance
    xy = start[:2] + smoothstep((t - 0.28) / 0.48) * (target[:2] - start[:2])
    if t < 0.28:
        z = start[2] + smoothstep(t / 0.28) * (high - start[2])
    else:
        z = high + smoothstep((t - 0.76) / 0.24) * (target[2] - high)
    return np.array([*xy, z])


@dataclass(frozen=True)
class FootholdSettings:
    stride: float = 0.158
    swing_ticks: int = 15
    settle_ticks: int = 6
    body_clearance: float = 0.258
    support_shift: float = 0.57
    clearance: float = 0.052


class StairCrawl:
    order = (0, 3, 1, 2)

    def __init__(self, env, settings):
        self.env = env
        self.settings = settings
        self.model = env.sim.model
        self.anchors = env.sim.data.geom_xpos[env.sim.feet_ids].copy()
        self.hip_origins = np.array([self.model.body(f"{name}_hip").pos for name in FOOT_NAMES])
        self.lateral = np.array([self.model.body(f"{name}_thigh").pos[1] for name in FOOT_NAMES])
        self.thigh = abs(float(self.model.body("FR_calf").pos[2]))
        self.calf = abs(float(self.model.site("FR").pos[2]))
        self.nominal_x = self.hip_origins[:, 0]
        # Use the settled width; the four final footholds fit within the upper tread.
        y = np.clip(0.5 * (self.anchors[:, 1].max() - self.anchors[:, 1].min()), 0.105, 0.158)
        self.goals = np.column_stack((1.05 + self.nominal_x, np.sign(self.lateral) * y))
        self.ledges = 1.05 - np.array(env.layout.stair_halves)
        self.pose = env.sim.data.qpos[:3].copy()
        self.pitch = 0.0
        self.leg = None
        self.finished = False
        self.cycle_start = 0
        self.counter = 0

    def _select(self, step):
        remaining = self.goals[:, 0] - self.anchors[:, 0]
        available = [leg for leg in self.order if remaining[leg] > 0.013]
        if not available:
            self.finished = True
            return
        progress = self.anchors[:, 0] - self.nominal_x
        self.leg = min(available, key=lambda leg: progress[leg])
        start = self.env.sim.data.geom_xpos[self.env.sim.feet_ids[self.leg]].copy()
        maximum = self.goals[self.leg, 0]
        target_x = min(maximum, start[0] + self.settings.stride)
        ahead = self.ledges[(self.ledges > start[0] + 0.003) & (self.ledges < target_x + 0.047)]
        if ahead.size:
            first = float(ahead.min())
            later = self.ledges[self.ledges > first + 0.002]
            target_x = max(target_x, first + 0.040)
            if later.size:
                target_x = min(target_x, float(later.min()) - 0.030)
        target_x = min(maximum, target_x)
        xy = np.array([target_x, self.goals[self.leg, 1]])
        height = self.env._surface_height(xy.reshape(1, 2))[0]
        self.start = start
        self.target = np.array([*xy, height + FOOT_RADIUS - 0.002])
        self.cycle_start = step
        self.counter += 1

    def actions(self, step):
        actual_feet = self.env.sim.data.geom_xpos[self.env.sim.feet_ids].copy()
        contact_feet = actual_feet.copy()
        contact_feet[:, 2] = self.env._surface_height(actual_feet[:, :2]) + FOOT_RADIUS - 0.002
        elapsed = step - self.cycle_start
        stride_ticks = 2*self.settings.settle_ticks + self.settings.swing_ticks
        if self.leg is not None and elapsed >= stride_ticks:
            self.anchors[self.leg] = contact_feet[self.leg]
            self.leg = None
        if self.leg is None:
            self._select(step)
            elapsed = 0
        feet = contact_feet.copy()
        descent = self.finished
        if not descent:
            swing = np.clip((elapsed - self.settings.settle_ticks) / self.settings.swing_ticks, 0.0, 1.0)
            feet[self.leg] = swing_point(self.start, self.target, swing, self.settings.clearance)
        center = np.mean(self.anchors, axis=0)
        center[1] = 0.22 * center[1]
        if descent:
            support = contact_feet
        else:
            support = np.delete(contact_feet, self.leg, axis=0)
            center[:2] += self.settings.support_shift * (support[:, :2].mean(axis=0) - center[:2])
        center[2] = support[:, 2].mean() - FOOT_RADIUS + self.settings.body_clearance
        slope = self.anchors[:2, 2].mean() - self.anchors[2:, 2].mean()
        requested_pitch = np.clip(0.65 * np.arctan2(slope, 0.376), -0.19, 0.25)
        self.pitch += 0.25 * (requested_pitch - self.pitch)
        self.pose += 0.24 * (center - self.pose)
        cos, sin = np.cos(self.pitch), np.sin(self.pitch)
        rot = np.array([[cos, 0, -sin], [0, 1, 0], [sin, 0, cos]])
        damping = np.clip(self.env.sim.data.qvel[:3] * np.array([0.080, 0.095, 0.035]), -0.018, 0.018)
        relative = (feet - self.pose + damping) @ rot - self.hip_origins
        targets = np.concatenate([
            leg_ik(point, side, self.thigh, self.calf) for point, side in zip(relative, self.lateral)
        ])
        bounds = self.model.actuator_ctrlrange
        q = np.clip(targets, bounds[:, 0], bounds[:, 1])
        return np.clip((q - self.env.sim.default_pose)/float(self.env.sim.spec["control"]["action_scale"]),
                       -ACTION_LIMIT, ACTION_LIMIT)


class FootholdEnv(JointCourseEnv):
    def __init__(self, *, settings=FootholdSettings(), **kwargs):
        super().__init__(**kwargs)
        self.settings = settings
        self.crawl = None
        self.handoff = None
        self.cached_step = None
        self.cached_anchor = None

    def reset(self, *, seed=None, options=None):
        self.crawl = None
        self.handoff = None
        self.cached_step = None
        self.cached_anchor = None
        obs, info = super().reset(seed=seed, options=options)
        if not self.case.top_start:
            self.crawl = StairCrawl(self, self.settings)
            self.max_steps = 1550
            obs = self._observation()
        return obs, info

    def _observation(self):
        obs = super()._observation()
        if self.crawl is None:
            return obs
        if self.cached_step != self.step_count:
            self.cached_step = self.step_count
            self.cached_anchor = self.crawl.actions(self.step_count) if self.handoff is None else self.cached_anchor
            if self.crawl.finished and self.handoff is None:
                self.handoff = self.step_count
                if len(self.path) > 1:
                    self.path_index = 1
        blend = 0.0 if self.handoff is None else min(1.0, (self.step_count - self.handoff) / 12)
        self.anchor = (1 - blend)*self.cached_anchor + blend*self.anchor
        obs[-24:-12] = self.anchor
        return obs

    def _update_judge(self, xy, yaw, velocity, failed):
        if self.crawl is not None and self.handoff is None:
            self.path_index = 0
        return super()._update_judge(xy, yaw, velocity, failed)


@dataclass(frozen=True)
class SwingSettings:
    reach: float = 0.127
    lift: float = 0.037
    guard: float = 0.68
    gain: float = 0.70
    swing_ticks: int = 11


@dataclass
class AssistedFootstep:
    start: np.ndarray
    target: np.ndarray
    since: int


class SwingFootholdEnv(JointCourseEnv):
    """Retain the walking controller and guide its steps at the rising edges."""

    def __init__(self, *, settings=SwingSettings(), **kwargs):
        super().__init__(**kwargs)
        self.settings = settings
        self.ready = False

    def reset(self, *, seed=None, options=None):
        self.ready = False
        self.assisted = {}
        self.retarget_count = 0
        self.guarded_steps = 0
        self.cached_step = None
        self.cached_anchor = None
        self.turn_hold_since = None
        obs, info = super().reset(seed=seed, options=options)
        model = self.sim.model
        self.hip_origins = np.array([model.body(f"{name}_hip").pos for name in FOOT_NAMES])
        self.lateral = np.array([model.body(f"{name}_thigh").pos[1] for name in FOOT_NAMES])
        self.thigh = abs(float(model.body("FR_calf").pos[2]))
        self.calf = abs(float(model.site("FR").pos[2]))
        self.ledges = 1.05 - np.array(self.layout.stair_halves)
        self.ready = True
        return self._observation(), info

    def _world_nominal(self, pose):
        data = self.sim.data
        rotation = data.xmat[self.trunk].reshape(3, 3)
        local = np.array([leg_forward(q, s, self.thigh, self.calf) for q, s in zip(pose, self.lateral)])
        return (local + self.hip_origins) @ rotation.T + data.qpos[:3]

    def _foot_to_joints(self, leg, world):
        data = self.sim.data
        rotation = data.xmat[self.trunk].reshape(3, 3)
        local = (world - data.qpos[:3]) @ rotation - self.hip_origins[leg]
        return leg_ik(local, self.lateral[leg], self.thigh, self.calf)

    def _make_target(self, leg, foot, proposal, floor, back_lag):
        forward = self.ledges[(self.ledges > foot[0] + 0.016) & (self.ledges < foot[0] + self.settings.reach)]
        if forward.size:
            x = float(forward[0]) + 0.046
        elif leg >= 2 and back_lag and foot[0] < self.ledges[-1]:
            x = foot[0] + 0.132
        else:
            return None
        y = float(np.clip(proposal[1], -0.21, 0.21))
        target_xy = np.array([x, y])
        new_height = self._surface_height(target_xy[None, :])[0]
        if new_height <= floor and not (leg >= 2 and back_lag):
            return None
        return np.array([x, y, new_height + FOOT_RADIUS])

    def _retarget(self, original):
        factor = float(self.sim.spec["control"]["action_scale"])
        pose = (self.sim.default_pose + factor*original).reshape(4, 3)
        feet = self.sim.data.geom_xpos[self.sim.feet_ids].copy()
        proposals = self._world_nominal(pose)
        floor = self._surface_height(feet[:, :2])
        slope = float(self.sim.data.xmat[self.trunk, 6])
        back_lag = float(floor[:2].max() - floor[2:].min()) >= 1.35*self.layout.riser and slope > 0.20
        swing = (proposals[:, 0] - feet[:, 0] > 0.012) & (proposals[:, 2] - feet[:, 2] > -0.004)
        for foot in range(4):
            landing_h = self._surface_height(proposals[foot, :2][None, :])[0]
            if foot < 2 and back_lag and landing_h > floor[foot] + 0.01:
                self.assisted.pop(foot, None)
                guard = feet[foot].copy()
                guard[2] = floor[foot] + FOOT_RADIUS - 0.004
                pose[foot] += self.settings.guard * (self._foot_to_joints(foot, guard) - pose[foot])
                self.guarded_steps += 1
                continue
            active = self.assisted.get(foot)
            if active is not None and self.step_count - active.since >= self.settings.swing_ticks:
                del self.assisted[foot]
                continue
            if active is None and swing[foot]:
                target = self._make_target(foot, feet[foot], proposals[foot], floor[foot], back_lag)
                if target is not None:
                    active = AssistedFootstep(feet[foot], target, self.step_count)
                    self.assisted[foot] = active
                    self.retarget_count += 1
            if active is not None:
                phase = (self.step_count-active.since+1)/self.settings.swing_ticks
                point = swing_point(active.start, active.target, phase, self.settings.lift)
                pose[foot] += self.settings.gain * (self._foot_to_joints(foot, point) - pose[foot])
        limits = self.sim.model.actuator_ctrlrange
        q = np.clip(pose.ravel(), limits[:, 0], limits[:, 1])
        return np.clip((q-self.sim.default_pose)/factor, -ACTION_LIMIT, ACTION_LIMIT)

    def _observation(self):
        obs = super()._observation()
        if not self.ready or self.path_index or self.sim.data.qpos[0] > 1.12:
            self.assisted.clear()
            return obs
        if self.cached_step != self.step_count:
            self.cached_step = self.step_count
            self.cached_anchor = self._retarget(self.anchor)
        self.anchor = self.cached_anchor
        obs[-24:-12] = self.anchor
        return obs

    def _update_judge(self, xy, yaw, velocity, failed):
        if self.ready and self.path_index and self.turn_hold_since != -1:
            if self.turn_hold_since is None:
                self.turn_hold_since = self.step_count
            if len(self.judge.top_feet) < 4 and self.step_count - self.turn_hold_since < 28:
                self.path_index = 0
            else:
                self.turn_hold_since = -1
        return super()._update_judge(xy, yaw, velocity, failed)

    def step(self, action):
        obs, reward, terminal, truncated, info = super().step(action)
        info["retargeted_swings"] = self.retarget_count
        info["front_guard_steps"] = self.guarded_steps
        return obs, reward, terminal, truncated, info
