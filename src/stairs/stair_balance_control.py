"""Contact-aware ascent shared by the coupled arena and the isolated stair rig.

Only the kinematics of an estimated, registered staircase and a nominal Go1
support model enter the inverse-dynamics controller. A limited geometric
feedback term keeps the stance legs near their kinematically reachable poses.
"""
from dataclasses import dataclass, replace

import numpy as np

from course_scene import FOOT_RADIUS
from stair_support import SupportController, leg_ik


@dataclass(frozen=True)
class Balance:
    stance_gain: float = .11
    stance_y: float = .14
    stance_limit: float = .16
    stance_damping: float = 0.
    stance_pressure: float = 0.
    ground_follow: float = .90
    min_swing_reach: float = .12
    reach_gain: float = .7
    shift_lead: float = 0.
    extra_support: int = 0
    hip_trim: float = .12
    turn_center: float = 0.
    turn_lookahead: float = .12
    turn_dx: float = -.01
    turn_dy: float = -.03
    turn_side_gain: float = 0.
    toe_advance: float = 0.
    toe_bend: float = .21
    toe_lookahead: float = .012
    extra_lookahead: float = .01
    front_gain: float = 1.
    toe_window: float = .045
    toe_begin: float = .004
    toe_end: float = .067
    guard_angle: float = .52


class BalancedSupport(SupportController):
    """Quasi-static sequential foot transfer with measured posture feedback."""

    def __init__(self, env, params):
        super().__init__(env, params)
        self.base = params
        self.final_pose[:, :2] += env.bias[:2]
        self.final_pose[:, 1] = np.sign(self.offsets) * env.option.stance_y + env.bias[1]
        self.tip_x += env.bias[0]

    def select_foot(self):
        self.p = self.base
        super().select_foot()
        if self.handoff:
            return
        cfg = self.env.option
        leg = self.leg
        self.delay = 0
        self.end[1] = np.clip(self.end[1], self.start[1] - cfg.lateral_limit_m,
                              self.start[1] + cfg.lateral_limit_m)
        # Keep the sole inside the estimated tread after registration error.
        between = (self.tip_x > self.start[0] + .01) & (self.tip_x < self.end[0] + .024)
        if between.any():
            edge = np.flatnonzero(between)[0]
            center = self.tip_x[edge] + cfg.left_margin
            if edge + 1 < len(self.tip_x):
                center = min(center, self.tip_x[edge + 1] - cfg.right_margin)
            self.end[0] += cfg.retarget * (center - self.end[0])
        self.end[2] = self.env._surface_height(self.end[None, :2])[0] + FOOT_RADIUS - .001 + cfg.grip_bias
        # Reduce the swing peak if an uphill foothold would put a knee near
        # full flexion. Retain vertical clearance at each leading edge.
        if cfg.min_swing_reach:
            d = self.sim.data
            hip_z = d.qpos[2] + self.origins[leg] @ d.xmat[self.env.trunk, 6:]
            free = hip_z - max(self.start[2], self.end[2]) - cfg.min_swing_reach
            self.p = replace(self.base, clearance=float(np.clip(free, .032, self.base.clearance)))
        surface = self.env._surface_height(self.stance[:, :2]) + FOOT_RADIUS
        for amount in ((cfg.ground, cfg.ground_follow) if self.n_moves <= 2 else (cfg.ground_follow,)):
            # Keep an airborne stance foot from becoming a persistent floating anchor.
            gap = np.clip(self.stance[:, 2] - surface, 0., .055)
            gap[leg] = 0.
            self.stance[:, 2] -= amount * gap

    def body_reference(self, center, anchors, pitch):
        cfg = self.env.option
        if cfg.shift_lead:
            t = min(1., self.t / max(1., self.p.shift_ticks - 1))
            support = np.delete(self.stance[:, :2], self.leg, axis=0).mean(axis=0)
            center[:2] += cfg.shift_lead * (support - center[:2]) * (1. - t)
        center[0] += cfg.shift_bias
        target = super().body_reference(center, anchors, pitch)
        if cfg.reach_gain:
            # Limit the trunk-height request by the most extended support leg.
            hip = self.origins @ target.T + center
            horizontal2 = np.sum((hip[:, :2] - anchors[:, :2]) ** 2, axis=1)
            reach_z = np.sqrt(np.maximum(.07, .369**2 + .08**2 - horizontal2))
            center[2] -= cfg.reach_gain * max(0., np.max(hip[:, 2] - anchors[:, 2] - reach_z))
        self.target_center = center
        self.target_rotation = target
        return target

    def action(self):
        if self.leg is None:
            self.select_foot()
        if self.handoff:
            return None
        leg, s = self.leg, self.sim
        p, cfg = self.p, self.env.option
        if self.t == p.shift_ticks and self.delay < cfg.extra_support:
            if np.any(np.delete(s.contact_levels, leg) < 0):
                self.t -= 1
                self.delay += 1
        tick = self.t
        action = super().action()
        q = action.reshape(4, 3)
        x = (self.stance - self.target_center) @ self.target_rotation - self.origins
        measured = s.data.qpos[7:].reshape(4, 3)
        scale = float(s.spec["control"]["action_scale"])
        for j in range(4):
            if j == leg and tick >= p.shift_ticks:
                continue
            if cfg.stance_pressure:
                push = np.clip((self.feet[j, 2] - self.stance[j, 2]) * cfg.stance_pressure, -6., 15.)
                q[j] -= self.jac[j, 2, 6 + j * 3:9 + j * 3] * push / (self.kp[j * 3] * scale)
            target = leg_ik(x[j], self.offsets[j], self.thigh, self.calf)
            correction = cfg.stance_gain * (target - measured[j])
            if cfg.stance_damping:
                correction -= cfg.stance_damping * s.data.qvel[6 + 3 * j:9 + 3 * j]
            q[j] += np.clip(correction, -cfg.stance_limit, cfg.stance_limit) / scale
        # Keep lateral hip abduction within a useful range for the next foothold.
        if cfg.hip_trim:
            for j in range(4):
                if j == leg and tick >= p.shift_ticks:
                    continue
                hip = measured[j, 0]
                q[j, 0] -= cfg.hip_trim * np.clip((abs(hip) - .35) / .31, 0., 1.) * hip
        return np.clip(action, -2., 2.)


def center_turn(cmd, cfg, side, to_body, xy, v, bias, error):
    """Track an inset point during the turn to leave space for the outer feet."""
    if cfg.turn_center or cfg.turn_side_gain:
        target = np.array([1.05 + cfg.turn_dx + bias[0], side * cfg.turn_dy + bias[1]])
        delta = target - xy - cfg.turn_lookahead * v
        if abs(error) > cfg.turn_gate:
            cmd[:2] += np.clip(to_body @ delta * cfg.turn_center, -.27, .27)
        elif cfg.turn_side_gain:
            cmd[:2] += to_body[:, 0] * np.clip(cfg.turn_side_gain * delta[0], -.24, .24)
    return cmd


def clear_riser(action, cfg, sim, layout, side, bias, error, lag=0):
    """Advance and flex a descending swing leg before the shank reaches an edge.

    In the carrier this velocity comes from the registered kinematic model.
    Only the registered geometry, foot motion and contact estimate are used.
    """
    if not cfg.toe_advance or abs(error) > cfg.guard_angle:
        return action
    q = action.copy().reshape(4, 3)
    h = layout.riser + bias[2]
    t = cfg.toe_lookahead + cfg.extra_lookahead * lag
    edges = np.asarray(layout.stair_halves)
    for j, name in enumerate(("FR", "FL", "RR", "RL")):
        if sim.contact_levels[j] >= 0:
            continue
        vel = sim.data.sensor(name + "_global_linvel").data
        if vel[2] > .3:
            continue
        point = sim.data.geom_xpos[sim.feet_ids[j]] + vel * t
        dist = side * (point[1] - bias[1]) - edges
        i = int(np.argmin(abs(dist - .025)))
        z = point[2] - h * (i + 1)
        if not (cfg.toe_begin <= dist[i] <= cfg.toe_end and -.075 <= z <= cfg.toe_window):
            continue
        gain = 1. if j >= 2 else cfg.front_gain
        q[j, 1] += gain * (.5 * cfg.toe_bend - cfg.toe_advance)
        q[j, 2] -= gain * cfg.toe_bend
    return np.clip(q.ravel(), -2., 2.)


@dataclass(frozen=True)
class RearClearance:
    """Advance the trailing leg while it still has time to clear the summit."""
    advance: float = .25
    bend: float = .21
    lookahead: float = .047
    width: float = .056
    low: float = .058
    speed: float = .62
    hold: float = .012
    yaw: float = .46
    forward: float = .0
    falling: float = .52
    start: float = -.185

    def apply(self, action, sim, layout, side, bias, error, lag):
        if abs(error) > self.yaw or side * sim.data.qvel[1] < self.forward:
            return action
        edge = layout.stair_halves[-1] + side * bias[1]
        top = 3. * (layout.riser + bias[2])
        q = action.copy().reshape(4, 3)
        for j, name in ((2, "RR"), (3, "RL")):
            if sim.contact_levels[j] >= 0:
                continue
            pos = sim.data.geom_xpos[sim.feet_ids[j]]
            along = side * pos[1] - edge
            if not self.start < along < self.hold:
                continue
            vel = sim.data.sensor(name + "_global_linvel").data
            speed = side * vel[1]
            if speed < self.speed or vel[2] > self.falling:
                continue
            dt = self.lookahead + lag * .020
            ahead = along + speed * dt
            height = pos[2] - top + min(0., vel[2]) * dt
            if height > self.low or pos[2] - top < -.026:
                continue
            # Taper at both ends of the predicted crossing. Hip advance
            # complements knee flexion so the toe travels past the riser.
            factor = np.clip(1.45 - abs(ahead - .022) / self.width, 0., 1.)
            q[j, 1] += factor * (.5 * self.bend - self.advance)
            q[j, 2] -= factor * self.bend
        return np.clip(q.ravel(), -2., 2.)
