"""Feedback at the transition from the contact crawl to a turning gait.

Uses measured feet and the registered stair edges. The elapsed clock and
competition judge continue to run while the support gait finishes a stride.
"""
from dataclasses import dataclass, replace
import numpy as np

from course_scene import FOOT_RADIUS
from stair_balance_control import BalancedSupport


@dataclass(frozen=True)
class Summit:
    top_footprint: float = .16
    fore_margin: float = .055
    rear_margin: float = .062
    advance_rear: float = 0.
    level_change: float = .135
    hold: int = 34
    settle: int = 0
    flat_save: int = 0
    rear_swing: int = 0
    rear_lift: float = 0.
    clearance_taper: float = 0.
    reach_height: float = 0.
    velocity_gain: float = 0.
    stance_width: float = .14


class SummitSupport(BalancedSupport):
    def __init__(self, env, p, cfg):
        super().__init__(env, p)
        self.tune = cfg
        self.origin = np.array([1.05 + env.bias[0], env.bias[1]])
        self.width = env.layout.stair_halves[-1]
        self.rise = env.layout.riser + env.bias[2]
        self.final_pose[:, 0] = self.origin[0] + np.array([1., 1., -1., -1.]) * cfg.top_footprint
        self.final_pose[:, 1] = self.origin[1] + np.sign(self.offsets) * cfg.stance_width
        self.saved_nominal = self.nominal_x.copy()
        self.hold_since = None
        self.pause = 0
        self.covered = np.zeros(4, dtype=bool)

    def register(self):
        feet = self.feet
        on = (self.sim.contact_levels >= 0)
        inside = np.max(abs(feet[:, :2] - self.origin), axis=1) < self.width - .008
        near = abs(feet[:, 2] - (3 * self.rise + FOOT_RADIUS)) < .028
        self.covered |= on & inside & near

    def select_foot(self):
        cfg = self.tune
        self.nominal_x[:] = self.saved_nominal
        if cfg.advance_rear:
            # A large vertical split can lock the hind legs in full extension.
            z = self.feet[:, 2]
            gap = np.clip((np.max(z[:2]) - np.min(z[2:]) - cfg.level_change) / .04, 0., 1.)
            self.nominal_x[2:] += cfg.advance_rear * gap
        super().select_foot()
        if self.handoff:
            return
        paired = self.leg >= 2
        dz = self.end[2] - self.start[2]
        if self.end[0] >= self.tip_x[-1]:
            margin = cfg.rear_margin if paired else cfg.fore_margin
            self.end[0] = np.clip(self.end[0], self.tip_x[-1] + margin,
                                  self.origin[0] + self.width - cfg.fore_margin)
        if abs(dz) < .022 and cfg.flat_save:
            self.p = replace(self.p, shift_ticks=max(7, self.p.shift_ticks - cfg.flat_save))
        if paired and dz > .024:
            self.p = replace(self.p, swing_ticks=self.p.swing_ticks + cfg.rear_swing,
                             clearance=max(.034, self.p.clearance + cfg.rear_lift))
        if cfg.clearance_taper and not paired and dz > .024:
            self.p = replace(self.p, clearance=max(.034, self.p.clearance - cfg.clearance_taper))

    def body_reference(self, center, anchors, pitch):
        cfg = self.tune
        if self.leg >= 2 and self.end[2] > self.start[2] + .024:
            center[2] += cfg.reach_height
            if cfg.velocity_gain:
                center[:2] -= np.clip(self.sim.data.qvel[:2] * cfg.velocity_gain, -.018, .018)
        return super().body_reference(center, anchors, pitch)

    def action(self):
        self.register()
        return super().action()

    def transition(self):
        if self.handoff or self.env.handoff_tick is not None:
            return None
        self.register()
        if self.hold_since is None:
            self.hold_since = self.env.step_count
        if self.env.step_count - self.hold_since >= self.tune.hold:
            return None
        if not self.covered.all():
            return self.action()
        if self.pause < self.tune.settle:
            # Keep all feet down for a bounded interval before the turn.
            if self.pause == 0:
                self.stance = self.feet.copy()
                self.leg = 0
                self.t = 0
            self.pause += 1
            self.t = 0
            return self.action()
        return None
