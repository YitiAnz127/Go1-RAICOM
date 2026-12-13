"""Use tracking and posture feedback to recover a stalled traversal of a raised surface."""
from collections import deque

import numpy as np

from .person_guard import PersonGuardMixin
from .policy import project
from .stable_control import StableController


class RecoveryController(StableController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=1.0):
        super().__init__(model_path, mode, settings, stability)
        self.history = deque()
        self.climb_until = self.riser_until = self.recover_until = -1.0
        self.recovery_phase = ""
        self.retry_count = 0

    def _supported_corridor(self, obs):
        depth = np.asarray(obs["depth"])
        valid = np.asarray(obs["valid"], bool) & np.isfinite(depth) & (depth > 0)
        stamp = float(obs.get("depth_source_t", obs["t"]))
        attitudes = np.asarray(self.attitudes)
        roll = np.interp(stamp, attitudes[:, 0], attitudes[:, 1])
        pitch = np.interp(stamp, attitudes[:, 0], attitudes[:, 2])
        x, y, z = project(depth, valid, roll, pitch).T
        near = (x > .28) & (x < 1.0) & (abs(y) < .24)
        return np.count_nonzero(near) >= 8 and not np.any(near & ((z < -.14) | (z > .23)))

    def act(self, obs):
        action = super().act(obs)
        if self.mode != "learned" or self.stability == 0:
            return action

        t = float(obs["t"])
        vx, wz, lift = action
        if self.history and t <= self.history[-1][0]:
            self.history.clear()
            self.climb_until = self.riser_until = self.recover_until = -1.0
            self.retry_count = 0
        self.history.append((t, float(obs["distance"]), vx, abs(obs["pitch"])))
        while len(self.history) > 1 and t - self.history[0][0] > .90:
            self.history.popleft()

        if self.last_reason in ("missing_depth", "crossing_person", "downward_edge"):
            self.recover_until = -1.0
            return action
        if self.last_reason == "incline_support":
            self.climb_until = t + 2.5
        if self.last_reason in ("step_support", "cross_raised_surface") and lift > .008:
            self.riser_until = t + 3.2
        if (t > max(self.climb_until, self.riser_until) or abs(obs["bearing"]) > .65 or
                obs["distance"] < .6 or not self._supported_corridor(obs)):
            return action

        heading = float(np.clip(1.5 * obs["bearing"] - .12 * obs["yaw_rate"], -.34, .34))
        # A rising tread seen before the feet arrive can be classified as a wall
        # when it fills the camera. Keep the goal heading only with near-ground support.
        if t < self.climb_until and (abs(wz - heading) > .34 or vx < .21) and obs["pitch"] < .06:
            self.last_reason = "recover_incline_heading"
            return .40, heading, .009
        if t >= self.riser_until:
            return action

        if t >= self.recover_until:
            span = t - self.history[0][0]
            progress = self.history[0][1] - obs["distance"]
            driven = sum(row[2] > .21 for row in self.history) >= .66 * len(self.history)
            if obs["pitch"] > .085 and vx > .18:
                self.recovery_phase = "settle"
                self.recover_until = t + .35
            elif span > .58 and driven and progress < .055:
                large_pitch = max(row[3] for row in self.history) > .25
                self.recovery_phase = "brace" if large_pitch else "step"
                self.retry_count += 1
                self.recover_until = t + (.72 if large_pitch else .94)
                self.riser_until = max(self.riser_until, t + 2.0)
        if t >= self.recover_until or vx <= .08:
            return action

        self.last_reason = "recover_" + self.recovery_phase
        if self.recovery_phase == "settle":
            return .29, heading * .65, .009
        if self.recovery_phase == "brace":
            return .51, heading, .022
        # A level body with little forward progress can replant at a different
        # forefoot heading while the official gait chooses its own swing height.
        offset = -.14 if self.retry_count % 2 else .14
        return .50, float(np.clip(heading + offset, -.47, .47)), 0.0


class Controller(PersonGuardMixin, RecoveryController):
    """Retain confirmed pedestrian yielding during traversal recovery."""
