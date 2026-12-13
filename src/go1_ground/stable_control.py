"""Depth and IMU feedback for the transition from level approach to raised ground."""
from collections import deque

import numpy as np

from .policy import Controller as BaseController, project


class StableController(BaseController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=1.0):
        super().__init__(model_path, mode, settings)
        self.stability = float(stability)
        if not 0. <= self.stability <= 1.:
            raise ValueError("stability must be within [0, 1]")
        self.attitudes = deque(maxlen=8)
        self.traversing_until = -1.
        self.surface = "level"

    def _capture_pose(self, obs):
        t = float(obs["t"])
        if self.attitudes and t <= self.attitudes[-1][0]:
            self.attitudes.clear()
            self.traversing_until = -1.
        self.attitudes.append((t, obs["roll"], obs["pitch"]))
        stamp = float(obs.get("depth_source_t", t))
        if abs(t - stamp) < 1.e-6 or stamp < self.attitudes[0][0]:
            return obs
        history = np.asarray(self.attitudes)
        return dict(obs, roll=float(np.interp(stamp, history[:, 0], history[:, 1])),
                    pitch=float(np.interp(stamp, history[:, 0], history[:, 2])))

    @staticmethod
    def _surface(depth, valid, roll, pitch):
        pts = project(depth, valid, roll, pitch)
        x, y, z = pts.T
        # A post or chair beside the robot needs the original avoidance speed and turn.
        obstacle = (abs(y) < .62) & (x > .10) & (x < 1.50) & (z > .24 + .025*x)
        if np.count_nonzero(obstacle) >= 2:
            return None
        strip = (abs(y) < .24) & (x > .34) & (x < 1.55)
        if np.count_nonzero(strip) < 12:
            return None
        if np.count_nonzero(strip & (x < 1.0) & ((z < -.115) | (z > .215))) >= 2:
            return None
        heights = []
        for left, right in ((.34, .53), (.53, .75), (.75, 1.04), (1.04, 1.43)):
            samples = z[strip & (x >= left) & (x < right)]
            if samples.size >= 2:
                heights.append((.5*(left+right), np.median(samples), np.percentile(samples, 80)))
        if len(heights) < 3:
            return None
        centers, levels, upper = np.array(heights).T
        delta = levels[-1] - levels[0]
        slope = delta / (centers[-1]-centers[0])
        if np.max(levels) > .235 or np.min(levels) < -.10 or np.max(np.abs(np.diff(levels))) > .15:
            return None
        if .09 < slope < .42 and np.min(np.diff(levels)) > -.025 and delta > .075:
            return "incline"
        if max(upper)-min(levels) > .044 and max(upper) >= .040:
            return "step"
        return "level"

    def act(self, obs):
        if self.mode != "learned" or self.stability == 0.:
            return super().act(obs)
        timed = self._capture_pose(obs)
        action = super().act(timed)
        if self.last_reason in ("crossing_person", "missing_depth", "downward_edge"):
            return action
        valid = np.asarray(timed["valid"], bool) & np.isfinite(timed["depth"]) & (timed["depth"] > 0)
        surface = self._surface(timed["depth"], valid, timed["roll"], timed["pitch"])
        if surface is None:
            self.traversing_until = -1.
            return action
        t = obs["t"]
        if surface in ("incline", "step"):
            self.surface = surface
            self.traversing_until = t + .9
        if t >= self.traversing_until:
            return action
        vx, wz, lift = action
        if abs(obs["bearing"]) > .75 or abs(wz) > .57 or obs["distance"] < .57:
            return action
        # Preserve the planner's explicit stop on uncertain geometry.
        if vx <= .035:
            return action
        # Forward momentum helps the stance legs lift the trunk over a riser.
        # Excessive lift on a tilted base translates to lateral motion and shortens stance.
        incline = self.surface == "incline" or obs["pitch"] < -.13
        speed = .47 if incline else .46
        extra = .006 if incline else min(.022, max(.012, lift*.70))
        if abs(obs["roll"]) > .22:
            extra *= .5
            speed = min(speed, .38)
        desired_yaw = float(np.clip(1.6*obs["bearing"], -.4, .4))
        mix = .5 * self.stability
        self.last_reason = "incline_support" if incline else "step_support"
        return (vx+mix*(speed-vx), wz+mix*.55*(desired_yaw-wz), lift+mix*(extra-lift))


# The generic evaluator looks up Controller on the selected policy module.
Controller = StableController
