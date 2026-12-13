"""Follow a depth-supported passage between staggered, compact obstacles.

The pose frame is reconstructed from the local goal vector and the gyroscope.
The original controller retains control on any pedestrian, drop or depth-fault stop.
"""

from collections import deque
import math
import json
from pathlib import Path

import numpy as np

from .scaled_temporal import Controller as TemporalController
from .policy import DEFAULT_MODEL, project


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


class Controller(TemporalController):
    def __init__(
        self,
        model_path=None,
        mode="learned",
        settings=None,
        stability=None,
        fusion=None,
        alpha=None,
        corridor_gain=None,
        **kwargs
    ):
        path = Path(model_path or DEFAULT_MODEL)
        super().__init__(
            path,
            mode=mode,
            settings=settings,
            stability=stability,
            fusion=fusion,
            alpha=alpha,
            **kwargs
        )
        cfg = path.with_suffix(".controller.json")
        if corridor_gain is None:
            corridor_gain = (
                json.loads(cfg.read_text(encoding="utf-8")).get("corridor_gain", 1.0)
                if cfg.exists()
                else 1.0
            )
        self.corridor_gain = float(corridor_gain)
        if not 0 <= self.corridor_gain <= 1.0:
            raise ValueError("corridor_gain must be between 0 and 1")
        self._poses = deque(maxlen=12)
        self._gyro = 0.0
        self._drop_t = -math.inf
        self._boundary = None
        self._observations = deque(maxlen=8)

    def _pose(self, obs):
        t = float(obs["t"])
        w = float(obs["yaw_rate"])
        b = float(obs["bearing"])
        if self._poses and (t <= self._poses[-1][0] or t - self._poses[-1][0] > 0.5):
            self._poses.clear()
            self._boundary = None
            self._observations.clear()
            self._drop_t = -math.inf
        if self._poses:
            self._gyro += 0.5 * (w + self._poses[-1][-1]) * (t - self._poses[-1][0])
        else:
            # The x axis is the initial line of sight, not a world coordinate.
            self._gyro = -b
            self._length = float(obs["distance"])
        angle = self._gyro + b
        position = np.array([self._length, 0.0]) - obs["distance"] * np.array(
            [math.cos(angle), math.sin(angle)]
        )
        self._poses.append((t, *position, self._gyro, obs["roll"], obs["pitch"], w))
        return position

    def _map(self, obs):
        history = np.array(self._poses)
        stamp = float(obs.get("depth_source_t", obs["t"]))
        px, py, theta, roll, pitch = [
            np.interp(stamp, history[:, 0], history[:, i]) for i in range(1, 6)
        ]
        valid = np.asarray(obs["valid"], bool) & (obs["depth"] > 0) & np.isfinite(obs["depth"])
        if np.mean(valid[-4:, 6:18]) < 0.55:
            return None
        local = project(obs["depth"], valid, roll, pitch)
        world_xy = local[:, :2] @ rotation(theta).T + np.array([px, py])
        x, y, z = local.T
        observed_ground = (x > 0.35) & (x < 1.2) & (abs(y) < 0.29) & (abs(z) < 0.11)
        if np.sum(observed_ground) < 8:
            return None
        return local, world_xy

    def act(self, obs):
        action = super().act(obs)
        if self.mode != "learned" or self.corridor_gain == 0:
            return action
        pos = self._pose(obs)
        t = float(obs["t"])
        if self.last_reason in ("crossing_person", "missing_depth", "downward_edge"):
            return action
        if abs(obs["roll"]) > 0.15 or abs(obs["pitch"]) > 0.14 or abs(obs["bearing"]) > 0.66:
            return action
        mapped = self._map(obs)
        if mapped is None:
            if self._boundary is not None:
                self.last_reason = "unobserved_passage"
                return (0.0, 0.0, 0.0)
            return action
        local, xy = mapped
        dx, dy = (xy - pos).T
        h = local[:, 2]
        peripheral = (dx > 0.4) & (dx < 1.8) & (abs(dy) > 0.36) & (abs(dy) < 1.35)
        if np.sum(peripheral & (h < -0.10)) >= 2:
            self._drop_t = t
        high = (dx > 0.35) & (dx < 2.9) & (h > 0.17) & (h < 1.4)
        boundaries = []
        for side in (-1, 1):
            pick = high & (side * dy > 0.24) & (side * dy < 1.03)
            if np.sum(pick) < 2:
                break
            coords = xy[pick]
            if np.ptp(coords[:, 0]) > 0.55 or np.ptp(coords[:, 1]) > 0.36:
                break
            boundaries.append(np.median(coords, axis=0))
        if len(boundaries) == 2 and t - self._drop_t < 0.85:
            left, right = boundaries
            span = right[1] - left[1]
            offset = abs(left[0] - right[0])
            if (
                0.68 < span < 1.60
                and 0.45 < offset < 1.8
                and not np.any(high & (np.abs(dy) < 0.22) & (dx < 1.25))
            ):
                self._observations.append((t, left[0], left[1], right[0], right[1]))
                fresh = np.array([r[1:] for r in self._observations if t - r[0] < 0.80])
                if len(fresh) >= 3 and np.max(np.ptp(fresh, axis=0)) < 0.36:
                    centers = np.median(fresh, axis=0).reshape(2, 2)
                    # Anchor while both posts are visible; do not drift the inferred
                    # passage when one of them moves to the edge of the field of view.
                    if self._boundary is None:
                        self._boundary = (centers, t)
        if self._boundary is None:
            return action
        centers, established = self._boundary
        if t - established > 18.0 or pos[0] > centers[:, 0].max() + 0.55:
            self._boundary = None
            return action
        center_y = centers[:, 1].mean()
        # Bias away from the nearer post; the rear feet still need clearance while passing its side.
        directions = np.sign(centers[:, 1] - center_y)
        weights = np.exp(-0.5 * ((pos[0] + 0.23 - centers[:, 0]) / 0.53) ** 2)
        center_y -= 0.12 * float(weights @ directions)
        lateral_error = center_y - pos[1]
        if abs(lateral_error) > 0.45:
            return action
        # New observations that occupy the intended lane take precedence over
        # the stored landmarks. Support directly under the commanded path is required.
        # At each observed range follow the line from the present body centre
        # toward the inferred centre. A gap between points is not evidence of ground.
        local_centre = pos[1] + lateral_error * np.clip(dx / 0.65, 0.0, 1.0)
        cross = xy[:, 1] - local_centre
        within = (dx > 0.18) & (dx < 1.40) & (abs(cross) < 0.25)
        if np.any(within & (h < -0.09)):
            self.last_reason = "downward_edge"
            return (0.0, 0.0, 0.0)
        if np.any(within & (h > 0.18)):
            return action
        supported = within & (abs(h) < 0.10)
        if np.count_nonzero(supported) < 8 or any(
            not np.any(
                supported
                & (dx >= near)
                & (dx < far)
                & (side * cross > 0.015)
                & (side * cross < 0.24)
            )
            for near, far in ((0.42, 0.91), (0.91, 1.40))
            for side in (-1.0, 1.0)
        ):
            self.last_reason = "unobserved_passage"
            return (0.0, 0.0, 0.0)
        heading = math.atan2(lateral_error, 0.49)
        turn = (heading - self._gyro + math.pi) % (2 * math.pi) - math.pi
        wz = float(np.clip(1.6 * turn, -0.58, 0.58))
        vx = float(0.32 * max(0.48, 1.0 - 0.68 * abs(turn)))
        gain = self.corridor_gain
        self.last_reason = "supported_passage"
        return ((1 - gain) * action[0] + gain * vx, (1 - gain) * action[1] + gain * wz, action[2])
