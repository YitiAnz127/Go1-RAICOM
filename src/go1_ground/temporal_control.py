"""Velocity feedback on a camera-confirmed ground corridor reaching the local goal.

Use Controller(model_path, alpha=0.0) for the unmodified finish-control commands or
Controller(model_path, alpha=1.0) for full tracking-lag compensation. With alpha
omitted, the ONNX .controller.json sidecar can specify {"temporal_alpha": 1.0}.
"""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from .finish_control import Controller as FinishController
from .policy import DEFAULT_MODEL, project


class Controller(FinishController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=None, alpha=None, **kwargs):
        super().__init__(model_path, mode, settings, stability=stability, **kwargs)
        if alpha is None:
            sidecar = Path(model_path or DEFAULT_MODEL).with_suffix(".controller.json")
            config = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
            alpha = config.get("temporal_alpha", 0.)
        self.alpha = float(alpha)
        if not np.isfinite(self.alpha) or not 0. <= self.alpha <= 1.:
            raise ValueError("alpha must be in [0,1]")
        self._temporal_history = deque()
        self._temporal_clear_since = None

    def _ground_to_goal(self, obs):
        t = float(obs["t"])
        stamp = float(obs.get("depth_source_t", t))
        depth = np.asarray(obs["depth"])
        valid = np.asarray(obs["valid"], bool) & np.isfinite(depth) & (depth > 0.)
        if not 0. <= t - stamp <= .22 or valid[-4:, 6:18].mean() < .82:
            return False
        history = np.asarray(self.attitudes)
        if not len(history) or stamp < history[0, 0] - 1.e-6:
            return False
        roll = np.interp(stamp, history[:, 0], history[:, 1])
        pitch = np.interp(stamp, history[:, 0], history[:, 2])
        x, y, z = project(depth, valid, roll, pitch).T
        c, s = math.cos(obs["bearing"]), math.sin(obs["bearing"])
        along, lateral = c*x + s*y, -s*x + c*y
        required = max(.85, obs["distance"] - .22)
        corridor = (along > .34) & (along < required + .20) & (abs(lateral) < .33)
        if np.any(corridor & ((z < -.055) | (z > .055))):
            return False
        ground = corridor & (abs(z) < .040)
        # Each range band must show both sides of the intended track.
        for left, right in zip(np.arange(.40, required, .40), np.arange(.85, required + .45, .40)):
            band = ground & (along >= left) & (along < right)
            if not np.any(band & (lateral < -.03)) or not np.any(band & (lateral > .03)):
                return False
        return True

    def act(self, obs):
        action = super().act(obs)
        if self.alpha == 0. or self.mode != "learned":
            return action
        vx, wz, lift = action
        t, distance = float(obs["t"]), float(obs["distance"])
        if self._temporal_history and not 0. < t - self._temporal_history[-1][0] < .30:
            self._temporal_history.clear()
            self._temporal_clear_since = None
        self._temporal_history.append((t, distance))
        while len(self._temporal_history) > 1 and t - self._temporal_history[0][0] > .72:
            self._temporal_history.popleft()
        nominal = min(self.settings.cruise_speed, max(.12, .75*distance))
        tracking = nominal * max(.35, 1. - .7 * min(.84, abs(obs["bearing"])))
        cruising = self.last_reason == "finish_cruise" or min(abs(vx-nominal), abs(vx-tracking)) <= 1.e-5
        if (self.last_reason not in ("walk", "finish_cruise") or lift != 0. or vx < .29 or not cruising
                or not .62 < distance < 2.40 or abs(obs["bearing"]) > .145 or abs(wz) > .23
                or abs(obs["roll"]) > .09 or abs(obs["pitch"]) > .075 or t < self._finish_support_until
                or not self._ground_to_goal(obs)):
            self._temporal_clear_since = None
            return action
        if self._temporal_clear_since is None:
            self._temporal_clear_since = t
        window = t - self._temporal_history[0][0]
        duration = t - self._temporal_clear_since
        if window < .36 or duration < .21:
            return action
        measured = (self._temporal_history[0][1] - distance) / window
        if measured < .16 or measured > vx + .05:
            return action
        # A stall or a turn cannot increase speed via this correction.
        correction = min(.09, max(0., vx-measured)) * np.clip((duration-.20)/.25, 0., 1.)
        correction *= min(1., (distance-.62)/.25)
        if correction <= 0.:
            return action
        self.last_reason = "temporal_cruise"
        return float(vx+self.alpha*correction), wz, lift
