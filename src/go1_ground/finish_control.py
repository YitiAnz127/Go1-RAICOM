"""Optional terminal cruise boost over camera-confirmed, supported ground."""
import json
import math
from pathlib import Path

import numpy as np

from .brace_control import Controller as BraceController
from .command_filter import CommandFilterMixin
from .policy import DEFAULT_MODEL, project


class FinishControlMixin:
    def __init__(self, model_path=None, *args, finish_extra_speed=None, **kwargs):
        path = Path(model_path or DEFAULT_MODEL)
        super().__init__(path, *args, **kwargs)
        if finish_extra_speed is None:
            sidecar = path.with_suffix(".controller.json")
            config = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
            finish_extra_speed = config.get("finish", {}).get("extra_speed_mps", 0.)
        self.finish_extra_speed = float(finish_extra_speed)
        if not 0. <= self.finish_extra_speed <= .08:
            raise ValueError("finish.extra_speed_mps must be between 0 and 0.08 m/s")
        self._finish_clear_since = None
        self._finish_last_t = -1.
        self._finish_support_until = -1.

    def _supported_path(self, obs):
        depth = np.asarray(obs["depth"])
        valid = np.asarray(obs["valid"], bool) & np.isfinite(depth) & (depth > 0.)
        if valid[-4:, 6:18].mean() < .84:
            return False
        t = float(obs["t"])
        stamp = float(obs.get("depth_source_t", t))
        if not 0. <= t-stamp <= .24:
            return False
        roll, pitch = obs["roll"], obs["pitch"]
        if stamp < t:
            attitudes = np.asarray(self.attitudes)
            if not len(attitudes) or stamp < attitudes[0,0]:
                return False
            roll = float(np.interp(stamp, attitudes[:,0], attitudes[:,1]))
            pitch = float(np.interp(stamp, attitudes[:,0], attitudes[:,2]))
        x, y, z = project(depth, valid, roll, pitch).T
        c, s = math.cos(obs["bearing"]), math.sin(obs["bearing"])
        forward, lateral = c*x+s*y, -s*x+c*y
        corridor = (forward>.32) & (forward<1.50) & (abs(lateral)<.30)
        if np.any(corridor & ((z<-.075)|(z>.075))):
            return False
        # Missing ground beyond a lip is also hazardous. Require positive right
        # and left ground observations in each band, including the far band.
        ground = corridor & (abs(z)<.055)
        for a,b in ((.50,.85),(.85,1.15),(1.15,1.50)):
            slab = ground & (forward>=a) & (forward<b)
            if not np.any(slab & (lateral<-.025)) or not np.any(slab & (lateral>.025)):
                return False
        return True

    def act(self, obs):
        action = super().act(obs)
        if self.finish_extra_speed == 0.:
            return action
        vx, wz, lift = action
        t, d = float(obs["t"]), float(obs["distance"])
        if t <= self._finish_last_t or t-self._finish_last_t > .30:
            self._finish_clear_since = None
            self._finish_support_until = -1.
        self._finish_last_t = t
        if self.last_reason != "walk" or lift > 0. or abs(obs["pitch"]) >= .085:
            self._finish_support_until = t + .8
        nominal = min(self.settings.cruise_speed, max(.12, .75*d))
        goal_heading_only = nominal*max(.35,1.-.7*min(.84,abs(obs["bearing"])))
        cruising = min(abs(vx-nominal),abs(vx-goal_heading_only)) < 1e-5
        eligible = (self.last_reason=="walk" and self.mode=="learned" and lift==0. and cruising
                    and .48<d<1.14 and t >= self._finish_support_until and abs(wz)<.24 and abs(obs["bearing"])<.16
                    and abs(obs["roll"])<.10 and abs(obs["pitch"])<.085 and self._supported_path(obs))
        if not eligible:
            self._finish_clear_since = None
            return action
        if self._finish_clear_since is None:
            self._finish_clear_since = t
        # Ramp at the start and taper before the normal goal acceptance region.
        weight = min(1., max(0.,(t-self._finish_clear_since-.18)/.24), (1.14-d)/.15, (d-.48)/.25)
        if weight == 0.:
            return action
        self.last_reason = "finish_cruise"
        return vx + self.finish_extra_speed*weight, wz, lift


class Controller(FinishControlMixin, CommandFilterMixin, BraceController):
    """Read brace, terminal speed and ordinary gait settings from the same sidecar."""
