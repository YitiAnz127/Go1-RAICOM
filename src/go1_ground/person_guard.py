"""Keep yielding to a confirmed pedestrian until the intended corridor is visibly clear."""
import math

import numpy as np

from .policy import project
from .stable_control import StableController


class PersonGuardMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.waiting_for_clearance = False
        self.clear_since = None
        self.guard_time = -1.

    @staticmethod
    def _corridor_occupied(obs):
        depth = np.asarray(obs["depth"])
        valid = np.asarray(obs["valid"],dtype=bool) & np.isfinite(depth) & (depth>0)
        if not np.any(valid):
            return True
        x,y,z = project(depth,valid,obs["roll"],obs["pitch"]).T
        # Watch the route toward the local goal even when the gait planner has
        # begun turning away and the person is outside its central image sectors.
        angle = np.clip(obs["bearing"],-.80,.80)
        c,s = math.cos(angle), math.sin(angle)
        forward, side = c*x+s*y, -s*x+c*y
        high = (z>.22) & (z<1.45)
        corridor = (forward>.25) & (forward<1.83) & (abs(side)<.43)
        return np.count_nonzero(high & corridor)>=2

    def act(self, obs):
        t = float(obs["t"])
        if t <= self.guard_time:
            self.waiting_for_clearance=False
            self.clear_since=None
        self.guard_time=t
        action = super().act(obs)
        if self.last_reason in ("missing_depth","downward_edge"):
            self.clear_since=None
            return action
        if self.last_reason == "crossing_person":
            # The usual crossing detector already tracks a person straight ahead.
            # Latch the additional corridor check when the camera axis and intended
            # path differ by more than the corridor half-width at 1.5 m.
            if abs(math.sin(obs["bearing"]))*1.50 > .43:
                self.waiting_for_clearance=True
            self.clear_since=None
            return action
        if not self.waiting_for_clearance:
            return action
        if self._corridor_occupied(obs):
            self.clear_since=None
        elif self.clear_since is None:
            self.clear_since=t
        if self.clear_since is not None and t-self.clear_since >= .42:
            self.waiting_for_clearance=False
            return action
        self.last_reason="crossing_person"
        return (0.,0.,0.)


class Controller(PersonGuardMixin, StableController):
    pass
