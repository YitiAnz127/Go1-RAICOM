"""Suppress small, gait-frequency yaw corrections on the final aligned approach."""
import math

from .recovery_control import Controller as RecoveryController


class CommandFilterMixin:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._filtered_yaw = None
        self._filter_time = -1.

    def act(self,obs):
        action = super().act(obs)
        vx,wz,lift = action
        t = float(obs["t"])
        dt = t-self._filter_time
        self._filter_time = t
        # Braking, turns, climb support, obstacle handling and sensor faults keep
        # the incoming commands. Explicit obstacle and stop commands pass through.
        aligned = obs["distance"]*abs(math.sin(obs["bearing"])) < .16
        if not (self.last_reason=="walk" and vx>.16 and lift==0 and abs(wz)<.26
                and abs(obs["pitch"])<.10 and abs(obs["roll"])<.11
                and .39 < obs["distance"] < 1.14 and aligned):
            self._filtered_yaw = None
            return action
        if self._filtered_yaw is None or not 0 < dt < .32:
            self._filtered_yaw = wz
            return action
        # A short causal time constant leaves sustained heading changes visible.
        self._filtered_yaw += -math.expm1(-dt/.22)*(wz-self._filtered_yaw)
        # The goal-heading controller also reduces cruise speed in proportion to
        # bearing. Suppress that coupling only when its exact command is present:
        # planned obstacle speeds and deliberate braking retain their limits.
        travel = min(self.settings.cruise_speed, max(.12,.75*obs["distance"]))
        heading_only = travel*max(.35,1-.7*min(.84,abs(obs["bearing"])))
        if abs(vx-heading_only) < 1e-6:
            vx = travel
        return (vx, self._filtered_yaw, lift)


class Controller(CommandFilterMixin, RecoveryController):
    pass
