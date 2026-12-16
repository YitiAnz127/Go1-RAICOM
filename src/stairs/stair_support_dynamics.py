"""Contact-force distribution and swing-foot acceleration control for stairs."""

import numpy as np

from joint_benchmark import DelayedEnv
from stair_support import (
    SupportController, SupportGait, clamp_norm, leg_ik, smoothstep, swing_point,
)


class SupportEnv(DelayedEnv):
    def reset(self, *, seed=None, options=None):
        self.controller=None
        self.retired=False
        self.handoff_tick=None
        self.final_support=None
        return super().reset(seed=seed,options=options)

    def control(self, observation, gait, settings):
        previous=gait(observation)
        if settings is None or self.retired:
            return previous
        if self.controller is None:
            if self.sim.data.qpos[0]<self.layout.entry_x-.31:
                return previous
            self.controller=SupportController(self,settings)
        output=None if self.handoff_tick is not None or self.path_index else self.controller.action()
        if output is None:
            if self.handoff_tick is None:
                self.handoff_tick=self.step_count
            blend=min(1., (self.step_count-self.handoff_tick+1)/max(1,settings.handoff_blend))
            self.retired=blend>=1.
            return previous if self.final_support is None else (1-blend)*self.final_support+blend*previous
        self.final_support=output
        return output
