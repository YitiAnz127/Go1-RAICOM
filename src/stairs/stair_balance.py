"""Keep rear support during ascent and learn the remaining joint corrections."""

from dataclasses import dataclass

import numpy as np

from joint_benchmark import DelayedEnv


@dataclass(frozen=True)
class BalanceSettings:
    entry_cap: float = 0.40
    lagging_cap: float = 0.285
    rear_lift_rad: float = 0.26


class StairBalanceEnv(DelayedEnv):
    def __init__(self, *, settings=BalanceSettings(), rehearse=False, **kwargs):
        super().__init__(**kwargs)
        self.settings = settings
        self.use_rehearsal = rehearse
        self.rear_trim = np.zeros(2)
        self.tiers = np.full(4, -1, dtype=np.int8)
        self.ready = False
        self.guarded = False
        self.did_rehearse = False

    def reset(self, *, seed=None, options=None):
        self.rear_trim.fill(0)
        self.tiers.fill(-1)
        self.ready = False
        self.guarded = False
        self.did_rehearse = False
        obs, info = super().reset(seed=seed, options=options)
        self.ready = True
        obs = self._observation()
        rehearsal = (options is None and self.use_rehearsal and self.case.stage > 0
                     and not self.case.top_start and int(self.case.case_id.rsplit("-", 1)[1]) % 4 == 0)
        if not rehearsal:
            return obs, info
        for _ in range(105):
            obs, _, done, timeout, _ = self.step(obs[-24:-12])
            if done or timeout:
                return self.reset(seed=seed, options={"case": self.case})
            if self.guarded:
                self.did_rehearse = True
                return obs, info
        self.did_rehearse = True
        return obs, info

    def _stair_command(self, command, xy, yaw):
        command = super()._stair_command(command, xy, yaw)
        self.guarded = False
        if not self.ready or self.path_index or xy[0] < self.layout.entry_x - 0.21:
            return command
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        level = self._surface_height(feet)
        pitch_sine = float(self.sim.data.xmat[self.trunk, 6])
        self.guarded = bool(level[:2].max() - level[2:].min() > 1.35*self.layout.riser or pitch_sine > 0.29)
        cap = self.settings.lagging_cap if self.guarded else self.settings.entry_cap
        command[0] = min(command[0], cap)
        command[1] = np.clip(command[1] - 0.18*xy[1], -0.22, 0.22)
        return command

    def _stair_anchor(self, action, feet, to_body):
        nominal = super()._stair_anchor(action, feet, to_body)
        extra = np.zeros(2)
        if self.guarded:
            scale = float(self.sim.spec["control"]["action_scale"])
            guessed = (self.sim.default_pose + scale*nominal).reshape(4, 3)
            actual = self.sim.data.qpos[7:].reshape(4, 3)
            forward = self._toe_forward(guessed)[2:] - self._toe_forward(actual)[2:]
            extra = self.settings.rear_lift_rad * np.clip((forward-0.004)/0.042, 0, 1)
        self.rear_trim += 0.35*(extra - self.rear_trim)
        # The upstream action scale is 0.5 rad per normalized unit.
        nominal[7] += 0.64*self.rear_trim[0]
        nominal[8] -= 2.0*self.rear_trim[0]
        nominal[10] += 0.64*self.rear_trim[1]
        nominal[11] -= 2.0*self.rear_trim[1]
        return nominal

    def _observation(self):
        obs = super()._observation()
        # The last task flag was always zero on stairs. Give that input the
        # current front/rear support disparity instead.
        obs[71] = float(np.clip((int(self.tiers[:2].max()) - int(self.tiers[2:].min()))/3.0, 0, 1))
        return obs

    def step(self, action):
        old = self.tiers.copy()
        obs, _, terminal, truncated, info = super().step(action)
        self.tiers = np.maximum(self.tiers, self.sim.contact_levels)
        level = self.sim.contact_levels
        components = info["reward_components"]
        climbed = int(np.maximum(self.tiers[2:]-np.maximum(old[2:],0), 0).sum())
        components["rear_first_contact"] = 1.2*climbed
        pitch = 0.0 if info["numeric_failure"] else max(float(self.sim.data.xmat[self.trunk, 6]) - 0.30, 0.0)
        components["excess_pitch"] = -0.24*pitch
        both_supported = np.all(level[2:] >= 0)
        gap = max(0, int(level[:2].max())-int(level[2:].min())-1)
        components["front_rear_separation"] = -0.027*gap if both_supported else 0.0
        obs[71] = float(np.clip((int(self.tiers[:2].max()) - int(self.tiers[2:].min()))/3.0, 0, 1))
        info["rear_tiers"] = [int(tier) for tier in self.tiers[2:]]
        info["rehearsed"] = self.did_rehearse
        return obs, float(sum(components.values())), terminal, truncated, info
