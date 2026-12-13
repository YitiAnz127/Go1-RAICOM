"""Terrain-aware, direct PD-target training for Go1 stairs and hurdle landings."""

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from bar_tune import Hop, hop_action
from course_env import COMMAND_LIMIT, CourseEnv
from course_rules import CourseJudge
from joint_data import STAGES
from joint_policy import ACTION_LIMIT, JOINTS, OBS_SIZE
from inspection_env import POLICY, RESIDUAL_LIMIT
from vendor.weeble.eval.sim import Policy

ROUGH_POLICY = POLICY.with_name("go1-walk-rough-s0.json")
FOOT_OFFSETS = np.array(((-0.04, 0.0), (0.055, 0.0), (0.12, 0.0), (0.17, 0.0)))
LANDING_TICKS = 18


class SpeedGuide:
    """NumPy export of the round-one speed residual actor."""

    def __init__(self, data):
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]

    def __call__(self, obs):
        x = obs
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        return np.clip(w @ x + b, -1.0, 1.0)


@dataclass
class LandingJudge(CourseJudge):
    landed: bool = False

    @property
    def score(self):
        return super().score if self.landed else 0

    @property
    def crossed_cleanly(self):
        return super().score == 10


class JointCourseEnv(CourseEnv):
    def __init__(self, *, task, bank, speed_guide, hop, rank=0, workers=1):
        super().__init__(dense=True)
        self.policy = Policy.load(ROUGH_POLICY if task == "stairs" else POLICY)
        self.task = task
        self.hop = hop
        self.speed_guide = speed_guide
        self.case_sets = [tuple(c for c in bank if c.stage == i)[rank::workers] for i in range(STAGES)]
        self.case_offsets = [0] * STAGES
        self.stage = 0
        self.last = np.zeros(JOINTS, dtype=np.float32)
        self.previous_speed = np.zeros(3, dtype=np.float32)
        self.action_space = spaces.Box(-ACTION_LIMIT, ACTION_LIMIT, (JOINTS,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_SIZE,), dtype=np.float32)

    def set_stage(self, stage):
        if not 0 <= stage < STAGES:
            raise ValueError(f"Unknown curriculum stage {stage}")
        self.stage = stage

    def _sample_case(self):
        cases = self.case_sets[self.stage]
        if not cases:
            raise ValueError("Evaluation must provide a concrete scene")
        offset = self.case_offsets[self.stage]
        self.case_offsets[self.stage] += 1
        return cases[offset % len(cases)]

    def reset(self, *, seed=None, options=None):
        self.case = options["case"] if options and "case" in options else self._sample_case()
        self.cross_step = None
        self.hop_start = None
        self.previous_speed.fill(0.0)
        super().reset(seed=seed, options={"trial": self.case.trial, "geometry": self.case.geometry})
        if self.kind == "bar":
            self.judge = LandingJudge("bar")
            self.max_steps += LANDING_TICKS
        if self.case.top_start:
            qpos = np.array(self.policy.spec["default_qpos"], dtype=float)
            qpos[:2] = [1.05, 0.5 * self.case.trial.start_y]
            qpos[2] += 3 * self.layout.riser
            self.sim.reset(qpos=qpos)
            self.sim.air_ticks = 0
            self.path_index = 1
            self.judge.gates = 1
            for _ in range(15):
                self.sim.step(command=(0.0, 0.0, 0.0))
                self.judge.update(top_feet=self.sim.top_feet)
        return self._observation(), {}

    @staticmethod
    def _toe_forward(angles):
        hip, knee = angles[:, 1], angles[:, 2]
        return -0.213 * (np.sin(hip) + np.sin(hip + knee))

    def _stair_anchor(self, action, feet, to_body):
        scale = float(self.sim.spec["control"]["action_scale"])
        nominal = (self.sim.default_pose + scale * action).reshape(4, 3)
        actual = self.sim.data.qpos[7:].reshape(4, 3)
        ahead = feet + to_body.T @ np.array([0.09, 0.0])
        rise = np.maximum(self._surface_height(ahead) - self._surface_height(feet), 0)
        swing = self._toe_forward(nominal) - self._toe_forward(actual) > 0.006
        lift = np.clip(np.where(swing, 1.25 * rise / 0.16, 0.0), 0.0, 0.72)
        nominal[:, 1] += 0.5 * lift
        nominal[:, 2] -= lift
        target = np.clip(nominal.ravel(), self.sim.model.actuator_ctrlrange[:, 0],
                         self.sim.model.actuator_ctrlrange[:, 1])
        return (target - self.sim.default_pose) / scale

    def _stair_command(self, command, xy, yaw):
        if xy[0] < 1.08 and not self.path_index and abs(yaw) < 0.52:
            command[0] = min(COMMAND_LIMIT[0], command[0] + 0.12)
        return command

    def _observation(self):
        xy, _, yaw, to_body = self._kinematics()
        reference = self._reference(xy, yaw, to_body)
        raw = self.sim.observe(reference)
        correction = self.speed_guide(np.concatenate((raw, self.previous_speed)))
        command = np.clip(reference + RESIDUAL_LIMIT * correction, -COMMAND_LIMIT, COMMAND_LIMIT)
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        gap = self.layout.entry_x - xy[0]
        phase = 0.0
        if self.kind == "stairs":
            command = self._stair_command(command, xy, yaw)
            state = self.sim.observe(command)
            base = self.policy.action(state)
            nominal = self._stair_anchor(base, feet, to_body)
            height = self.layout.riser
            phase = float(self.path_index > 0)
        else:
            gap = self.layout.bar_x - xy[0]
            active = self.hop_start
            if active is None and gap <= self.hop.trigger_m + self.case.trigger_offset:
                self.hop_start = active = self.step_count
            ticks = self.step_count - active if active is not None else -1
            end = self.hop.crouch_ticks + self.hop.push_ticks + self.hop.tuck_ticks + 6
            hopping = 0 <= ticks < end
            if hopping:
                command = reference
            else:
                phase = 1.0 if active is not None else 0.0
            state = self.sim.observe(command)
            base = self.policy.action(state)
            nominal = hop_action(self.sim, self.hop, ticks, base) if hopping else base
            if hopping:
                phase = (ticks + 1) / end
            height = self.layout.bar_height
        sample_xy = (feet[:, None, :] + FOOT_OFFSETS[None, :, :] @ to_body).reshape(-1, 2)
        delta = self._surface_height(sample_xy).reshape(4, 4) - self._surface_height(feet)[:, None]
        delta += self.case.height_bias
        if self.case.height_noise:
            delta += self.np_random.normal(0, self.case.height_noise, size=delta.shape)
        goal = np.clip(to_body @ (self.path[self.path_index] - xy), -2.0, 2.0)
        misc = (*goal, np.sin(yaw), np.cos(yaw), np.clip(gap, -1.5, 1.5), height * 10.0, phase,
                float(self.cross_step is not None))
        self.next_command = command
        self.next_speed = correction
        self.reference = reference
        self.anchor = np.clip(nominal, -ACTION_LIMIT, ACTION_LIMIT)
        return np.concatenate((state, delta.ravel() * 10.0, misc, self.anchor, base)).astype(np.float32)

    def _actuate(self, action, xy, yaw, to_body):
        self.sim.step(command=self.next_command, action=action)
        self.previous_speed[:] = self.next_speed
        return self.reference

    def _update_judge(self, xy, yaw, velocity, failed):
        finished = super()._update_judge(xy, yaw, velocity, failed)
        if self.kind != "bar":
            return finished
        if self.cross_step is None and finished and not self.judge.crossed_cleanly:
            return True
        if self.cross_step is None and finished:
            self.cross_step = self.step_count
        if self.cross_step is not None and self.step_count - self.cross_step >= LANDING_TICKS:
            self.judge.landed = self.judge.crossed_cleanly and not failed
            return True
        return False

    def step(self, action):
        previous_anchor = self.anchor.copy()
        previous_cross = self.cross_step
        obs, _, terminal, truncated, info = super().step(action)
        components = info["reward_components"]
        components["joint_residual"] = -0.055 * float(np.mean((action - previous_anchor) ** 2))
        if self.kind == "bar":
            components["terminal_score"] *= 1.8
            components["bar_cross"] = 2.0 * (self.cross_step is not None and previous_cross is None)
            feet = self.sim.data.geom_xpos[self.sim.feet_ids]
            h = np.maximum(0.0, self.layout.bar_height + 0.027 - feet[:, 2])
            near = np.abs(feet[:, 0] - self.layout.bar_x) < 0.055
            components["toe_clearance"] = -2.3 * float(np.sum(h * near)) if not info["numeric_failure"] else 0.0
            components["landing_balance"] = (
                -0.025 * float(np.linalg.norm(self.sim.data.qvel[3:5]))
                if self.cross_step is not None and not info["numeric_failure"] else 0.0
            )
        else:
            components["terminal_score"] *= 1.35
            components["stairs_body_contact"] = -0.10 * self.sim.body_stair
        info.update({
            "case_id": self.case.case_id, "lesson_stage": self.case.stage, "top_start": self.case.top_start,
            "bar_crossed_cleanly": self.cross_step is not None, "bar_landed": bool(self.kind == "bar" and self.judge.landed),
        })
        return obs, float(sum(components.values())), terminal, truncated, info
