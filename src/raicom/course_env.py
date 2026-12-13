"""PPO velocity and leg corrections for physical RAICOM course excerpts."""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from course_rules import MAX_POINTS, CourseJudge, all_feet_inside
from course_scene import KINDS, FOOT_RADIUS, ContactSimulator, make_scene, sample_course
from inspection_env import ERROR_SCALE, POLICY, RESIDUAL_LIMIT
from vendor.weeble.eval.sim import Policy

MAX_STEPS = {"baffle": 820, "dock": 460, "stairs": 780, "bar": 350}
GOAL_SPEED = {"baffle": 0.58, "dock": 0.38, "stairs": 0.37, "bar": 0.91}
COMMAND_LIMIT = np.array([1.32, 0.38, 0.95])


class CourseEnv(gym.Env):
    def __init__(self, *, dense=False):
        super().__init__()
        self.dense = dense
        self.policy = Policy.load(POLICY)
        self.simulators = {}
        self.last = np.zeros(7, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (7,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (69,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        trial = options["trial"] if options and "trial" in options else sample_course(self.np_random)
        geometry = options.get("geometry") if options else None
        self.trial = trial
        self.kind = "bar" if trial.kind.startswith("bar") else trial.kind
        key = (trial.kind, trial.level, trial.side, geometry)
        if key not in self.simulators:
            model, layout = make_scene(*key)
            sim = ContactSimulator(self.policy, model)
            base_mass = float(model.body("trunk").mass[0])
            base_inertia = model.body("trunk").inertia.copy()
            self.simulators[key] = (sim, layout, base_mass, base_inertia)
        self.sim, self.layout, base_mass, base_inertia = self.simulators[key]
        if getattr(self, "go1_limits", False):
            self.sim.enable_go1_limits()
            self.sim.limit_clips = 0
        if getattr(self, "audit_limits", False):
            self.sim.start_limit_audit()
        if getattr(self, "servo_profile", None) is not None:
            self.sim.configure_servo(self.servo_profile)
        model = self.sim.model
        for geom in (*self.sim.surfaces, *self.sim.baffles, *self.sim.bars):
            model.geom_friction[geom, 0] = trial.friction
        trunk = model.body("trunk")
        trunk.mass[:] = base_mass + trial.payload_kg
        trunk.inertia[:] = base_inertia * (1.0 + trial.payload_kg / base_mass)
        mujoco.mj_setConst(model, self.sim.data)
        self.trunk = trunk.id
        self.path = np.asarray(self.layout.route)
        self.path_index = 0
        self.step_count = 0
        self.max_steps = MAX_STEPS[self.kind]
        self.peak_tilt = 0.0
        self.had_stair_contact = False
        self.last.fill(0.0)
        self.judge = CourseJudge(self.kind)
        qpos = np.array(self.policy.spec["default_qpos"], dtype=float)
        qpos[1] = trial.start_y
        qpos[3:7] = (np.cos(trial.start_yaw / 2), 0, 0, np.sin(trial.start_yaw / 2))
        self.sim.reset(qpos=qpos)
        self.sim.air_ticks = 0
        for _ in range(15):
            self.sim.step(command=(0.0, 0.0, 0.0))
        return self._observation(), {}

    def _kinematics(self):
        data = self.sim.data
        rotation = data.xmat[self.trunk].reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        cos, sin = np.cos(yaw), np.sin(yaw)
        to_body = np.array([[cos, sin], [-sin, cos]])
        return data.qpos[:2], rotation, float(yaw), to_body

    def _reference(self, xy, yaw, to_body):
        world_delta = self.path[self.path_index] - xy
        target_yaw = self.layout.exit_yaw if self.path_index > 0 else 0.0
        yaw_error = (target_yaw - yaw + np.pi) % (2.0 * np.pi) - np.pi
        desired_xy = np.clip(1.85 * (to_body @ world_delta),
                             [-GOAL_SPEED[self.kind], -0.28], [GOAL_SPEED[self.kind], 0.28])
        if self.kind == "stairs" and self.path_index > 0:
            # Finish most of the turn while still on the upper platform.
            desired_xy *= np.clip(1.0 - abs(yaw_error) / 0.90, 0.0, 1.0)
            if abs(yaw_error) > 0.32:
                center = self.path[0] - xy
                desired_xy = np.clip(to_body @ center, -0.18, 0.18)
        if self.kind == "dock" and np.linalg.norm(world_delta) < 0.022:
            desired_xy.fill(0.0)
        return np.array([*desired_xy, np.clip(2.45 * yaw_error, -0.79, 0.79)], dtype=np.float32)

    def _surface_height(self, feet_xy):
        if self.kind == "stairs":
            distances = np.abs(feet_xy - (1.05, 0.0)).max(axis=1)
            return self.layout.riser * (distances[:, None] < np.array(self.layout.stair_halves)).sum(axis=1)
        if self.kind == "bar":
            return self.layout.bar_height * (np.abs(feet_xy[:, 0] - self.layout.bar_x) < 0.026)
        return np.zeros(4)

    def _observation(self):
        xy, _, yaw, to_body = self._kinematics()
        reference = self._reference(xy, yaw, to_body)
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        ahead = feet + to_body.T @ np.array([0.093, 0.0])
        rise = self._surface_height(ahead) - self._surface_height(feet)
        status = np.array([
            (KINDS.index(self.trial.kind) == i) for i in range(len(KINDS))
        ], dtype=np.float32)
        goal = np.clip(to_body @ (self.path[self.path_index] - xy), -2.0, 2.0)
        obstacle_distance = self.layout.bar_x - xy[0] if self.kind == "bar" else self.layout.entry_x - xy[0]
        # Keep the first 51 features in the round-one controller order.
        features = np.concatenate((
            self.sim.observe(reference), self.last[:3], goal, status, rise * 8.0,
            self.last[3:], [obstacle_distance, self.path_index / 4.0, self.judge.holding_ticks / 25.0],
        ))
        return features.astype(np.float32)

    def _actuate(self, action, xy, yaw, to_body):
        reference = self._reference(xy, yaw, to_body)
        scale = 0.60 if np.linalg.norm(reference) < 0.025 else 1.0
        command = np.clip(reference + scale * RESIDUAL_LIMIT * action[:3], -COMMAND_LIMIT, COMMAND_LIMIT)
        if self.kind in ("bar", "stairs"):
            joints = self.policy.action(self.sim.observe(command)).reshape(4, 3)
            lift = action[3:] * 0.70
            joints[:, 1] += 0.47 * lift
            joints[:, 2] -= lift
            self.sim.step(command=command, action=np.clip(joints.ravel(), -1.0, 1.0))
        else:
            self.sim.step(command=command)
        return reference

    def _dock_margin(self):
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        remaining = self.layout.dock_half - np.abs(feet - self.path[-1])
        return float(np.clip(remaining.min() - FOOT_RADIUS, -0.24, 0.045))

    def _update_judge(self, xy, yaw, velocity, failed):
        sim = self.sim
        feet = sim.data.geom_xpos[sim.feet_ids, :2]
        gate = 0
        finished = False
        holding = False
        airborne = False
        if self.kind == "dock":
            inside = all_feet_inside(feet, self.path[-1], self.layout.dock_half, FOOT_RADIUS)
            holding = inside and np.linalg.norm(velocity[:2]) < 0.058 and abs(velocity[2]) < 0.14
        else:
            side = self.trial.side if self.layout.exit_axis == 1 else 1
            projected = feet[:, self.layout.exit_axis] * side
            in_front = self.kind != "stairs" or abs(xy[1]) < self.layout.stair_halves[0] - 0.08
            if self.judge.gates == 0 and xy[0] >= self.layout.entry_x and in_front and abs(yaw) <= 0.65:
                gate = 1
            finished = bool(np.min(projected) > self.layout.exit_plane)
            if self.kind == "baffle":
                finished &= self.path_index >= len(self.path) - 1
            if self.kind == "bar":
                finished &= self.sim.air_ticks == 0 and abs(xy[1]) <= 0.40
                airborne = self.sim.airborne and abs(xy[0] - self.layout.bar_x) < 0.29
            if self.kind == "stairs" and self.layout.exit_axis == 1:
                finished &= self.path_index == 1 and abs(yaw - self.layout.exit_yaw) < 0.66
            if self.judge.gates == 1 and finished:
                gate = 2
        self.judge.update(
            gate=gate, crossed=finished, finished=finished, holding=holding,
            fallen=failed, second_feet=sim.second_feet, top_feet=sim.top_feet,
            baffle_contacts=sim.touched_baffles, bar_contacts=sim.touched_bars,
            airborne=airborne,
        )
        return bool(finished)

    def step(self, action):
        bounds = getattr(self, "motor_space", self.action_space)
        action = np.clip(action, bounds.low, bounds.high).astype(np.float32)
        xy, _, yaw, to_body = self._kinematics()
        goal = self.path[self.path_index]
        old_distance = np.linalg.norm(xy - goal)
        old_top = len(self.judge.top_feet)
        old_second = len(self.judge.second_feet | self.judge.top_feet)
        old_airborne = self.judge.airborne
        old_margin = self._dock_margin() if self.kind == "dock" and self.dense else 0.0
        reference = self._actuate(action, xy, yaw, to_body)
        self.step_count += 1
        xy, rotation, yaw, _ = self._kinematics()
        data = self.sim.data
        body_velocity = (rotation.T @ data.qvel[:3])[:2]
        velocity = np.array([*body_velocity, data.qvel[5]])
        up = np.clip(rotation[2, 2], -1.0, 1.0)
        self.peak_tilt = max(self.peak_tilt, float(np.degrees(np.arccos(up))))
        self.had_stair_contact |= self.sim.body_stair
        numeric = not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()) or np.any(data.warning.number)
        stairs_off_side = self.kind == "stairs" and (
            abs(xy[1]) > self.layout.stair_halves[0] + 0.04 and self.path_index == 0
            or self.path_index > 0 and abs(xy[0] - 1.05) > self.layout.stair_halves[0] + 0.04
        )
        bar_outside = self.kind == "bar" and abs(xy[1]) > 0.42
        off_course = bool(stairs_off_side or bar_outside)
        fallen = bool(up < 0.65 or data.qpos[2] < 0.15 or self.sim.hard_floor)
        failed = bool(numeric or fallen or off_course)
        distance = float(np.linalg.norm(xy - goal))
        waypoint_reached = distance < (0.075 if self.kind == "stairs" else 0.100)
        if waypoint_reached and self.path_index < len(self.path) - 1:
            self.path_index += 1
        finished = self._update_judge(xy, yaw, velocity, failed)
        contact_failure = bool(self.sim.touched_baffles or self.sim.touched_bars)
        terminated = bool(failed or contact_failure or finished or self.judge.score > 0)
        truncated = self.step_count >= self.max_steps and not terminated
        score = self.judge.score
        error = (reference - velocity) / ERROR_SCALE
        components = {
            "track": -0.026 * float(np.tanh(error @ error)) if not numeric else 0.0,
            "time": -0.012,
            "smooth": -0.008 * float(np.mean((action - self.last) ** 2)),
            "effort": -0.004 * float(np.mean(action ** 2)),
            "terminal_score": 10.0 * score / MAX_POINTS[self.kind] if terminated else 0.0,
            "failure": -(10.0 + 0.043 * (self.max_steps - self.step_count)) if failed or contact_failure else 0.0,
            "progress": 0.0,
            "foot_events": 0.0,
            "hold": 0.0,
            "dock_margin": 0.0,
        }
        if self.dense and not numeric:
            components["progress"] = 10.0 * float(np.clip(old_distance - distance, -0.04, 0.04))
            components["foot_events"] = (
                0.65 * (len(self.judge.top_feet) - old_top)
                + 0.30 * (len(self.judge.second_feet | self.judge.top_feet) - old_second)
                + 1.6 * (self.judge.airborne and not old_airborne)
            )
            if self.judge.holding_ticks:
                components["hold"] = 0.07
            if self.kind == "dock":
                components["dock_margin"] = 18.0 * (self._dock_margin() - old_margin)
        self.last[:] = action
        info = {
            "kind": self.trial.kind, "score": score, "finished": finished,
            "timeout": truncated, "leg_floor_contact": self.sim.leg_floor,
            "fallen": fallen, "off_course": off_course, "numeric_failure": bool(numeric),
            "baffle_contacts": len(self.judge.baffle_contacts),
            "bar_contacts": len(self.judge.bar_contacts),
            "bar_airborne": bool(self.judge.airborne),
            "stairs_top_feet": len(self.judge.top_feet),
            "stairs_level2_or_top_feet": len(self.judge.second_feet | self.judge.top_feet),
            "stairs_body_contact": self.had_stair_contact,
            "dock_hold_ticks": self.judge.holding_ticks,
            "goal_error_m": float(np.linalg.norm(xy - self.path[-1])) if not numeric else None,
            "peak_tilt_deg": self.peak_tilt,
            "reward_components": components,
        }
        obs = np.zeros(self.observation_space.shape, dtype=np.float32) if numeric else self._observation()
        return obs, float(sum(components.values())), terminated, truncated, info
