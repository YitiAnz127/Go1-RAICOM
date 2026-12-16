"""Live 12-joint Go1 stair traversal, with no training library or recorded poses.

Run a fresh MuJoCo simulation with approach, sequential leg transfer, turn,
descent and one second of settling. The state, delay queue and limit monitors
are continuous. The top and exit judge is the same one used for training.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
from functools import lru_cache
import argparse
import hashlib
import json
import math
from types import SimpleNamespace

import mujoco
import numpy as np
from gymnasium import spaces

from course_env import CourseEnv, COMMAND_LIMIT, MAX_STEPS
from course_scene import CourseTrial, SceneGeometry, ContactSimulator, make_scene
from inspection_env import POLICY, RESIDUAL_LIMIT
from joint_data import JointCase, TRAIN_SEED
from src import ROOT
from src.resources import settings
from stair_actors import DEFAULT, load
from stair_balance_control import BalancedSupport, RearClearance, center_turn, clear_riser
from stair_support import SupportGait
from vendor.weeble.eval.sim import Policy

PACK = ROOT / settings().get("stair_walk","runs/stair_1214/walk.json")
GAIT = POLICY.with_name("go1-walk-rough-s0.json")
OFFSETS = np.array(((-.04, 0.), (.055, 0.), (.12, 0.), (.17, 0.)))
HEIGHTS_MM = (48, 56, 64, 73, 82, 90)
DT = .02


@lru_cache(maxsize=1)
def gait():
    return Policy.load(GAIT)


def scene(seed, stress):
    """Reproducible full starts. Every height and both turn sides can be sampled."""
    rng = np.random.default_rng(int(seed))
    level = int(rng.integers(3 if stress else 0, len(HEIGHTS_MM)))
    side = int(rng.choice((-1, 1)))
    height = HEIGHTS_MM[level] * .001
    geometry = SceneGeometry(height,
        float(rng.choice((.526, .551, .575, .617) if stress else (.539, .570, .602))),
        float(rng.choice((.114, .127, .139, .148) if stress else (.119, .132, .142))), True)

    def rnd(a, b):
        return float(rng.uniform(a, b))

    trial = CourseTrial("stairs", level, side,
        rnd(.41, .67) if stress else rnd(.53, 1.12),
        rnd(.78, 1.30) if stress else rnd(.04, 1.1),
        rnd(-.125, .125) if stress else rnd(-.11, .11),
        rnd(-.235, .235) if stress else rnd(-.205, .205))
    case = JointCase(f"walk-{seed}", 2, trial, geometry, height_bias=rnd(-.008, .008), height_noise=.005)
    bias = (rnd(-.013, .013), rnd(-.013, .013), rnd(-.004, .004))
    return {"case": case.to_json(), "delay": 1 if stress else int(rng.integers(2)),
            "bias": bias if stress or rng.random() < .5 else (0., 0., 0.)}


def select(config, g, bias, lag):
    """Deployment inputs for the optional regularized selector match stair_adapt.choose."""
    plan = config["approach"]
    delayed = config.get("delayed_ascent")
    if delayed and lag and g.height+bias[2]>=delayed["min_rise"]:
        plan=dict(plan,**delayed["params"])
    direct = config.get("direct_ascent")
    if direct and not lag and g.height+bias[2]>=direct["min_rise"]:
        plan=dict(plan,**direct["params"])
    selector = plan.get("selector")
    if selector is None:
        return SimpleNamespace(**plan)
    coef = np.asarray(selector["coefficients"], float)
    if coef.shape != (len(selector["plans"]), 7) or not np.isfinite(coef).all():
        raise ValueError("Malformed stair selection coefficients")
    h = (g.height + bias[2] - .072) / .022
    t = (g.tread - .130) / .017
    w = (g.outer - 2 * g.tread - .30) / .065
    latency = 2. * min(1, int(lag)) - 1.
    x = np.clip(np.array([1., h, t, w, latency, h * latency, h * t]), -2., 2.)
    quality = coef @ x
    k = int(np.argmax(quality))
    if quality[k] - quality[0] <= selector["margin"]:
        k = 0
    return SimpleNamespace(**selector["plans"][k])


def select_descent(config, geometry, bias, lag, side=None):
    """Freeze one policy at registration, before observing any outcome."""
    if side is not None and config.get("compact_descent"):
        from compact_turn import compact_choice
        compact=compact_choice(config,geometry,bias,lag,side)
        if compact is not None:return compact
    low=config.get("shallow_descent")
    if not lag and low and geometry.height+bias[2]<low["max_rise"]:
        return low
    return config.get("descent_by_delay",{}).get(str(lag),config.get("descent"))


class ContactAudit(ContactSimulator):
    def __init__(self, policy, model):
        super().__init__(policy, model)
        self.impulse = self.peak = 0.
        self.parts = Counter()
        self.force = np.zeros(6)
        self.collision = False

    def audit_substep(self):
        super().audit_substep()
        for i, ct in enumerate(self.data.contact):
            if ct.efc_address < 0:
                continue
            a, b = int(ct.geom1), int(ct.geom2)
            if b in self.stairs:
                a, b = b, a
            if a not in self.stairs or b in self.feet:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, self.force)
            force = max(0., float(self.force[0]))
            self.peak = max(self.peak, force)
            self.impulse += force * self.model.opt.timestep
            self.parts[self.model.body(self.model.geom_bodyid[b]).name] += 1
            self.collision |= b in self.trunk_geoms


class StairWalk(CourseEnv):
    """Controller for one registered three-level stair, including a possible one-tick lag."""
    go1_limits = audit_limits = True

    def __init__(self, entry, config, *, scene_factory=make_scene):
        super().__init__(dense=True)
        self.case = JointCase.from_json(entry["case"])
        self.bias = tuple(entry["bias"])
        self.lag = int(entry["delay"])
        if self.lag not in (0, 1):
            raise ValueError("Only zero or one queued tick is supported")
        self.option = p = select(config, self.case.geometry, self.bias, self.lag)
        self.summit = config.get("summit")
        self.finish_ticks = config.get("finish_support" if self.lag else "direct_finish_support",0)
        self.finish_since = None
        self.registered = np.zeros(4,bool)
        self.corner = RearClearance(**config["corner"]) if config.get("corner") else None
        self.supporting = False
        self.servo_profile = config["servo"]
        self.ascent = SupportGait(stride=p.stride, shift_fraction=p.centre, shift_ticks=p.shift,
            swing_ticks=p.swing, settle_ticks=p.settle, clearance=p.clearance, body_height=p.height,
            lean=p.lean, damping=p.damping, swing_ik=p.weight, footprint=p.footprint,
            pitch_limit=config["pitch_limit"], handoff_blend=p.blend,
            traction=getattr(p,"traction",.60))
        self.turn_rate = config["turn_rate"]
        self.actor = load()
        self.policy = gait()
        self.last = np.zeros(12, dtype=np.float32)
        self.motor_space = spaces.Box(-2., 2., (12,), dtype=np.float32)
        self.previous_speed = np.zeros(3, np.float32)
        self.skill = np.zeros(8, np.float32)
        self.pending = deque()
        self.active = self.retired = self.on_top = False
        self.handoff_tick = self.final_support = self.controller = None
        self.down_ticks = 0
        self.turn_at = None
        self.phase = "approach"
        t = self.case.trial
        key = ("stairs", t.level, t.side, self.case.geometry)
        model, layout = scene_factory(*key)
        if (model.nq, model.nv, model.nu) != (19, 18, 12):
            raise ValueError("Expected a standard Go1 with 12 leg motors")
        s = ContactAudit(self.policy, model)
        mass = model.body("trunk").mass
        self.simulators[key] = s, layout, float(mass[0]), model.body("trunk").inertia.copy()
        self.nominal = self.estimate()
        super().reset(seed=TRAIN_SEED, options=dict(trial=t, geometry=self.case.geometry))
        # JointCourseEnv.reset samples the terrain input after CourseEnv.reset.
        # Preserve both reads so the complete height-noise sequence is paired.
        self.obs = self._observation()
        s.stair_geometry, s.stair_level, s.stair_side = self.case.geometry, t.level, t.side
        s.stair_goal = layout.route[-1]
        self.edge = None
        self.descent = None
        self.descent_gate = .52
        self.slip_threshold = 0.
        self.contact_before = np.full(4,-1)
        self.slip_sum = 0.
        self.slip_count = 0
        exit_setting=select_descent(config,self.case.geometry,self.bias,self.lag,self.trial.side)
        if exit_setting:
            from descent_policy import DescentController
            actor_type=DescentController
            if exit_setting.get("reflect"):
                from compact_turn import ReflectedTurn
                actor_type=ReflectedTurn
            self.descent=actor_type(self,exit_setting)
            self.descent_gate=exit_setting.get("angle",.52)
            self.slip_threshold=exit_setting.get("min_slip",0.)
        self.landing_preview = None
        if config.get("landing_preview"):
            from stair_shin import LandingPreview
            self.landing_preview=LandingPreview(self, **config["landing_preview"])
        if config.get("shin"):
            from stair_shin import ShinGuard, ShinPlan
            self.halves = np.asarray(layout.stair_halves) + t.side * self.bias[1]
            self.side, self.feet = t.side, self._feet(s)
            estimate = SimpleNamespace(sim=s, halves=self.halves,
                layout=SimpleNamespace(riser=layout.riser + self.bias[2]))
            guard = ShinPlan(**config["shin"])
            self.edge = ShinGuard(estimate, replace(guard, horizon=guard.horizon + .011 * self.lag))

    @staticmethod
    def _feet(s):
        return s.data.geom_xpos[s.feet_ids]

    def estimate(self):
        t = self.case.trial
        g = replace(self.case.geometry, height=self.case.geometry.height + self.bias[2])
        model, _ = make_scene("stairs", t.level, t.side, g)
        twin = ContactSimulator(self.policy, model)
        twin.start_limit_audit()
        twin.monitor_limits = False
        twin.configure_servo(self.servo_profile)
        twin.n_substeps = round(self.option.preview_ms / 1000. / self.servo_profile["dt"])
        # No sample ID, friction or actual carried mass enters the observer.
        for i in twin.surfaces:
            model.geom_friction[i, 0] = .74
            if i in twin.stairs:
                model.geom_pos[i, :2] += self.bias[:2]
        trunk = model.body("trunk")
        trunk.inertia[:] *= 1. + .56 / trunk.mass[0]
        trunk.mass[:] += .56
        mujoco.mj_setConst(model, twin.data)
        return twin

    def estimate_state(self, predicted):
        s, g = self.sim, self.nominal
        g.data.qpos[:] = s.data.qpos
        g.data.qvel[:] = s.data.qvel
        g.data.qacc_warmstart[:] = 0.
        g.data.time = s.data.time
        g.data.xfrc_applied[:] = 0.
        if predicted:
            target = self.pending[0]
            g.data.ctrl[:] = s.default_pose + target * np.float32(s.spec["control"]["action_scale"])
            g.physics_step()
            g.observation_last_action[:] = s.last_action
            g.last_action[:] = target
            g.command[:] = s.command
            if g.phase is not None:
                g.observation_phase[:] = s.phase
                g.phase[:] = s.phase
        else:
            g.data.ctrl[:] = s.data.ctrl
            mujoco.mj_forward(g.model, g.data)
            g.contact_levels = np.where(s.contact_levels >= 0, 0, -1)
        return g

    def _surface_height(self, xy):
        if self.bias == (0., 0., 0.):
            return super()._surface_height(xy)
        dx, dy, dh = self.bias
        n = super()._surface_height(xy - (dx, dy)) / self.layout.riser
        return n * (self.layout.riser + dh)

    def _reference(self, xy, yaw, to_body):
        v = super()._reference(xy, yaw, to_body)
        if self.path_index and self.on_top:
            err = (self.layout.exit_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            v[2] = np.clip(2.9 * err, -self.turn_rate, self.turn_rate)
            if abs(err) < self.option.turn_gate:
                v[:2] = np.clip(to_body @ (2.2 * (self.path[-1] - xy)),
                                [-.40, -.28], [self.option.down_speed, .28])
        if self.active:
            v[0] = np.clip(v[0] * (1. + .75 * self.skill[0]) + .09 * self.skill[0], -.5, 1.12)
            v[1] = np.clip(v[1] + .18 * self.skill[1], -.38, .38)
            v[2] = np.clip(v[2] + .43 * self.skill[2], -1.18, 1.18)
        return v

    def _command(self, v, xy, yaw, to_body):
        p = self.option
        if xy[0] < 1.08 and not self.path_index and abs(yaw) < .52:
            v[0] = min(COMMAND_LIMIT[0], v[0] + .12)
        if not self.path_index and self.controller is None and not self.retired:
            remaining = self.layout.entry_x + self.bias[0] - xy[0] - p.lead_m
            frac = float(np.clip(remaining / .12, 0., 1.))
            forward = p.near_speed + (p.approach - p.near_speed) * frac
            side = np.clip((self.bias[1] - xy[1]) * p.side_gain, -.19, .19)
            c, s = np.cos(yaw), np.sin(yaw)
            v[0], v[1] = c * forward + s * side, -s * forward + c * side
            v[2] = np.clip(-p.yaw_gain * yaw, -.55, .55)
        if self.active:
            error = (self.layout.exit_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            center_turn(v, p, self.trial.side, to_body, xy, self.sim.data.qvel[:2], self.bias, error)
        return v

    @staticmethod
    def _toe(q):
        return -.213 * (np.sin(q[:, 1]) + np.sin(q[:, 1] + q[:, 2]))

    def _motor_features(self):
        xy, _, yaw, to_body = self._kinematics()
        v = self._reference(xy, yaw, to_body)
        x = self.sim.observe(v)
        delta = self.actor("guide", np.concatenate((x, self.previous_speed)))
        cmd = np.clip(v + RESIDUAL_LIMIT * delta, -COMMAND_LIMIT, COMMAND_LIMIT)
        self.next_command = self._command(cmd, xy, yaw, to_body)
        self.next_speed, self.reference = delta, v
        state = self.sim.observe(self.next_command)
        base = self.policy.action(state)
        feet = self._feet(self.sim)[:, :2]
        floor = self._surface_height(feet)
        rise = np.maximum(self._surface_height(feet + to_body.T @ np.array([.09, 0.])) - floor, 0.)
        pose = (self.sim.default_pose + .5 * base).reshape(4, 3)
        swing = self._toe(pose) - self._toe(self.sim.data.qpos[7:].reshape(4, 3)) > .006
        lift = np.clip(np.where(swing, 1.25 * rise / .16, 0.), 0., .72)
        pose[:, 1] += .5 * lift
        pose[:, 2] -= lift
        target = np.clip(pose.ravel(), *self.sim.model.actuator_ctrlrange.T)
        anchor = np.clip((target - self.sim.default_pose) / .5, -2., 2.)
        probe = (feet[:, None, :] + OFFSETS[None, :, :] @ to_body).reshape(-1, 2)
        height = self._surface_height(probe).reshape(4, 4) - floor[:, None]
        height += self.case.height_bias
        if self.case.height_noise:
            height += self.np_random.normal(0, self.case.height_noise, height.shape)
        goal = np.clip(to_body @ (self.path[self.path_index] - xy), -2., 2.)
        misc = [*goal, np.sin(yaw), np.cos(yaw), np.clip(self.layout.entry_x - xy[0], -1.5, 1.5),
                self.layout.riser * 10., float(self.path_index > 0), 0.]
        return np.concatenate((state, height.ravel() * 10., misc, anchor, base)).astype(np.float32)

    def _observation(self):
        mode = "d" if self.path_index or self.retired else "a" if self.controller is None else "s"
        self.predicted = bool(self.pending and mode in self.option.phases)
        if not self.predicted:
            return self._motor_features()
        real = self.sim
        self.sim = self.estimate_state(True)
        try:
            return self._motor_features()
        finally:
            self.sim = real

    def _support(self):
        self.supporting = False
        if self.retired:
            return self.actor("joint", self.obs)
        obs = self.nominal if self.predicted else self.sim
        if self.controller is None:
            if obs.data.qpos[0] < self.layout.entry_x + self.bias[0] - self.option.lead_m:
                return self.actor("joint", self.obs)
            real = self.sim
            self.sim = self.nominal if self.predicted else self.estimate_state(False)
            try:
                if self.summit:
                    from stair_summit import SummitSupport, Summit
                    self.controller = SummitSupport(self, self.ascent, Summit(**self.summit))
                else:
                    self.controller = BalancedSupport(self, self.ascent)
            finally:
                self.sim = real
        if not self.predicted:
            self.estimate_state(False)
        if self.finish_ticks and self.handoff_tick is None:
            # Crossing the body waypoint can precede the last rear swing.
            # Continue the existing support sequence while the motor queue,
            # competition clock and contact audit all keep advancing.
            feet=self._feet(self.sim)
            inset=feet[:,:2]-[1.05+self.bias[0],self.bias[1]]
            inside=np.max(abs(inset),axis=1)<self.layout.stair_halves[-1]-.01
            level=3.*(self.layout.riser+self.bias[2])+.023
            self.registered|=(self.sim.contact_levels>=0)&inside&(abs(feet[:,2]-level)<.026)
            if self.path_index and not self.registered.all() and not self.controller.handoff:
                if self.finish_since is None:self.finish_since=self.step_count
                if self.step_count-self.finish_since<self.finish_ticks:
                    action=self.controller.action()
                    if action is not None:
                        self.supporting=True
                        self.phase="transfer"
                        self.final_support=action
                        return action
        if self.summit and self.path_index and self.handoff_tick is None:
            hold = self.controller.transition()
            if hold is not None:
                self.supporting = True
                self.final_support = hold
                self.phase = "transfer"
                return hold
        if self.handoff_tick is None and not self.path_index:
            action = self.controller.action()
            if action is not None:
                self.phase = "ascent"
                self.final_support = action
                return action
        self.phase = "transfer"
        if self.handoff_tick is None:
            self.handoff_tick = self.step_count
        alpha = min(1., (self.step_count - self.handoff_tick + 1) / max(1, self.option.blend))
        self.retired = alpha >= 1.
        gait_target = self.actor("joint", self.obs)
        if self.final_support is None:
            return gait_target
        return (1. - alpha) * self.final_support + alpha * gait_target

    def _exit_features(self):
        xy, rot, yaw, to_body = self._kinematics()
        d = self.sim.data
        feet = self._feet(self.sim)
        local = (feet - d.qpos[:3]) @ rot
        floor = self._surface_height(feet[:, :2])
        drop = floor - self._surface_height(feet[:, :2] + to_body.T @ np.array([.115, 0.]))
        side = self.trial.side
        error = (self.layout.exit_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
        aux = [np.sin(error), np.cos(error), xy[0] - 1.05, self.layout.exit_plane - side * xy[1],
               self.layout.riser * 8., side, (self.max_steps - self.step_count) / 780.]
        x = np.concatenate((rot[2], d.qvel[:6], local.ravel(), floor * 6., drop * 8.,
                            d.qpos[7:] - self.sim.default_pose, self.skill, aux,
                            self.sim.contact_levels / 3)).astype(np.float32)
        dx, dy, dh = self.bias
        x[51] -= dx
        x[52] += side * dy
        x[53] += 8. * dh
        return x

    def _begin_exit(self):
        self.active = True
        self.turn_at = self.step_count
        p = self.option
        profile = dict(self.servo_profile, margin=self.servo_profile["margin"] + p.extra_margin,
                       lead=p.exit_lead, spring=p.exit_spring)
        self.sim.configure_servo(profile)
        self.nominal.configure_servo(profile)
        self.nominal.n_substeps = round(p.preview_ms / 1000. / profile["dt"])

    @property
    def support_slip(self):
        return self.slip_sum/max(1,self.slip_count)

    def measure_support(self):
        # Only consecutive supporting contacts are useful. Exclude leg swings,
        # impacts and rolling of the 23 mm foot sphere at ordinary speed.
        s=self.sim
        for j,name in enumerate(("FR","FL","RR","RL")):
            level=s.contact_levels[j]
            if level<0 or level!=self.contact_before[j]:continue
            v=s.data.sensor(name+"_global_linvel").data
            if abs(v[2])>.09:continue
            tangent=math.hypot(v[0],v[1])
            self.slip_sum+=min(.34,max(0.,tangent-.055))
            self.slip_count+=1
        self.contact_before[:]=s.contact_levels

    def advance(self):
        if not self.active and self.controller is not None:
            self.measure_support()
        if self.path_index and self.retired and len(self.judge.top_feet) == 4 and not self.active:
            self._begin_exit()
        if self.active and self.descent is not None and self.support_slip>=self.slip_threshold:
            _,_,yaw,_=self._kinematics()
            if self.descent.started or abs(math.remainder(self.layout.exit_yaw-yaw,2.*math.pi)) < self.descent_gate:
                self.phase="descent"
                self.next_command,action=self.descent.step(self)
                self.reference=self.next_command
                self.next_speed=np.zeros(3,np.float32)
                self.obs,_,done,timeout,info=super().step(action)
                return done,timeout,info
        if self.active:
            if self.down_ticks % 3 == 0:
                old = self.skill.copy()
                self.skill += .68 * (self.actor("down", self._exit_features()) - self.skill)
                if np.any(self.skill != old):
                    self.obs = self._observation()
            self.down_ticks += 1
        if len(self.judge.top_feet) == 4:
            self.on_top = True
        action = self._support()
        if self.path_index and self.on_top and not self.supporting:
            s = self.nominal if self.predicted else self.sim
            f = self._feet(s)[:, :2]
            r = s.data.xmat[self.trunk].reshape(3, 3)
            yaw = np.arctan2(r[1, 0], r[0, 0])
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            floor = self._surface_height(f)
            drop = floor - self._surface_height(f + .105 * forward)
            high = max(0., floor[2:].mean() - floor[:2].mean())
            stretch = self.option.extension * np.clip(high / self.layout.riser, 0., 2.)
            change = np.r_[-np.repeat(stretch, 2), np.repeat(stretch * .8, 2)]
            change -= self.option.extension * .45 * np.clip(drop / self.layout.riser, 0., 1.)
            q = action.copy().reshape(4, 3)
            q[:, 1] += .50 * change
            q[:, 2] -= change
            action = np.clip(q.ravel(), -2., 2.)
        if self.active:
            self.phase = "turn" if self.trial.side * self.sim.data.qpos[1] < .165 else "descent"
            floor = self._surface_height(self._feet(self.sim)[:, :2])
            diff = np.clip((floor[2:].mean() - floor[:2].mean()) / self.layout.riser, 0., 2.)
            amount = np.repeat(self.skill[3:5], 2) * (.10 + .17 * diff)
            q = action.reshape(4, 3)
            q[:, 1] += .45 * amount + np.repeat(self.skill[5:7], 2) * .21
            q[:, 2] -= amount
            q[:, 0] += self.skill[7] * np.array([-1, 1, -1, 1]) * .17
        self.obs, _, done, timeout, info = super().step(action)
        return done, timeout, info

    def _actuate(self, action, xy, yaw, to_body):
        if self.active and not (self.descent and self.descent.started):
            error = (self.layout.exit_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
            if self.edge is not None:
                self.error = error
                self.R = self.sim.data.xmat[self.trunk].reshape(3, 3)
                self.feet = self._feet(self.sim)
                action = self.edge.correct(self, action)
            action = clear_riser(action, self.option, self.sim, self.layout, self.trial.side,
                                 self.bias, error, self.lag)
            if self.corner is not None:
                action = self.corner.apply(action, self.sim, self.layout, self.trial.side,
                                           self.bias, error, self.lag)
            if self.landing_preview is not None:
                action = self.landing_preview.correct(self,action,error)
        self.pending.append(action.copy())
        delayed = self.pending[0] if len(self.pending) <= self.lag else self.pending.popleft()
        self.applied = tuple(map(float, self.next_command))
        self.sim.step(command=self.next_command, action=delayed)
        self.previous_speed[:] = self.next_speed
        return self.reference


def _within_limits(s):
    return not s.angle_excess and not s.rate_excess and s.peak_effort <= 1.00001


def run_entry(entry, config, *, capture=None, seconds=20.):
    """One uninterrupted rollout, including 50 independent post-exit ticks."""
    if not math.isfinite(seconds) or seconds <= 0.:
        raise ValueError("Expected a finite positive runtime")
    budget = min(MAX_STEPS["stairs"] + 50, math.floor(seconds / DT + 1.e-8))
    env = StairWalk(entry, config)
    s = env.sim
    if capture is not None:
        capture.open(s)
    t0 = float(s.data.time)
    done = timed_out = fallen = False
    info = {}
    phases = Counter()
    while env.step_count < budget:
        done, timed_out, info = env.advance()
        phases[env.phase] += 1
        if capture is not None:
            capture.capture(s, env.phase, env.applied)
        if info["numeric_failure"]:
            raise FloatingPointError("Non-finite Go1 stair trajectory")
        if done or timed_out:
            break
    score = int(info.get("score", 0))
    passed = score == 30
    strict = passed and _within_limits(s)
    fallen = bool(info.get("fallen", False))
    original = dict(passed=passed, strict=bool(strict), fallen=fallen, speed_ticks=int(s.rate_excess),
                    angle_ticks=int(s.angle_excess), ticks=s.audit_steps, entered_turn=env.turn_at is not None,
                    turn_tick=env.turn_at, steps=env.step_count, phase=env.phase)
    up = float(s.data.xmat[env.trunk, 8])
    travel = 0.
    speeds = []
    peak_tilt = float(env.peak_tilt)
    if passed:
        start_xy = s.data.qpos[:2].copy()
        state = s.data.xmat[env.trunk].reshape(3, 3)
        start = np.clip(np.r_[state[:, :2].T @ s.data.qvel[:3], s.data.qvel[5]],
                        [-.15, -.15, -.40], [.44, .15, .40]).astype(np.float32)
        for i in range(min(50, budget - env.step_count)):
            cmd = start * max(0., 1. - (i + 1) / 12.)
            env.pending.append(s.policy.action(s.observe(cmd)))
            s.step(command=cmd, action=env.pending.popleft())
            if not np.isfinite(s.data.qpos).all() or np.any(s.data.warning.number):
                raise FloatingPointError("Non-finite Go1 settling trajectory")
            up = float(s.data.xmat[env.trunk, 8])
            peak_tilt = max(peak_tilt, float(np.degrees(np.arccos(np.clip(up, -1., 1.)))))
            travel = max(travel, float(np.linalg.norm(s.data.qpos[:2] - start_xy)))
            speeds.append(float(np.linalg.norm(s.data.qvel[:2])))
            phases["settle"] += 1
            if capture is not None:
                capture.capture(s, "settle", tuple(map(float, cmd)))
            if up < .65 or s.hard_floor or s.data.qpos[2] < .15:
                fallen = True
                break
    speed = float(np.mean(speeds[-10:])) if speeds else None
    stable = bool(strict and _within_limits(s) and len(speeds) == 50 and not fallen
                  and speed <= .14 and up >= .90)
    elapsed = round(float(s.data.time) - t0, 8)
    count = env.step_count + len(speeds)
    if abs(elapsed - DT * count) > 1.e-6 or s.audit_steps != (count + 15) * 10:
        raise RuntimeError("Stair trajectory timebase changed")
    timeout = bool(timed_out or ((not done or (passed and len(speeds) != 50))
                                and not fallen and count >= budget))
    return dict(case_id=env.case.case_id, revision=config["revision"], reached=bool(info.get("finished", False)),
                score=score, passed=passed, strict=bool(strict), stable=stable, clean=stable and not s.parts,
                fallen=fallen, collision=bool(s.collision or s.hard_floor), timeout=timeout,
                off_course=bool(info.get("off_course", False)), top_feet=len(env.judge.top_feet),
                lag_ms=20 * env.lag, height_mm=round(env.layout.riser * 1000, 3), side=env.trial.side,
                friction=env.trial.friction, payload_kg=env.trial.payload_kg,
                elapsed=elapsed, phases=dict(phases), end_speed=speed, coast=travel,
                peak_tilt_deg=peak_tilt, angle_ticks=int(s.angle_excess), speed_ticks=int(s.rate_excess),
                peak_speed_ratio=float(s.peak_rate), peak_effort_ratio=float(s.peak_effort),
                before_hold=original, audit_ticks=s.audit_steps, peak_N=s.peak, impulse_Ns=s.impulse, contacts=dict(s.parts),
                preview_actions=env.landing_preview.changes if env.landing_preview else 0,
                learned_descent=bool(env.descent and env.descent.started),
                support_slip=env.support_slip,support_count=env.slip_count,
                x=float(s.data.qpos[0]), y=float(s.data.qpos[1]))


def run_case(seed, stress=False, capture=None, seconds=20.):
    """Draw a layout and simulate every step. Does not read any reference trajectories."""
    entry = scene(seed, stress)
    config = json.loads(PACK.read_text(encoding="utf8"))
    if hashlib.sha256(DEFAULT.read_bytes()).hexdigest() != config["actor_sha256"]:
        raise ValueError("The deployed stair actor differs from the evaluated file")
    return dict(seed=int(seed), stress=bool(stress),
                **run_entry(entry, config, capture=capture, seconds=seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=186701)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--seconds", type=float, default=20.)
    args = parser.parse_args()
    print(json.dumps(run_case(args.seed, args.stress, seconds=args.seconds), allow_nan=False))
