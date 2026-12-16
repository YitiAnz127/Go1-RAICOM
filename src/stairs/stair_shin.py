"""Predict calf clearance over registered stair corners on the Go1.

This controller consumes the nominal kinematic observer, its estimated contact
flags and pending joint commands. Scoring contacts and forces are never inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import copy

import mujoco
import numpy as np

from course_scene import FOOT_NAMES

# Two calf capsules in the public Go1 model, expressed in the calf frame.
# Radius is 10 mm. Deployment tests verify all three endpoints against the XML.
CALF = np.array(((0., 0., 0.), (.020, 0., -.130), (0., 0., -.200)))
RADIUS = .010


@dataclass(frozen=True)
class ShinPlan:
    horizon: float = .030
    command_blend: float = .30
    margin: float = .017
    gain: float = 1.45
    action_cap: float = .32
    front_gain: float = .65
    yaw_gate: float = .48
    bend: float = .0
    damping: float = .0
    residual_mix: float = 1.
    max_tilt: float = .62


def segment_gap(start, end, corner):
    """Signed projected clearance from one calf axis line to a tread corner.

    In the descending plane the leg typically slopes down and forwards.
    Return the nearest fraction and outward unit vector as well as the gap.
    The leg radius is removed from the clearance, in metres.
    """
    x0, z0 = start[0] - corner[0], start[1] - corner[1]
    dx, dz = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dz * dz
    u = min(1., max(0., -(x0 * dx + z0 * dz) / max(1.e-10, length2)))
    x, z = x0 + u * dx, z0 + u * dz
    nx, nz = max(0., x), max(0., z)
    d = math.hypot(nx, nz)
    if d > 1.e-8:
        return d - RADIUS, u, nx / d, nz / d
    # A corner under the predicted capsule needs an outward correction.
    if dx > 0. and dz < 0. and length2 > 1.e-10:
        length = math.sqrt(length2)
        nx, nz = -dz / length, dx / length
    elif x >= z:
        nx, nz = 1., 0.
    else:
        nx, nz = 0., 1.
    return nx * x + nz * z - RADIUS, u, nx, nz


class ShinGuard:
    """One regularized Cartesian correction for the nearest threatened segment."""

    def __init__(self, ctrl, settings):
        self.cfg = settings
        self.model = model = ctrl.sim.model
        if model.nv != 18 or model.nq != 19:
            raise ValueError("Use the 12-axis nominal leg observer for clearance estimation")
        self.bones = [model.body(n + "_calf").id for n in FOOT_NAMES]
        self.corners = [(edge, (k + 1) * ctrl.layout.riser) for k, edge in enumerate(ctrl.halves)]
        self.jac = np.empty((3, 3, 18))
        self.events = 0
        self.max_correction = 0.

    def _leg(self, ctrl, j, target):
        p = self.cfg
        d = ctrl.sim.data
        body = self.bones[j]
        xyz = CALF @ d.xmat[body].reshape(3, 3).T + d.xpos[body]
        for k, point in enumerate(xyz):
            mujoco.mj_jac(self.model, d, self.jac[k], None, point, body)
        sl = slice(6 + 3 * j, 9 + 3 * j)
        v = self.jac @ d.qvel
        delta = p.horizon * v
        # Short bounded interpolation of the current command in joint space.
        if p.command_blend:
            q = d.qpos[7 + 3 * j:10 + 3 * j]
            endpoint = np.clip(target - q, -.36, .36)
            delta += p.command_blend * (self.jac[:, :, sl] @ (endpoint - p.horizon * d.qvel[sl]))
        pose = xyz[:, 1:] + delta[:, 1:]
        pose[:, 0] *= ctrl.side
        worst = p.margin
        hit = None
        for corner in self.corners:
            if not corner[0] - .025 < pose[-1, 0] < corner[0] + .255:
                continue
            if pose[-1, 1] > corner[1] + p.margin + .035:
                continue
            for k in (0, 1):
                gap, u, x, z = segment_gap(pose[k], pose[k + 1], corner)
                if gap < worst:
                    worst, hit = gap, (k, u, x, z)
        if hit is None:
            return None
        k, u, x, z = hit
        normal = np.array((0., x * ctrl.side, z))
        velocity = float(normal @ ((1. - u) * v[k] + u * v[k + 1]))
        if velocity > .18 and worst > .0:
            return None
        jac = ((1. - u) * self.jac[k] + u * self.jac[k + 1])[:, sl]
        gradient = normal @ jac
        gradient[0] *= .30
        correction = p.gain * (p.margin - worst) + p.damping * min(1.75, max(0., -velocity))
        # One projected least-squares step. Convert radians to normalized actions.
        change = gradient * (2. * correction / (float(gradient @ gradient) + .005))
        blend = min(1., max(0., (p.margin - worst) / .035))
        if p.residual_mix < 1.:
            bias = np.array((0., -.18, -.31 + .15 * p.bend))
            change = p.residual_mix * change + (1. - p.residual_mix) * blend * bias
        change[1] += .5 * p.bend * blend
        change[2] -= p.bend * blend
        gain = p.front_gain if j < 2 else 1.
        return np.clip(gain * change, -p.action_cap, p.action_cap)

    def correct(self, ctrl, action):
        p = self.cfg
        if abs(ctrl.error) > p.yaw_gate or ctrl.R[2, 2] < math.cos(p.max_tilt):
            return action
        q = action.reshape(4, 3)
        target = (ctrl.sim.default_pose + .5 * action).reshape(4, 3)
        result = q.copy()
        for j, point in enumerate(ctrl.feet):
            if ctrl.sim.contact_levels[j] >= 0 or (j < 2 and not p.front_gain):
                continue
            u = point[1] * ctrl.side
            if not ctrl.halves[-1] - .12 < u < ctrl.halves[0] + .26:
                continue
            change = self._leg(ctrl, j, target[j])
            if change is not None:
                self.events += 1
                self.max_correction = max(self.max_correction, float(np.max(np.abs(change))))
                result[j] += change
        return np.clip(result.ravel(), -2., 2.)


class LandingPreview:
    """Test a held position target on the registered, nominal robot only.

    Contact predictions never read the scored robot's force, surface material,
    hidden payload or future trajectory. A pending motor tick executes first.
    """
    def __init__(self, env, *, horizon=20, trigger=60., margin=.0, advance=.24,
                 bend=.19, cost=4., stance=False):
        self.horizon=horizon
        self.trigger=trigger
        self.advance=advance
        self.bend=bend
        self.cost=cost
        self.stance=stance
        self.shadow=copy.copy(env.nominal)
        self.shadow.data=copy.copy(env.nominal.data)
        self.shadow.configure_servo(dict(env.servo_profile,
            margin=env.servo_profile["margin"]+env.option.extra_margin,
            lead=env.option.exit_lead,spring=env.option.exit_spring))
        m=self.shadow.model
        self.top=m.geom("stair_3").id
        self.height=3.*(env.layout.riser+env.bias[2])+margin
        self.side=env.trial.side
        self.edge=env.layout.stair_halves[-1]+self.side*env.bias[1]
        self.wrench=np.empty(6)
        self.rear={i:(2 if m.body(m.geom_bodyid[i]).name=="RR_calf" else 3)
                   for i in range(m.ngeom) if m.geom_type[i]==mujoco.mjtGeom.mjGEOM_CAPSULE
                   and m.body(m.geom_bodyid[i]).name in ("RR_calf","RL_calf")}
        self.changes=0

    def predict(self, state, action, ticks):
        sim=self.shadow
        m=sim.model
        d=sim.data=copy.copy(state)
        target=np.clip(sim.default_pose+.5*action,*sim.command_limits.T)
        peak=0.
        risk=None
        for _ in range(ticks):
            sim.guard_substep(target)
            mujoco.mj_step(m,d)
            for i,ct in enumerate(d.contact):
                if ct.efc_address<0:continue
                a,b=ct.geom
                if b==self.top:a,b=b,a
                if a!=self.top or b not in self.rear:continue
                mujoco.mj_contactForce(m,d,i,self.wrench)
                if self.wrench[0]>peak:
                    peak=float(self.wrench[0])
                    risk=self.rear[b]
        if (not np.isfinite(d.qpos).all() or np.any(d.warning.number) or
                (np.abs(d.qvel[6:])>sim.max_rate).any()):
            return math.inf,None
        return peak,risk

    def correct(self, env, action, error):
        real=env.sim
        if abs(error)>.53 or real.data.xmat[env.trunk,8]<.84:
            return action
        feet=real.data.geom_xpos[real.feet_ids[2:]]
        near=np.abs(self.side*feet[:,1]-self.edge)<.126
        if not np.any(near & (feet[:,2]<self.height+.105)):
            return action
        d=self.shadow.data
        mujoco.mj_resetData(self.shadow.model,d)
        d.qpos[:]=real.data.qpos
        d.qvel[:]=real.data.qvel
        if env.lag and env.pending:
            self.predict(d,env.pending[0],self.shadow.n_substeps)
            d=self.shadow.data
        peak,j=self.predict(d,action,self.horizon)
        if peak<self.trigger or j is None or (not self.stance and real.contact_levels[j]>=0):
            return action
        best=peak
        result=action
        for amount in (.55,1.,1.5):
            q=action.reshape(4,3).copy()
            q[j,1]+=amount*(.5*self.bend-self.advance)
            q[j,2]-=amount*self.bend
            candidate=np.clip(q.ravel(),-2.,2.)
            score,_=self.predict(d,candidate,self.horizon)
            score+=self.cost*amount**2
            if score<best:
                best,result=score,candidate
                if score<=self.cost:break
        self.changes+=int(result is not action)
        return result
