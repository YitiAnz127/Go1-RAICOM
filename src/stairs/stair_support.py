"""Shared inverse kinematics and support solver for the Go1 stair controllers.

This module has no training, model-loading or hardware dependencies.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from course_scene import FOOT_NAMES, FOOT_RADIUS


def leg_ik(point, lateral, thigh, calf):
    """Solve normalized Go1 leg geometry in the hip frame, in joint radians."""
    x, y, z = point
    sagittal_z = -np.sqrt(max(1e-8, y*y + z*z - lateral*lateral))
    abduction = (np.arctan2(z, y) - np.arctan2(sagittal_z, lateral) + np.pi) % (2*np.pi) - np.pi
    distance2 = x*x + sagittal_z*sagittal_z
    knee = -np.arccos(np.clip((distance2 - thigh*thigh - calf*calf) / (2*thigh*calf), -0.995, 0.995))
    hip = np.arctan2(-x, -sagittal_z) - np.arctan2(calf*np.sin(knee), thigh + calf*np.cos(knee))
    return np.array([abduction, hip, knee])


def leg_forward(angles, lateral, thigh, calf):
    abduction, hip, knee = angles
    sagittal_z = -thigh*np.cos(hip) - calf*np.cos(hip+knee)
    return np.array([
        -thigh*np.sin(hip) - calf*np.sin(hip+knee),
        lateral*np.cos(abduction) - sagittal_z*np.sin(abduction),
        lateral*np.sin(abduction) + sagittal_z*np.cos(abduction),
    ])


def smoothstep(progress):
    t = np.clip(progress, 0.0, 1.0)
    return t*t*(3.0 - 2.0*t)


def swing_point(start, target, t, clearance):
    """Lift before moving forward, then lower at the completed foothold."""
    high = max(start[2], target[2]) + clearance
    xy = start[:2] + smoothstep((t - 0.28) / 0.48) * (target[:2] - start[:2])
    if t < 0.28:
        z = start[2] + smoothstep(t / 0.28) * (high - start[2])
    else:
        z = high + smoothstep((t - 0.76) / 0.24) * (target[2] - high)
    return np.array([*xy, z])


@dataclass(frozen=True)
class SupportGait:
    stride: float = .158
    shift_fraction: float = .78
    shift_ticks: int = 10
    swing_ticks: int = 13
    settle_ticks: int = 3
    clearance: float = .044
    body_height: float = .268
    lean: float = .68
    damping: float = 1.0
    swing_ik: float = .87
    footprint: float = .155
    pitch_limit: float = .49
    handoff_blend: int = 8
    traction: float = .60


def clamp_norm(v, limit):
    return v * min(1.0,limit/max(1e-9,float(np.linalg.norm(v))))


class SupportController:
    """Solve floating-base force balance and convert joint torque to position-servo setpoints."""

    def __init__(self,env,params):
        self.env=env
        self.p=params
        self.sim=env.sim
        self.ids=self.sim.feet_ids
        self.sites=[self.sim.model.site(n).id for n in FOOT_NAMES]
        self.origins=np.array([self.sim.model.body(f"{n}_hip").pos for n in FOOT_NAMES])
        self.offsets=np.array([self.sim.model.body(f"{n}_thigh").pos[1] for n in FOOT_NAMES])
        self.thigh=-float(self.sim.model.body("FR_calf").pos[2])
        self.calf=-float(self.sim.model.site("FR").pos[2])
        self.jac=np.zeros((4,3,self.sim.model.nv))
        self.mass=np.zeros((self.sim.model.nv,self.sim.model.nv))
        self.kp=self.sim.model.actuator_gainprm[:,0]
        self.stance=self.feet.copy()
        self.previous_jac=None
        self.leg=None
        self.t=0
        self.n_moves=0
        self.handoff=False
        self.final_pose=np.column_stack((1.05+np.array([1,1,-1,-1])*params.footprint,[-.14,.14,-.14,.14]))
        self.tip_x=1.05-np.array(env.layout.stair_halves)
        self.nominal_x=np.array([1,1,-1,-1])*params.footprint
        self.touchdowns=0

    @property
    def feet(self):
        return self.sim.data.geom_xpos[self.ids]

    def body_reference(self, center, anchors, pitch):
        center[0]+=.009
        center[1]-=.12*anchors[:,1].mean()
        pitch=np.clip(pitch,-.12,self.p.pitch_limit)
        return np.array([[np.cos(pitch),0,-np.sin(pitch)],[0,1,0],[np.sin(pitch),0,np.cos(pitch)]])

    def select_foot(self):
        actual=self.feet
        inside=np.abs(actual[:,:2]-np.array([1.05,0.])).max(axis=1)
        if (np.all(inside < self.env.layout.stair_halves[-1]-.012)
                and len(self.env.judge.top_feet)==4 and self.sim.data.qpos[0]>.92):
            self.handoff=True
            return
        distance=self.final_pose[:,0]-actual[:,0]
        available=[i for i in (2,0,3,1) if distance[i]>.025]
        if not available:
            self.handoff=True
            return
        self.leg=min(available,key=lambda i:actual[i,0]-self.nominal_x[i])
        leg=self.leg
        self.stance=actual.copy()
        self.start=actual[leg].copy()
        end_x=min(self.start[0]+self.p.stride,self.final_pose[leg,0])
        edges=self.tip_x[(self.tip_x>self.start[0]+.015)&(self.tip_x<end_x+.041)]
        if len(edges):
            edge=edges.min()
            end_x=max(end_x,edge+.047)
            later=self.tip_x[self.tip_x>edge+.005]
            if len(later):
                end_x=min(end_x,later.min()-.040)
        end_xy=np.array([min(end_x,self.final_pose[leg,0]),self.final_pose[leg,1]])
        self.end=np.r_[end_xy,self.env._surface_height(end_xy[None,:])[0]+FOOT_RADIUS-.001]
        self.t=0
        self.n_moves+=1

    def action(self):
        if self.leg is None:
            self.select_foot()
        if self.handoff:
            return None
        p=self.p
        sim=self.sim
        data=sim.data
        actual=self.feet
        leg=self.leg
        dt=float(sim.spec["control_dt"])
        progress=np.clip((self.t-p.shift_ticks)/p.swing_ticks,0,1)
        swing=p.shift_ticks<=self.t<p.shift_ticks+p.swing_ticks
        stance=[i for i in range(4) if not swing or i!=leg]
        others=[i for i in range(4) if i!=leg]
        anchors=self.stance.copy()
        if self.t>=p.shift_ticks+p.swing_ticks:
            anchors[leg]=self.end
        # Position the trunk over the upcoming support triangle before liftoff.
        center=anchors.mean(axis=0)
        phase_weight=smoothstep(self.t/max(1,p.shift_ticks-1))
        center[:2]+=phase_weight*p.shift_fraction*(anchors[others,:2].mean(axis=0)-center[:2])
        center[2]=anchors[:,2].mean()-FOOT_RADIUS+p.body_height
        slope=np.arctan2(anchors[:2,2].mean()-anchors[2:,2].mean(),.37)
        target=self.body_reference(center,anchors,p.lean*slope)
        rotation=data.xmat[self.env.trunk].reshape(3,3)
        angle_error=.5*np.cross(rotation.T,target.T).sum(axis=0)
        root_accel=np.r_[
            np.clip(np.array([55.,72.,130.])*(center-data.qpos[:3])-p.damping*np.array([12.,14.,20.])*data.qvel[:3],-11.,11.),
            np.clip(np.array([95.,95.,38.])*(rotation.T@angle_error)-p.damping*np.array([15.,15.,9.])*data.qvel[3:6],-60.,60.),
        ]
        desired=anchors.copy()
        v_des=np.zeros((4,3))
        if swing:
            desired[leg]=swing_point(self.start,self.end,progress,p.clearance)
            following=swing_point(self.start,self.end,min(progress+1/p.swing_ticks,1.),p.clearance)
            v_des[leg]=(following-desired[leg])/dt

        for i,site in enumerate(self.sites):
            mujoco.mj_jacSite(sim.model,data,self.jac[i],None,site)
        vel=self.jac @ data.qvel
        jdot_v=np.zeros((4,3)) if self.previous_jac is None else (self.jac-self.previous_jac)@data.qvel/dt
        self.previous_jac=self.jac.copy()
        acceleration=np.zeros(sim.model.nv)
        acceleration[:6]=root_accel
        for i in range(4):
            q=slice(6+3*i,9+3*i)
            gain=390. if swing and i==leg else 90.
            damping=19. if swing and i==leg else 12.
            acc=gain*(desired[i]-actual[i])+damping*(v_des[i]-vel[i])
            rhs=acc-self.jac[i,:,:6]@root_accel-np.clip(jdot_v[i],-35,35)
            acceleration[q]=np.clip(np.linalg.solve(self.jac[i,:,q],rhs),-190,190)
        mujoco.mj_fullM(sim.model,self.mass,data.qM)
        generalized=self.mass@acceleration+data.qfrc_bias-data.qfrc_passive
        # The root has no actuator: contacts must supply its requested wrench.
        jac_support=self.jac[stance].reshape(-1,sim.model.nv)
        wrench=jac_support[:,:6].T
        rhs=generalized[:6]
        forces=(wrench.T@np.linalg.solve(wrench@wrench.T+.0008*np.eye(6),rhs)).reshape(-1,3)
        for f in forces:
            f[2]=np.clip(f[2],0,112.)
            f[:2]=clamp_norm(f[:2],p.traction*f[2])
        torques=generalized[6:]-jac_support[:,6:].T@forces.ravel()
        torques=np.clip(torques,-sim.model.actuator_forcerange[:,1],sim.model.actuator_forcerange[:,1])
        target_q=data.qpos[7:]+torques/self.kp
        if swing or self.t>=p.shift_ticks+p.swing_ticks:
            # Correct swing tracking relative to the measured base; stance
            # torques still come from the floating-base wrench balance.
            point=desired[leg]+np.clip(.035*v_des[leg],-.035,.035)
            leg_goal=(point-data.qpos[:3]) @ rotation-self.origins[leg]
            qik=leg_ik(leg_goal,self.offsets[leg],self.thigh,self.calf)
            leg_slice=slice(3*leg,3*leg+3)
            amount=p.swing_ik if swing else .60*p.swing_ik
            target_q[leg_slice]+=amount*(qik-target_q[leg_slice])
        limits=sim.model.actuator_ctrlrange
        target_q=np.clip(target_q,limits[:,0],limits[:,1])
        self.t+=1
        finished=self.t>=p.shift_ticks+p.swing_ticks+p.settle_ticks
        arrived=sim.contact_levels[leg]>=0 and np.linalg.norm(actual[leg,:2]-self.end[:2])<.065
        if finished and (arrived or self.t>=p.shift_ticks+p.swing_ticks+p.settle_ticks+4):
            self.touchdowns+=int(sim.contact_levels[leg]>=0)
            self.leg=None
        return np.clip((target_q-sim.default_pose)/float(sim.spec["control"]["action_scale"]),-2.,2.)
