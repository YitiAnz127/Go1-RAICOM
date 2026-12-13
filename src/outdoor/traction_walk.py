"""Go1 rollover and slip response for the unmarked clear-route field simulation.

Sensor use in the actuator: gyro, projected gravity, local velocity estimate,
joint encoders and the previous action. No access to the floor grid, pose in
the world, payload, contact forces, friction coefficient or sample identifier.
"""
from dataclasses import asdict, dataclass, replace
from functools import partial
import numpy as np
from walk_field import FieldDrive, Scheme, FieldEnv, Survey, SurveyControl, tuning, end_check
from go1_motor import Adapt
from survey_ground import record

SIDE=np.array([-1.,1.,-1.,1.])
FRONT=np.array([1.,1.,-1.,-1.])


@dataclass(frozen=True)
class Tread:
    cruise:float=.43
    lift:float=.008
    over:float=.027
    damping:float=.08335004260363964
    brace:float=.5665484275534944
    roll:float=0.
    derivative:float=.070
    vertical:float=0.
    direction:float=0.
    lean:float=0.
    pitch_speed:float=0.
    throttle:float=0.
    minimum:float=.22
    ramp:float=1.
    crouch:float=0.
    bias:float=.075
    trim:float=0.
    yaw_gain:float=1.12
    slew:float=.56
    flat_ride:float=0.
    neural:float=0.
    # UI and training script explicitly supply a model when neural is nonzero.


def vision_setup(p):
    return Survey(cruise=p.cruise,lift=p.lift,over=p.over,throttle=p.throttle,
                  damping=p.damping,brace=p.brace,bias=p.bias,roll_gain=p.trim)


class Stabilizer(Adapt):
    def __init__(self,plant,p,path,delay=0):
        self.p=p
        self.delay=delay
        if p.neural and path is None:raise ValueError("Missing velocity residual model")
        super().__init__(plant,"residual" if p.neural else "rough",delay,path if p.neural else None)

    def reset(self):
        super().reset()
        self.fwd=0.
        self.yaw=0.
        self.magnitude=0.
        self.filtered_roll=0.

    def commands(self,features,correction=None):
        plant=self.sim
        p=self.p
        x=self.raw
        vx,vy,wz=self.goal
        roll,pitch=float(-x[7]),float(-x[6])
        down=float(x[2])
        pitch_rate,roll_rate=float(x[4]),float(x[3])
        self.filtered_roll+=.18*(roll-self.filtered_roll)
        motion=max(0.,abs(pitch)-.065,abs(roll)-.065,.075*(abs(roll_rate)-.5),
                   .075*(abs(pitch_rate)-.5),.5*(abs(float(self.measured[1]))-.07))
        self.magnitude=max(.90*self.magnitude,motion)
        risk=min(1.,self.magnitude/.11)
        if vx>0:
            vx=max(min(p.minimum,vx),vx-p.pitch_speed*risk)
            vy=np.clip(-p.direction*self.measured[1]+p.lean*self.filtered_roll,-.137,.137)
        else:
            # The stabilizer cannot request forward motion during a stop.
            vx=vy=0.
        self.fwd=self.fwd+np.clip(vx-self.fwd,-p.ramp,p.ramp) if vx else 0.
        self.yaw=self.yaw+np.clip(wz-self.yaw,-p.ramp*2,p.ramp*2) if wz else 0.
        v=self.fwd
        boost=p.bias*np.clip(v/.08,-1,1)*np.clip((.45-abs(v))/.30,0,1)
        reference=np.array([v+boost,vy,self.yaw*p.yaw_gain],np.float32)
        if p.neural:
            gain=p.neural
            u=self.previous+.72*(np.clip(self.actor(features),-1.,1.)-self.previous)
            reference+=gain*(u[:3]*[.22,.17,.30]-np.array([boost,0,self.yaw*(p.yaw_gain-1)]))*(1. if vx else 0.)
            self.previous=u
        reference=np.clip(reference,[-.85,-.38,-1.1],[.85,.38,1.1])
        inp=x.copy()
        inp[45:48]=reference
        act=plant.policy.action(inp)
        if p.neural:
            act+=np.tile([.068,.135,.155],4)*u[3:]*p.neural*(1. if vx else .64)
        if plant.ask_lift and v>.015:
            pred=(plant.default_pose+.5*act).reshape(4,3)
            actual=x[9:21].reshape(4,3)+plant.default_pose.reshape(4,3)
            swing=np.clip((plant.toe_forward(pred)-plant.toe_forward(actual)-.002)/.044,0,1)
            delta=np.minimum(.68,plant.lift_gain*plant.ask_lift/.16*swing)
            act[1::3]+=plant.hip_lift*delta
            act[2::3]-=2*delta
            act[1::3]-=plant.bend_bias*swing
        if p.damping:act-=p.damping*np.clip(x[21:33]/plant.speed_limits,-1.,1.)
        if v>.035:
            sagittal=np.clip((pitch-p.derivative*pitch_rate)*p.brace,-.26,.26)
            lateral=np.clip((roll+p.derivative*roll_rate)*p.roll,-.22,.22)
            shift=sagittal*FRONT+lateral*SIDE+np.clip(p.vertical*down,-.16,.16)+p.crouch*risk
            act[1::3]+=.42*shift
            act[2::3]-=shift
            if p.flat_ride:
                act[0::3]-=np.clip(p.flat_ride*(roll+.045*roll_rate),-.14,.14)
        self.prev_cmd=self.goal.copy()
        self.queue.append(np.clip(act,-2.,2.))
        return reference,self.queue.popleft()


class TractionPlant(FieldDrive):
    def __init__(self,scene,policy,profile,delay,**params):
        super().__init__(scene,Scheme(kind="rough",current_servo=True),None,**params)
        self.walk=Stabilizer(self,profile,policy,delay)
        self.slew_fraction=profile.slew

    def step(self,vx,wz,lift=0.):
        self.ask_lift=lift
        return super().step(vx,wz,lift)


def assemble(case,p,policy=None,delay=0):
    k,seed,hard=case
    v=vision_setup(p)
    env=FieldEnv(k,seed,hard,tuning(v),factory=partial(TractionPlant,policy=policy,profile=p,delay=delay))
    return env,SurveyControl(v)


def evaluate(case,p,policy=None,delay=0,short=False,perturb=None):
    env,agent=assemble(case,p,policy,delay)
    if short:env.scene.goal=(9.5,env.scene.goal[1])
    r=record(env,agent,"traction",deadline=46. if short else 76.,perturb=perturb)
    plant=env.robot
    hold=end_check(plant) if r["reached"] and not r["fallen"] else None
    return dict(**r,hold=hold,stable=bool(r["strict"] and hold and hold["stable"]),
                crashed=bool(r["fallen"] or hold and hold["fallen"]),reason=plant.stop_reason,
                worst_lean=plant.worst_lean,min_clearance=plant.min_height,lag=delay)
