"""Integrate the 3-axis residual into physical Go1 field tests. No world geometry in controller."""
from dataclasses import asdict,dataclass,replace
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
import mujoco
from go1_terrain import Go1Plant
from go1_motor import Adapt,GUARDS
from vendor.weeble.eval.sim import Simulator
from course_scene import ContactSimulator
from survey_ground import FieldEnv,Surface,record,summarize,BASE,ROADS
from field_fit import SurveyControl,Survey,tuning
from outdoor_fit import save
from descent_exit import ReturnControl

MOTOR=Path("runs/motor_q1/selection.json")


@dataclass(frozen=True)
class Scheme:
    kind:str="rough"
    cruise:float=.43
    lift:float=0.
    pose:float=1.
    roll_gain:float=0.
    throttle:float=0.
    soft:float=0.
    current_servo:bool=False
    lag:int=0


class FieldDrive(Go1Plant):
    guard_substep=ContactSimulator.guard_substep
    def __init__(self,scene,mode,policy,**params):
        super().__init__(scene,**params)
        self.config=mode
        self.max_rate=self.speed_limits
        if not mode.current_servo:
            self.slew_fraction=0.
            self.guard_profile=GUARDS
            self.motor_rate=self.model.actuator_gainprm[:,0]
        self.walk=Adapt(self,mode.kind,mode.lag,policy if mode.kind=="residual" else None)
        self.lift=0.

    def start(self,scene):
        self.warming=True
        super().start(scene)
        self.warming=False
        self.walk.reset()
        self.legacy_below=False
        self.min_height=1.
        self.pitch_high=self.nonfoot=0
        self.worst_lean=0.
        self.stop_reason=None

    def step(self,vx,wz,lift=0.):
        p=self.config
        if self.warming or p.kind=="classic":
            response=super().step(vx,wz,lift)
            if self.warming:return response
        else:
            obs=self.walk.observe((vx,0.,wz))
            u=None
            if p.kind=="residual":
                u=self.walk.actor(obs)*p.pose
            ref,act=self.walk.commands(obs,u)
            if p.lift and lift and vx>.01:
                target=(self.default_pose+.5*act).reshape(4,3)
                delta=self.toe_forward(target)-self.toe_forward(self.data.qpos[7:].reshape(4,3))
                advance=np.clip((delta-.002)/.044,0,1)
                extra=np.clip(lift*advance/.16*p.lift,0,.54)
                act[1::3]+=.74*extra
                act[2::3]-=2.*extra
            if p.soft:
                rates=self.data.qvel[6:]/self.max_rate
                act-=p.soft*np.clip(rates,-1.,1.)
            Simulator.step(self,command=ref,action=act)
        if np.any(self.data.warning.number) or not np.isfinite(self.data.qpos).all():
            raise FloatingPointError("invalid substep")
        # Measure local ground only for auditing. Keep the original global height
        # check as well, so no improved score can be caused by relaxing the judge.
        origin=self.data.qpos[:3].copy()
        origin[2]+=.4
        height=mujoco.mj_ray(self.model,self.data,origin,np.array([0.,0.,-1.]),
                    np.array([0,0,0,0,0,1],np.uint8),1,-1,np.empty(1,np.int32))-.4
        self.min_height=min(self.min_height,float(height))
        self.legacy_below|=bool(self.data.qpos[2]<.15)
        up=float(self.data.xmat[self.base,8])
        self.worst_lean=max(self.worst_lean,float(np.degrees(np.arccos(np.clip(up,-1.,1.)))))
        for test,reason in ((self.body_hit,"body_hit"),(up<.65,"tilt"),
                            (height<.15,"local_clearance"),(self.legacy_below,"world_height")):
            if test:self.stop_reason=reason;break
        return dict(collision=self.collision,fallen=bool(self.stop_reason),energy_j=self.energy)


def build(kind,seed,hard,p,model):
    profile=Survey(cruise=p.cruise,roll_gain=p.roll_gain,throttle=p.throttle)
    h=tuning(profile)
    if p.kind=="long":
        h.update(descent_speed=.44,level_exit=True)
        agent=ReturnControl(Path(BASE["terrain_model"]),"learned",h)
        p=replace(p,kind="classic",current_servo=True)
    else:agent=SurveyControl(profile)
    env=FieldEnv(kind,seed,hard,h,factory=partial(FieldDrive,mode=p,policy=model))
    return env,agent


def end_check(plant):
    start=plant.data.qpos[:2].copy()
    speeds=[]
    for i in range(50):
        r=plant.step(0.,0.,0.)
        speeds.append(float(np.linalg.norm(plant.data.qvel[:2])))
        if r["fallen"] or r["collision"]:break
    travel=float(np.linalg.norm(plant.data.qpos[:2]-start))
    speed=float(np.mean(speeds[-10:]))
    violation=bool(plant.speed_exceeded or plant.position_exceeded or plant.max_effort>1.00001)
    return dict(stable=bool(speed<=.14 and not r["fallen"] and not r["collision"] and
                       not violation and travel<=.30 and plant.data.xmat[plant.base,8]>=.9),
                speed=speed,travel=travel,fallen=r["fallen"],violations=violation)


def run(job):
    road,seed,hard,p,model,short=job
    env,ctrl=build(road,seed,hard,p,model)
    if short:env.scene.goal=(9.5,env.scene.goal[1])
    r=record(env,ctrl,p.kind,46. if short else 76.)
    plant=env.robot
    stop=end_check(plant) if r["reached"] and not r["fallen"] else None
    return dict(**r,hold=stop,stable=bool(r["strict"] and stop and stop["stable"]),
                crashed=bool(r["fallen"] or stop and stop["fallen"]),reason=plant.stop_reason,
                worst_lean=plant.worst_lean,min_clearance=plant.min_height)


def metrics(data):
    m=summarize(data)
    m.update(stable=sum(r["stable"] for r in data),crashed=sum(r["crashed"] for r in data),
        reasons=dict(Counter(r["reason"] or "stop_or_timeout" for r in data if not r["stable"])),
        p95_tilt=float(np.percentile([r["worst_lean"] for r in data],95)),
        max_effort=max(r["peak_effort"] for r in data))
    m["stress_stable"]=sum(r["stable"] and r["stress"] for r in data)
    return m


def key(m):
    return (-m["stable"]+1.35*m["crashed"]+.65*m["exited"]+m["overspeed"]+m["angle_excess"],
            m["crashed"],-m["strict"],m["angular95"]+.12*m["elapsed"])


def evaluate(pool,out,tag,specs,p,model,short=False):
    jobs=[(*s,p,model,short) for s in specs]
    rows=list(pool.map(run,jobs))
    m=metrics(rows)
    save(out/(tag+".json"),dict(option=asdict(p),stats=m,episodes=rows))
    print(tag,[m[k] for k in ("n","strict","stable","crashed","timeout","exited","overspeed","angle_excess")],
          round(m["angular95"],2),m["reasons"],flush=True)
    return m


def designs(trained):
    yield Scheme(kind="classic",current_servo=True)
    yield Scheme()
    yield Scheme(kind="bias")
    for v in (.34,.48,.55,.61):
        yield Scheme(cruise=v)
    yield Scheme(cruise=.40,soft=.07)
    yield Scheme(cruise=.43,lift=.50,soft=.04)
    if trained:
        for v in (.30,.375,.425,.50,.55):
            yield Scheme(kind="residual",cruise=v)
        yield Scheme(kind="residual",pose=.56,cruise=.41)
        yield Scheme(kind="residual",cruise=.46,lift=.45)
        yield Scheme(kind="residual",cruise=.45,soft=.07)


def block(base,count,both=True):
    return [(r,base+i,h) for i in range(count) for h in ([True,False] if both else [True]) for r in ROADS]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--selection",type=Path)
    p.add_argument("--start",type=int,default=9766000)
    a=p.parse_args()
    o=a.output
    model=Path(json.loads(a.selection.read_text())["path"]) if a.selection else None
    o.mkdir(exist_ok=False,parents=True)
    options=list(designs(model))
    save(o/"protocol.json",dict(model=str(model),options=list(map(asdict,options)),
        development=a.start,validation=a.start+100,test=a.start+200,
        note="All methods use tighter attitude (.65), local and absolute clearance, and a one second stand."))
    with ProcessPoolExecutor(a.workers) as pool:
        dev=[evaluate(pool,o,f"dev{i}",block(a.start,3,False),c,model,True) for i,c in enumerate(options)]
        ids=sorted(range(len(options)),key=lambda i:key(dev[i]))[:4]
        val={i:evaluate(pool,o,f"val{i}",block(a.start+100,4),options[i],model) for i in ids}
        chosen=min(ids,key=lambda i:key(val[i]))
        save(o/"selection.json",dict(chosen=chosen,scheme=asdict(options[chosen]),development=dev,validation=val))
        print("frozen",chosen,flush=True)
        report={}
        for name,c in (("long",Scheme(kind="long")),("earlier",options[0]),("selected",options[chosen])):
            report[name]=evaluate(pool,o,name,block(a.start+200,10),c,model)
            save(o/"summary.json",report)


if __name__=="__main__":main()
