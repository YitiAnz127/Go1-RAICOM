"""Go1 baffle and parking walk study, paired via the frozen original judges."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass,replace,asdict
import json,math
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO

from precision_ppo import Precision
from dock_centering import DockCenter,Centering,Gains
from course_scene import CourseTrial,sample_course,FOOT_RADIUS
from outdoor_fit import save
from step_study import OLD,read


MANIFEST=read(OLD)
PARK=read(MANIFEST["dock"])
SERVOS=MANIFEST["motion_profiles"]


@dataclass(frozen=True)
class Tuning:
    servo:dict
    speed:float=1.
    smoothing:float=1.
    incline:float=.175
    lateral:float=-.045
    compensation:float=.036
    body:float=.09
    slew:float=1.


class Shifted:
    audit_limits=True
    def reset(self,*,seed=None,options=None):
        self.previous_cmd=np.zeros(3)
        self.lagged=None
        self.servo_profile=self.tune.servo
        out=super().reset(seed=seed,options=options)
        return out

    def _actuate(self,action,xy,yaw,to_body):
        # Perturb the reference path only during planning. Scoring always uses the real path.
        original=self.path
        self.path=original+self.offset
        try:
            return super()._actuate(action,xy,yaw,to_body)
        finally:
            self.path=original


class Passage(Precision):
    def _actuate(self,action,xy,yaw,to_body):
        ref=self._reference(xy,yaw,to_body)
        target=ref+action[:3]*np.array([.10,.095,.19])
        target[:2]*=self.tune.speed
        if self.tune.smoothing<1:
            target=self.previous_cmd+self.tune.smoothing*(target-self.previous_cmd)
        self.previous_cmd=target.copy()
        self.send(target,None)
        return ref


class Delay:
    def send(self,target,action):
        sim=self.sim
        q=sim.policy.action(sim.observe(target)) if action is None else action
        if self.tune.slew<1:
            q=sim.last_action+np.clip(q-sim.last_action,-self.tune.slew,self.tune.slew)
        now=q.copy()
        if self.delay and self.lagged is not None:q=self.lagged
        self.lagged=now
        sim.step(command=target,action=q)


class Slalom(Shifted,Delay,Passage):
    pass


class Parking(Shifted,Delay,DockCenter):
    def reset(self,*,seed=None,options=None):
        c=self.tune
        self.params=replace(Centering(**PARK["selected"]),speed=.245*c.speed,stance_rad=c.incline,
                            lateral_offset=c.lateral,stop_bias=c.compensation,body_lean=c.body)
        return super().reset(seed=seed,options=options)

def setup():
    global envs,actor
    torch.set_num_threads(1)
    envs={"baffle":Slalom(),"dock":Parking(Gains(**PARK["gains"]))}
    actor=PPO.load(MANIFEST["baffle"],device="cpu")


def samples(kind,seed,n,shift=False):
    rng=np.random.default_rng(seed+int(kind=="dock"))
    result=[]
    for i in range(n):
        scene=sample_course(rng,kind,i%3,(-1,1)[i%2])
        c=replace(scene,payload_kg=float(rng.uniform(.04,1.12 if not shift else 1.29)),
                  friction=float(rng.uniform(.44,1.06)) if shift else scene.friction)
        offset=rng.uniform(-.018,.018,2).tolist() if shift else [0.,0.]
        result.append(dict(trial=asdict(c),delay=(i//2)%2 if shift else 0,offset=offset))
    return result


@torch.inference_mode()
def run(job):
    row,tuning=job
    trial=CourseTrial(**row["trial"])
    kind=trial.kind
    env=envs[kind]
    env.tune=tuning
    env.offset=np.asarray(row.get("offset",[0.,0.]))
    env.delay=int(row.get("delay",0))
    obs,_=env.reset(options={"trial":trial})
    while True:
        a=actor.predict(obs,deterministic=True)[0] if kind=="baffle" else np.zeros(7,np.float32)
        obs,_,done,timeout,info=env.step(a)
        if done or timeout:break
    s=env.sim
    ok=info["score"]==(20 if kind=="baffle" else 10)
    margin=None
    if kind=="dock":
        margin=float(np.min(env.layout.dock_half-np.abs(s.data.geom_xpos[s.feet_ids,:2]-env.path[-1])-FOOT_RADIUS))
        if ok:assert margin>=0. and info["dock_hold_ticks"]>=25
    passed=bool(ok and not s.rate_excess and not s.angle_excess and s.peak_effort<=1.00001)
    return dict(passed=bool(ok),strict=passed,fallen=info["fallen"],contact=bool(info["baffle_contacts"]),
                timeout=timeout,angle_ticks=s.angle_excess,speed_ticks=s.rate_excess,ticks=s.audit_steps,
                peak_speed_ratio=float(s.peak_rate),peak_effort_ratio=float(s.peak_effort),
                duration=env.step_count*.02,margin=margin,goal_error=info["goal_error_m"])


def metrics(rows):
    summary={key:sum(r[key] for r in rows) for key in ("strict","passed","contact","fallen","timeout","angle_ticks","speed_ticks")}
    summary.update(n=len(rows),max_speed_ratio=max(r["peak_speed_ratio"] for r in rows),
                   mean_time_s=float(np.mean([r["duration"] for r in rows])))
    if rows[0]["margin"] is not None:
        summary["margin_p05"]=float(np.percentile([r["margin"] for r in rows],5))
    return summary


def rank(m):
    return (m["fallen"],m["contact"],-m["strict"],m["timeout"],
            max(0.,.013-m.get("margin_p05",.013)),m["max_speed_ratio"]*.06+.04*m["mean_time_s"])


def library(k):
    s=SERVOS[k]
    yield Tuning(s)
    yield Tuning(dict(s,dt=.002,iterations=10))
    stiff=SERVOS["stairs"]
    if k=="dock":
        yield Tuning(stiff)
        for speed,lateral,bias,legs,lean in ((.95,-.032,.030,.19,.085),(1.,-.03,.041,.21,.096),
                             (.96,-.045,.034,.20,.095),(.93,-.038,.036,.225,.107),
                             (1.04,-.04,.035,.195,.075),(1.,-.036,.040,.215,.11)):
            yield Tuning(stiff,speed=speed,incline=legs,lateral=lateral,compensation=bias,body=lean)
    else:
        for v,beta,alpha in ((1.,.55,1.),(.94,.70,.46),(.95,.35,.40),(1.,.75,.30),
                              (1.03,.56,.36),(.88,.48,.38),(.95,1.,.26)):
            yield Tuning(stiff,speed=v,smoothing=beta,slew=alpha)


def test(pool,out,tag,entries,profiles):
    allrows=list(pool.map(run,[(row,p) for p in profiles for row in entries]))
    n=len(entries)
    data=[allrows[i:i+n] for i in range(0,len(allrows),n)]
    m=list(map(metrics,data))
    save(out/f"{tag}.json",dict(cases=entries,plans=list(map(asdict,profiles)),trials=data,metrics=m))
    print(tag,[[s[k] for k in ("strict","passed","fallen","contact","timeout")]+[round(s["max_speed_ratio"],2)] for s in m],flush=True)
    return data,m


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    all_results={}
    with ProcessPoolExecutor(args.workers,initializer=setup) as pool:
        for k in ("baffle","dock"):
            root=args.output/k
            candidates=list(library(k))
            dev=samples(k,984132,24)+samples(k,984146,24,True)
            _,m=test(pool,root,"dev",dev,candidates)
            ids=[0,1,*sorted(range(2,len(candidates)),key=lambda i:rank(m[i]))[:3]]
            val=samples(k,984178,48)+samples(k,984192,36,True)
            _,m=test(pool,root,"validation",val,[candidates[i] for i in ids])
            idx=ids[min(range(len(ids)),key=lambda i:rank(m[i]))]
            save(root/"selection.json",dict(index=idx,plan=asdict(candidates[idx]),validation=m))
            report=dict(chosen=idx)
            for part,rows in (("test",samples(k,984221,120)),("shift",samples(k,984255,120,True)),
                              ("previous",read(Path(MANIFEST["servo_results"])/(k+".json"))["cases"])):
                trials,m=test(pool,root,part,rows,[candidates[i] for i in dict.fromkeys((0,1,idx))])
                if part=="previous":
                    old=read(Path(MANIFEST["servo_results"])/(k+".json"))["trials"]["selected"]
                    keys=("passed","strict","contact","fallen","timeout","angle_ticks","speed_ticks","ticks")
                    diff=sum(any(x[field]!=y[field] for field in keys) for x,y in zip(old,trials[0]))
                    print("baseline differences",k,diff,flush=True)
                    report["reference_mismatch"]=diff
                report[part]=m
            all_results[k]=report
            save(args.output/"summary.json",all_results)
