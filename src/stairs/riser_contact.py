"""Separate Go1 shin/hip contact during approach, foot transfer, turning and descent."""
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, json
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
import step_optimize as opt
import raistair_fit as trial
from step_predict import Preview, read, save, cases

MANIFEST=read("runs/go1_walk_1213/candidate.json")
CHOICE=Preview(**read(MANIFEST["stair_route"])["approach"])


class StageMeter(opt.Meter):
    def audit_substep(self):
        before=self.nonfoot_impulse
        super().audit_substep()
        if self.nonfoot_impulse==before:return
        stage=self.progress
        dt=self.model.opt.timestep
        for i,ct in enumerate(self.data.contact):
            if ct.efc_address<0:continue
            a,b=int(ct.geom1),int(ct.geom2)
            if b in self.stairs:a,b=b,a
            if a not in self.stairs or b in self.feet:continue
            mujoco.mj_contactForce(self.model,self.data,i,self.work)
            force=float(max(0.,self.work[0]))
            part=self.labels[b]
            key=(stage[0],stage[1],part,self.stairs[a][0])
            fpos=self.data.geom_xpos[self.model.geom(part[:2]).id] if part[:2] in ("FL","FR","RL","RR") else np.zeros(3)
            if key not in self.events:
                self.events[key]=dict(stage=stage,part=part,riser=self.stairs[a][0],peak=0.,ticks=0,impulse=0.)
            r=self.events[key]
            r["impulse"]+=force*dt
            r["ticks"]+=1
            if force>r["peak"]:
                r.update(peak=force,at=stage,point=ct.pos.tolist(),normal=ct.frame[:3].tolist(),
                         foot=fpos.tolist(),body=self.data.qpos[:3].tolist())


class Probe(opt.Metered):
    def fresh(self,case,lag):
        super().fresh(case,lag)
        self.sim.__class__=StageMeter
        self.sim.events={}
        self.sim.progress=("ready",0,0,0,-1)

    def _actuate(self,action,xy,yaw,to_body):
        c=self.controller
        if self.active:
            stage="down" if self.trial.side*xy[1]>.165 else "turn"
        elif self.path_index or self.retired:stage="transition"
        elif c is None:stage="entry"
        else:stage="climb"
        self.sim.progress=(stage,c.n_moves if c else 0,self.step_count,c.t if c else 0,
                           int(c.leg) if c and c.leg is not None else -1)
        return super()._actuate(action,xy,yaw,to_body)


def setup():
    torch.set_num_threads(1)
    trial.env=Probe(MANIFEST)
    opt.actors={"ref":PPO.load(MANIFEST["stairs"],device="cpu")}


def execute(entry):
    r=opt.rollout((entry,CHOICE,"ref"))
    return dict(**r,events=list(trial.env.sim.events.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    # Use a unique development panel. No stored test case supplies path corrections.
    rows=cases(13781000,[48,64,73,82,87,90],12,shift="half")
    with ProcessPoolExecutor(a.workers,initializer=setup) as pool:trials=list(pool.map(execute,rows))
    save(a.output/"episodes.json",dict(cases=rows,trials=trials))
    for stage in ("entry","climb","transition","turn","down"):
        events=[e for r in trials for e in r["events"] if e["stage"][0]==stage]
        print(stage,len(events),dict(Counter(e["part"] for e in events)),round(sum(e["impulse"] for e in events),2))
    save(a.output/"summary.json",opt.performance(trials))
