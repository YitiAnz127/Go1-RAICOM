"""Go1 stair controller studies. Preserve physical plant, judgement and actuator audit.
The baseline is frozen at go1-1212-b and all new panels are paired by case.
"""
import argparse
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from joint_data import JointCase
from course_scene import SceneGeometry,CourseTrial,FOOT_RADIUS
from raistair_robust import Alignment,AlignedStairs,Landing
from raistair_fit import read,save,compare,summarize
import raistair_fit
from stairs_route import route

OLD=Path("runs/go1_selected_b/candidate.json")
OLD_STAIRS=read(read(OLD)["stair_route"])


def cases(seed,heights,count,*,shift=False,wide=False):
    # Balance simulated action lag, turn side and height independently.
    rng=np.random.default_rng(seed)
    un=lambda x,y:float(rng.uniform(x,y))
    result=[]
    for i in range(count):
        for j,h in enumerate(heights):
            height=float(h)/1000.
            outer=float(rng.choice([.526,.551,.575,.617] if wide else [.539,.570,.602]))
            tread=float(rng.choice([.114,.127,.139,.148] if wide else [.119,.132,.142]))
            side=(-1,1)[(i+j)%2]
            tr=CourseTrial("stairs",int(np.argmin(np.abs(np.array([48,56,64,73,82,90])-h))),
                    side,un(.41 if wide else .46,1.12),un(.04,1.30 if wide else 1.10),
                    un(-.125,.125) if wide else un(-.11,.11),
                    un(-.235,.235) if wide else un(-.205,.205))
            c=JointCase(f"g1q-{seed}-{i}-{j}",2,tr,SceneGeometry(height,outer,tread,True),
                        height_bias=un(-.008,.008),height_noise=.005)
            bias=(un(-.013,.013),un(-.013,.013),un(-.004,.004))
            noisy=shift if shift!="half" else (i//4+j)%2
            result.append(dict(case=c.to_json(),delay=(i//2+j)%2,
                               bias=bias if noisy else (0.,0.,0.)))
    return result


@dataclass(frozen=True)
class Mode(Alignment):
    stride: float=.150633025088667
    centre: float=.8299874218821922
    footprint: float=.18162389797173792
    blend: int=8
    weight: float=.8644114291184054
    grip_bias: float=.0
    retarget: float=.0
    left_margin: float=.047
    right_margin: float=.040
    slope_gain: float=0.
    shift_bias: float=0.
    stop_steps: int=0
    smooth: float=0.
    init_hold: int=0
    max_lat: float=0.
    limit_lift: float=0.


def prior(row):
    return Mode(**asdict(route(row,OLD_STAIRS)[0]))


class Crawl(Landing):
    def select_foot(self):
        super().select_foot()
        if self.handoff:
            return
        cfg=self.env.option
        if cfg.retarget:
            # Favour the tread centre over a foothold just beyond the corner.
            same=(self.tip_x>self.start[0]+.01)&(self.tip_x<self.end[0]+.024)
            if same.any():
                idx=int(np.where(same)[0][0])
                edge=self.tip_x[idx]
                end=edge+cfg.left_margin
                if idx+1<len(self.tip_x):
                    end=min(end,self.tip_x[idx+1]-cfg.right_margin)
                self.end[0]=self.end[0]+cfg.retarget*(end-self.end[0])
        if cfg.max_lat:
            self.end[1]=np.clip(self.end[1],self.start[1]-cfg.max_lat,self.start[1]+cfg.max_lat)
        if cfg.grip_bias or cfg.retarget or cfg.max_lat:
            self.end[2]=self.env._surface_height(self.end[None,:2])[0]+FOOT_RADIUS-.001+cfg.grip_bias
        if cfg.limit_lift and self.n_moves<=2:
            surface=self.env._surface_height(self.stance[:,:2])+FOOT_RADIUS
            self.stance[:,2]=np.minimum(self.stance[:,2],surface+cfg.limit_lift)
        if self.n_moves==1:
            self.t-=cfg.init_hold

    def body_reference(self,center,anchors,pitch):
        cfg=self.env.option
        center[0]+=cfg.shift_bias
        center[2]+=cfg.slope_gain*min(.22,max(0.,anchors[:2,2].mean()-anchors[2:,2].mean()))
        return super().body_reference(center,anchors,pitch)


class Stair(AlignedStairs):
    def configure(self,option,bias):
        super().configure(option,bias)
        self.ascent=replace(self.ascent,stride=option.stride,shift_fraction=option.centre,
                       footprint=option.footprint,handoff_blend=option.blend,swing_ik=option.weight)
        self.previous_target=None
        self.handoff_at=None

    def control(self,obs,gait,settings):
        if self.controller is None and not self.retired and self.sim.data.qpos[0]>=self.layout.entry_x+self.bias[0]-self.option.lead_m:
            self.controller=Crawl(self,settings)
        output=super().control(obs,gait,settings)
        if self.controller is not None and not self.retired and self.option.smooth:
            delta=self.option.smooth
            if self.previous_target is None:
                self.previous_target=self.sim.last_action.copy()
            output=np.clip(output,self.previous_target-delta,self.previous_target+delta)
        self.previous_target=output
        if self.retired and self.handoff_at is None:
            self.handoff_at=self.step_count
        return output


def init():
    torch.set_num_threads(1)
    manifest=read(OLD)
    raistair_fit.env=Stair(manifest)
    raistair_fit.actor=PPO.load(manifest["stairs"], device="cpu")


def run(job):
    row,plan=job
    if plan is None:plan=prior(row)
    env=raistair_fit.env
    if len(env.simulators)>128:
        env.simulators.clear()
    r=raistair_fit.rollout((row,plan))
    r.update(handover=env.handover,handoff_at=env.handoff_at,
             tilt=float(env.peak_tilt),support_moves=env.controller.n_moves if env.controller else 0,
             body_contact=bool(env.had_stair_contact),
             fail_z=float(env.sim.data.qpos[2]))
    return r


def stats(rows):
    s=summarize(rows)
    s["body_contacts"]=sum(r["body_contact"] for r in rows)
    s["by_lag"]=[sum(r["strict"] for r in rows if r["lag"]==i) for i in (0,1)]
    s["p95_ticks"]=float(np.quantile([r["steps"] for r in rows],.95))
    s["positive_approach"]=sum(r["reached"] and not r["angle_up_ticks"] for r in rows)
    s["phase_loss"]=dict(Counter(r["phase"] for r in rows if not r["strict"]))
    return s


def score(m):
    return (m["strict"]+.22*m["positive_approach"]+.15*min(m["by_lag"])-.26*m["fallen"]
            -.25*m["violations"]-3*m["numeric"]-.08*m["body_contacts"]-.10*m["timeout"])


def evaluate(pool,root,key,data,options):
    chunks=[]
    root.mkdir(exist_ok=True,parents=True)
    save(root/f"{key}_protocol.json",dict(scenes=data,options=[None if p is None else asdict(p) for p in options]))
    jobs=((row,p) for p in options for row in data)
    it=iter(pool.map(run,jobs,chunksize=1))
    for i,p in enumerate(options):
        trials=[next(it) for _ in data]
        stat=stats(trials)
        print(key,i,[stat[n] for n in ("strict","fallen","violations","positive_approach","timeout","body_contacts","by_lag")],
              stat["phase_loss"],flush=True)
        chunks.append(dict(stats=stat,rows=trials))
        save(root/f"{key}_{i}.json",chunks[-1])
    return chunks


def designs():
    yield None
    calibrated=Mode(**OLD_STAIRS["approach"])
    yield calibrated
    for height,lean,stride,shift,swing,wait in (
        (.284,.62,.162,8,11,3),(.274,.84,.162,8,11,3),(.276,.86,.173,8,10,2),
        (.28,.74,.171,7,11,2),(.284,.6,.18,7,11,3),(.273,.72,.168,8,10,3)):
        yield replace(calibrated,lead_m=.59,shift=shift,swing=swing,settle=wait,
                      stride=stride,height=height,lean=lean,ground=0.,max_lat=.066,
                      extra_margin=.024,retarget=.53,left_margin=.059)
    for lead,st in ((.33,.22),(.305,.16),(.36,.30),(.30,.28)):
        yield replace(calibrated,approach=.34,near_speed=st,lead_m=lead,
                      height=.276,lean=.78,retarget=.50,left_margin=.062,shift=9,
                      max_lat=.055,init_hold=4,limit_lift=.010)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    block=cases(960121,(82,90),16,shift="half")
    options=list(designs())
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        reports=evaluate(pool,out,"initial",block,options)
    order=sorted(range(len(options)),key=lambda i:score(reports[i]["stats"]),reverse=True)
    save(out/"summary.json",dict(scores=[r["stats"] for r in reports],order=order))
    print(order,flush=True)


if __name__=="__main__":
    main()
