"""Safety-gated local motion from two simulated short-range views.

Only a consistently thin, wide top with no vertical return chain is passed
to the static bypass planner. A central standing column retains the stop.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from collections import Counter
import numpy as np
import argparse
from concurrent.futures import ProcessPoolExecutor
from pair_nav import Waypoint,NearNav
from pair_trials import create,trial,group,panel,save
from terrain_suite import scenarios
from walk_gate_dec13 import load, paired


@dataclass(frozen=True)
class SmallView(Waypoint):
    thin:float=.10
    continuous:int=4
    speed_cap:float=.42
    lift_cap:float=.068
    wheelbase:float=.26
    tilt_damping:float=.0


class PassagePair(NearNav):
    def __init__(self,p):
        super().__init__(p)
        self.valid_plane=0
        self.verified_until=-1.
        self.since=-1.
        self.kept=0

    def obstructed(self,obs,x,y,z,f,l):
        now=obs["t"]
        tall=(x>.18)&(x<1.10)&(abs(y)<.74)&(z>self.p.tilt_threshold)
        region=(f>.19)&(f<1.16)&(abs(l)<self.p.wheelbase)
        high=region&(z>.48)
        mid=region&(z>.23)&(z<.48)
        chain=any(np.count_nonzero(mid & (abs(l-c)<.085))>=4 for c in (-.13,0.,.13))
        planar=False
        if np.count_nonzero(high)>=6 and not chain:
            height=z[high]
            planar=(np.ptp(l[high])>.14 and np.ptp(height)<self.p.thin and
                    np.max(height)<.75 and np.count_nonzero(mid)<=5)
        self.valid_plane=self.valid_plane+1 if planar else 0
        if self.valid_plane>=self.p.continuous:
            self.verified_until=now+.48
        if chain or np.count_nonzero(region&(z>.76))>0:
            self.verified_until=-1.
        if now>self.verified_until:
            return super().obstructed(obs,x,y,z,f,l)
        # The surface is still an obstacle. Track all its visible points, and
        # keep clearance enforcement and depth-loss holds in NearNav.act.
        self.ped=None
        self.kept+=1
        points=np.column_stack((x[tall],y[tall]))
        for i,j in np.rint((points@self.rot.T+self.pos)/.04).astype(int):
            self.cells[i,j]=now
        return False

    def act(self,obs):
        action=super().act(obs)
        if self.last_reason!="rise" or not action[0]:return action
        v,w,h=action
        slow=np.clip((abs(obs["pitch"])-.115)*self.p.tilt_damping,0.,.14)
        return float(max(.24,self.p.speed_cap-slow)),w,float(self.p.lift_cap)


def run(job):
    r,c,drift,target=job
    env=create(r,drift)
    controller=PassagePair(c) if isinstance(c,SmallView) else NearNav(c)
    rec=trial(env,r,controller,drift,target)
    rec["plane_frames"]=getattr(controller,"kept",0)
    return rec


def order(m):
    return (m["collisions"]+m["edge_overruns"]+m["outage_failures"],
            m["falls"],-m["strict"],m["angle_ticks"],m["mean_time_s"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    original=Waypoint(**load("runs/pair_nav_q1/selection.json")["selected"])
    new=SmallView(**asdict(original))
    clearances=[new,replace(new,thin=.128,continuous=3,wheelbase=.23),
                replace(new,thin=.084,continuous=5,anticipation=.85),
                replace(new,thin=.107,continuous=4,gap=.349,width=.254),
                replace(new,thin=.103,continuous=3,gap=.31,width=.248,pace=.24)]
    speeds=[replace(new,speed_cap=v,lift_cap=h,tilt_damping=d)
            for v,h,d in ((.40,.072,0.),(.34,.052,0.),(.36,.065,.44),(.43,.079,.64),(.46,.073,.30),
                          (.50,.07,.25),(.53,.075,.0),(.40,.088,0.),(.37,.073,0.),(.49,.088,.50))]
    save(out/"protocol.json",dict(near_study="Go1 0.10 to 0.85 m nominal front/chin; fixed acceptance",
         previous=asdict(original),screen=13820100,validation=13820200,test=13821000,error=13821100))
    with ProcessPoolExecutor(args.workers) as pool:
        def measure(name,scenes,c,drift=False):
            return group(pool,out,name,scenes,c,drift,False,run)
        scene=[("unseen","indoor","indoor",i) for i in range(13820100,13820112)]
        a=[measure(f"desk{i}",scene,k,False)[0] for i,k in enumerate(clearances)]
        scene=[("dev_stress","curb","curb",i) for i in range(13820100,13820116)]
        b=[measure(f"curb{i}",scene,k,True)[0] for i,k in enumerate(speeds)]
        best=clearances[min(range(len(a)),key=lambda i:order(a[i]))]
        cand=[original,best]
        for i in sorted(range(len(b)),key=lambda i:order(b[i]))[:2]:
            cand.append(replace(best,speed_cap=speeds[i].speed_cap,lift_cap=speeds[i].lift_cap,
                                tilt_damping=speeds[i].tilt_damping))
        cases=[r for r in panel(13820200,8) if r[2] in ("indoor","curb","pedestrian","sidewalk","threshold")]
        scores=[measure(f"val{i}",cases,k,True)[0] for i,k in enumerate(cand)]
        index=min(range(1,len(cand)),key=lambda i:order(scores[i]))
        choice=cand[index]
        save(out/"selection.json",dict(profile=asdict(choice),index=index,validation=scores))
        report={}
        for name,scenes,drift in (("test",list(panel(13821000,10)),False),
             ("error",list(panel(13821100,10)),True),
             ("transfer",[*scenarios("4900"),*scenarios("5200")],False)):
            old,before=measure(name+"/before",scenes,original,drift)
            new,after=measure(name+"/after",scenes,choice,drift)
            report[name]=dict(before=old,after=new,paired=paired(before,after,"strict"))
            save(out/"summary.json",report)
    checks=[v["after"]["strict"]>=v["before"]["strict"] and v["after"]["falls"]<=v["before"]["falls"]
           and not any(v["after"][key] for key in ["collisions","edge_overruns","outage_failures","angle_ticks","speed_exceeded_ticks"])
           for v in report.values()]
    save(out/"gate.json",dict(promote=all(checks) and report["test"]["after"]["strict"]>report["test"]["before"]["strict"],
                               checks=checks))


if __name__=="__main__":main()
