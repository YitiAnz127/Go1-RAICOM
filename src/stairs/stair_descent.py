"""Stage-specific tuning after contact-assisted ascent of a three-tier stair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np

from course_scene import FOOT_RADIUS
from experiment import save_json
from joint_data import TRAIN_SEED
from large_stairs import StairTrials
from stair_support_dynamics import SupportController, SupportEnv, SupportGait
from hard_course_search import make_panel

SOURCE=Path("runs/foot_support_expanded_20261210")


class DownSteps(SupportController):
    def __init__(self,env,params):
        super().__init__(env,params)
        self.sign=env.trial.side
        self.edges=np.sort(np.asarray(env.layout.stair_halves))
        self.end_forward=env.layout.exit_plane+.29+self.nominal_x

    def body_reference(self,center,anchors,pitch):
        center[1]+=.012*self.sign
        center[0]+=.16*(1.05-anchors[:,0].mean())
        pitch=np.clip(pitch,-self.p.pitch_limit,.16)
        c,s=np.cos(pitch),np.sin(pitch)
        sign=self.sign
        return np.array([[0.,-sign,0.],[sign*c,0.,-sign*s],[s,0.,c]])

    def select_foot(self):
        actual=self.feet
        forward=actual[:,1]*self.sign
        available=[i for i in (0,2,1,3) if self.end_forward[i]-forward[i]>.012]
        if not available:
            self.handoff=True
            return
        self.leg=min(available,key=lambda i:forward[i]-self.nominal_x[i])
        foot=self.leg
        self.stance=actual.copy()
        self.start=actual[foot].copy()
        x=min(self.end_forward[foot],forward[foot]+self.p.stride)
        next_edges=self.edges[(self.edges>forward[foot]+.012)&(self.edges<x+.038)]
        if len(next_edges):
            e=next_edges.min()
            x=max(x,e+.047)
            later=self.edges[self.edges>e+.003]
            if len(later):
                x=min(x,later.min()-.041)
        xy=np.array([1.05-self.sign*np.sign(self.offsets[foot])*.14,self.sign*x])
        self.end=np.r_[xy,self.env._surface_height(xy[None,:])[0]+FOOT_RADIUS-.002]
        self.t=0
        self.n_moves+=1


@dataclass(frozen=True)
class Descent:
    turn_rate: float
    move_threshold: float
    downhill_command: float
    extension: float
    switch_y: float = 2.0


class DescentEnv(SupportEnv):
    profile=None

    def reset(self,*,seed=None,options=None):
        self.down_controller=None
        self.on_top=False
        return super().reset(seed=seed,options=options)

    def _reference(self,xy,yaw,to_body):
        base=super()._reference(xy,yaw,to_body)
        if self.profile is None or not self.path_index or not self.on_top:
            return base
        s=self.profile
        error=(self.layout.exit_yaw-yaw+np.pi)%(2*np.pi)-np.pi
        base[2]=np.clip(2.9*error,-s.turn_rate,s.turn_rate)
        if abs(error)<s.move_threshold:
            world=self.path[-1]-xy
            base[:2]=np.clip(to_body @ (2.2*world),[-.40,-.28],[s.downhill_command,.28])
        return base

    def control(self,obs,gait,settings):
        if len(self.judge.top_feet)==4:
            self.on_top=True
        nominal=super().control(obs,gait,settings)
        if self.profile is None or not self.path_index or not self.on_top:
            return nominal
        profile=self.profile
        xy,rotation,yaw,to_body=self._kinematics()
        error=abs((self.layout.exit_yaw-yaw+np.pi)%(2*np.pi)-np.pi)
        if error<.30 and xy[1]*self.trial.side>profile.switch_y and self.down_controller is None:
            down=replace(settings,stride=.175,shift_ticks=6,swing_ticks=10,settle_ticks=2,
                         body_height=.258,clearance=.033,lean=.95,shift_fraction=.65,footprint=.165)
            self.down_controller=DownSteps(self,down)
        if self.down_controller and not self.down_controller.handoff:
            torque=self.down_controller.action()
            if torque is not None:
                return torque
        feet=self.sim.data.geom_xpos[self.sim.feet_ids,:2]
        drop=self._surface_height(feet)-self._surface_height(feet+to_body.T@np.array([.105,0.]))
        rear_high=max(0.,self._surface_height(feet)[2:].mean()-self._surface_height(feet)[:2].mean())
        response=profile.extension*np.clip(rear_high/self.layout.riser,0,2)
        correction=np.r_[-np.repeat(response,2),np.repeat(response*.8,2)]
        correction-=profile.extension*.45*np.clip(drop/self.layout.riser,0,1)
        pose=nominal.copy().reshape(4,3)
        pose[:,1]+=.50*correction
        pose[:,2]-=correction
        return np.clip(pose.ravel(),-2,2)


trials=None
env=None


def initialize():
    global trials,env
    trials=StairTrials()
    env=DescentEnv(task="stairs",bank=(),speed_guide=trials.env.speed_guide,hop=trials.env.hop)


def run_one(item):
    case,lag,configuration=item
    support,descent=configuration
    settings=SupportGait(**support) if support is not None else None
    env.profile=Descent(**descent) if descent else None
    env.lag=lag
    obs,_=env.reset(seed=TRAIN_SEED,options={"case":case})
    while True:
        command=env.control(obs,trials.actor,settings)
        obs,_,done,timeout,info=env.step(command)
        if done or timeout:
            return [int(info["score"]),int(info["fallen"]),int(info["timeout"]),int(info["off_course"]),
                    int(info["stairs_top_feet"]),int(info["numeric_failure"])]


def batch(pool,cases,plans):
    values=list(pool.map(run_one,((c,lag,plan) for c,lag in cases for plan in plans),chunksize=2))
    return np.asarray(values).reshape(len(cases),len(plans),6)


def metrics(data):
    return {"n":len(data),"full":int(np.sum(data[:,0]==30)),"falls":int(data[:,1].sum()),
            "timeout":int(data[:,2].sum()),"off_course":int(data[:,3].sum()),"numeric":int(data[:,5].sum())}


def rank(data):
    return (-int(np.sum(data[:,0]==30)),-int(data[:,0].sum()),int(data[:,1].sum()),int(data[:,3].sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if not 1<=args.workers<=16:
        parser.error("workers must be in [1,16]")
    args.output.mkdir(parents=True,exist_ok=False)
    selected=json.loads((SOURCE/"selection.json").read_text())["candidates"]["fixed"]["index"]
    models=json.loads((SOURCE/"catalog.json").read_text())["plans"]
    ascent=models[selected]
    develop=make_panel("stairs","refine",4)
    validation=make_panel("stairs","landing_validation",6)
    # New poses and shapes; no descent candidate uses this panel for selection.
    test=[]
    rng=np.random.default_rng(np.random.SeedSequence([TRAIN_SEED,5721]))
    for c,lag in make_panel("stairs","landing_test",16):
        height=(.051,.064,.078,.087)[c.trial.level]
        tr=replace(c.trial,start_y=float(rng.uniform(-.125,.125)),start_yaw=float(rng.uniform(-.22,.22)),
                   friction=float(rng.uniform(.44,1.13)),payload_kg=float(rng.uniform(0,1.05)))
        geom=replace(c.geometry,height=height,outer=float(rng.choice((.537,.568,.602))),
                     tread=float(rng.choice((.118,.137))))
        test.append((replace(c,case_id="descent-"+c.case_id,trial=tr,geometry=geom),lag))
    plans=[(ascent,None)]
    for y in (.10,.24,2.0):
        for rate,threshold,speed in ((.78,.32,.36),(1.06,.46,.53),(1.15,.60,.47)):
            for extension in (.06,.23):
                plans.append((ascent,asdict(Descent(rate,threshold,speed,extension,y))))
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        training=batch(pool,develop,plans)
        ordered=sorted(range(1,len(plans)),key=lambda i:rank(training[:,i]))
        finalists=[plans[0],*[plans[i] for i in ordered[:4]]]
        val=batch(pool,validation,finalists)
        winner=min(range(len(finalists)),key=lambda i:rank(val[:,i]))
        print(json.dumps({"event":"selected","winner":winner,
                          "validation":[metrics(val[:,i]) for i in range(len(finalists))]}),flush=True)
        selected_plans=[(None,None),plans[0],finalists[winner]]
        if winner==0:
            first_two=batch(pool,test,selected_plans[:2])
            observed=np.concatenate((first_two,first_two[:,1:2]),axis=1)
        else:
            observed=batch(pool,test,selected_plans)
    save_json(args.output/"summary.json",{"training_seed":TRAIN_SEED, "plan":finalists[winner],
              "validation":[metrics(val[:,i]) for i in range(len(finalists))],"selected":winner,
              "test":{k:metrics(observed[:,i]) for i,k in enumerate(("previous","ascent","new"))},
              "episodes":[{"case":c.to_json(),"lag":d,"rows":values.tolist()} for (c,d),values in zip(test,observed)]})
    print(json.dumps({"event":"complete","test":[metrics(observed[:,i]) for i in range(3)]}),flush=True)


if __name__=="__main__":
    main()
