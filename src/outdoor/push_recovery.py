"""Unannounced lateral perturbations; physical forces, no pose or velocity resets."""
import math
import numpy as np

from field_round import full_environment


class Pulses:
    def __init__(self,seed,hard,body):
        rng=np.random.default_rng([seed,64733])
        self.body=body
        self.schedule=[]
        sign=rng.choice((-1.,1.))
        self.scores=[]
        self.index=-1
        self.steps=0
        for i,t in enumerate((3.7,11.3,20.1)):
            t+=float(rng.uniform(-.40,.40))
            t=round(t/.02)*.02
            strength=rng.uniform(60.,83.) if hard else rng.uniform(37.,52.)
            self.schedule.append((t,float(sign*strength*(-1)**i)))

    def apply(self,model,d,t):
        d.xfrc_applied[self.body,:3]=0.
        for start,force in self.schedule:
            if start-1.e-8<=t<start+.12-1.e-8:
                d.xfrc_applied[self.body,1]=force
                self.steps+=1

    def record(self,plant):
        d=plant.data
        t=d.time
        if self.index+1<len(self.schedule) and t>=self.schedule[self.index+1][0]-1.e-8:
            self.index+=1
            begin,force=self.schedule[self.index]
            self.scores.append(dict(contact_s=begin,lateral_N=force,peak_lean=0.,
                                    peak_lateral_mps=0.,settled_s=None,
                                    origin=d.qpos[:2].tolist(),max_offset=0.))
            self.count=0
        if self.index<0:return None
        item=self.scores[-1]
        dt=t-item["contact_s"]
        if dt>3.12:return None
        tilt=math.degrees(math.acos(np.clip(d.xmat[self.body,8],-1.,1.)))
        y=abs(float(d.qvel[1]))
        item["peak_lean"]=max(item["peak_lean"],tilt)
        item["peak_lateral_mps"]=max(item["peak_lateral_mps"],y)
        item["max_offset"]=max(item["max_offset"],abs(float(d.qpos[1]-item["origin"][1])))
        # 0.30 continuous seconds upright, forward and under control.
        settled=(dt>=.12 and tilt<10. and y<.17 and np.linalg.norm(d.qvel[3:5])<1.18 and d.qvel[0]>.10)
        self.count=self.count+1 if settled else 0
        if self.count>=15 and item["settled_s"] is None:item["settled_s"]=round(dt-.12,4)
        if dt<.12+1e-8:return "push_left" if item["lateral_N"]>0 else "push_right"
        return "recover" if item["settled_s"] is None else "steady"

    def report(self):
        ok=(len(self.scores)==3 and self.steps==180 and all(
            row["settled_s"] is not None for row in self.scores))
        return dict(events=self.scores,all_recovered=ok,force_steps=self.steps)


def assemble(cfg,seed,stress):
    env,controller=full_environment(cfg,"ripples",seed,stress)
    plant=env.robot
    pulses=Pulses(seed,stress,plant.base)
    env.scene.update=pulses.apply
    step=plant.step
    def measured(*a):
        status=step(*a)
        if not plant.warming:
            plant.disturbance=pulses.record(plant)
        return status
    plant.step=measured
    env.pulses=pulses
    return env,controller
