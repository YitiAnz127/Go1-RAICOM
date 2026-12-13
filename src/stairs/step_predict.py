"""Predict the consequence of pending joint targets using a nominal Go1 plant.

The predictor gets no test payload or friction. Its ground model uses the same
biased stair registration as the planner. It never steps the evaluator's plant.
"""
import argparse
from dataclasses import dataclass,replace,asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
import torch
from course_scene import ContactSimulator,make_scene
from step_study import (Mode,Stair,cases,prior,designs,init,evaluate,run,stats,score,read,save,OLD,Path)
import raistair_fit


@dataclass(frozen=True)
class Preview(Mode):
    phases: str=""
    blend_obs: float=1.
    preview_ms: int=20
    correct_swing: bool=False
    limit_velocity: float=0.
    brake_turn: float=0.
    fall_gain: float=0.


def option(p,**kw):
    return replace(Preview(**asdict(p)),**kw)


class Forecast(Stair):
    def configure(self,plan,bias):
        if not isinstance(plan,Preview):
            plan=option(plan)
        super().configure(plan,bias)
        self.ghost=None
        self.lookahead_active=False
        self.ghost_ticks=0

    def prepare(self):
        # A fixed mass estimate on a nominal surface. The shape is the known
        # course geometry with a noisy registration, not a copy of the test state.
        g=replace(self.case.geometry,height=float(self.layout.riser+self.bias[2]))
        model,_=make_scene("stairs",self.trial.level,self.trial.side,g)
        twin=ContactSimulator(self.policy,model)
        twin.start_limit_audit()
        twin.monitor_limits=False
        twin.configure_servo(self.servo_profile)
        twin.n_substeps=round(self.option.preview_ms/1000./self.servo_profile["dt"])
        for i in twin.surfaces:
            model.geom_friction[i,0]=.74
            if i in twin.stairs:
                model.geom_pos[i,:2]+=self.bias[:2]
        trunk=model.body("trunk")
        trunk.inertia[:]*=1.+.56/trunk.mass[0]
        trunk.mass[:]+=.56
        mujoco.mj_setConst(model,twin.data)
        self.ghost=twin

    def predict(self):
        if self.ghost is None:self.prepare()
        src=self.sim
        g=self.ghost
        g.data.qpos[:]=src.data.qpos
        g.data.qvel[:]=src.data.qvel
        g.data.qacc_warmstart[:]=0.
        g.data.time=src.data.time
        g.data.xfrc_applied[:]=0
        queued=self.pending_targets[0]
        scale=np.float32(src.spec["control"]["action_scale"])
        g.data.ctrl[:]=src.default_pose+queued*scale
        g.physics_step()
        g.observation_last_action[:]=src.last_action
        g.last_action[:]=queued
        g.command[:]=src.command
        if g.phase is not None:
            g.observation_phase[:]=src.phase
            g.phase[:]=src.phase
        self.ghost_ticks+=1
        return g

    def phase(self):
        if self.path_index or self.retired:return "d"
        return "a" if self.controller is None else "s"

    def _observation(self):
        self.lookahead_active=bool(self.pending_targets and self.phase() in self.option.phases)
        if not self.lookahead_active:
            return super()._observation()
        real=self.sim
        self.sim=self.predict()
        try:
            return super()._observation()
        finally:
            self.sim=real

    def control(self,obs,gait,settings):
        if not self.lookahead_active or self.ghost is None:
            return super().control(obs,gait,settings)
        real=self.sim
        self.sim=self.ghost
        if self.controller is not None:
            self.controller.sim=self.ghost
        try:
            return super().control(obs,gait,settings)
        finally:
            self.sim=real
            if self.controller is not None:
                self.controller.sim=real

    def begin_exit(self):
        super().begin_exit()
        if self.ghost is not None:
            self.ghost.configure_servo(self.sim.guard_profile)
            self.ghost.n_substeps=round(self.option.preview_ms/1000./self.servo_profile["dt"])


def start():
    init()
    raistair_fit.env=Forecast(read(OLD))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    data=[r for r in cases(960141,(82,90),40,shift="half") if r["delay"]==1]
    library=list(designs())
    plans=[None]
    for idx in (9,1):
        p=library[idx]
        for phases in ("","d","ad","asd","as"):
            plans.append(option(p,phases=phases))
    plans+=[option(library[9],phases="asd",preview_ms=t) for t in (10,16)]
    with ProcessPoolExecutor(a.workers,initializer=start) as pool:
        report=evaluate(pool,a.output,'forecasts',data,plans)
    order=sorted(range(len(plans)),key=lambda i:score(report[i]["stats"]),reverse=True)
    save(a.output/'summary.json',dict(order=order,stats=[r['stats'] for r in report]))
    print(order,flush=True)


if __name__=="__main__":
    main()
