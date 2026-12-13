"""Continuous Go1 slalom -> registration -> stair ascent, turn and descent.

A constructed straight connector links two existing RAICOM segments. Both
segments use the original scores and a shared 500 Hz contact model. Only the
stage judge and command source switch. This is not a complete event course.
"""
from collections import deque,Counter
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import xml.etree.ElementTree as ET
import argparse,math
import numpy as np
import torch
import mujoco
from stable_baselines3 import PPO
from course_scene import baffle_layout,stair_layout,add_box,CourseTrial
from course_env import MAX_STEPS
from course_rules import CourseJudge
from joint_data import JointCase,TRAIN_SEED
from precision_walk import Slalom,Tuning
from step_optimize import Meter
from step_predict import Forecast,cases
from step_finish import limit_ok,recovery_record
from riser_contact import MANIFEST,CHOICE
from inspection_env import VENDOR
import raistair_fit as trial
from outdoor_fit import save
from walk_gate_dec13 import paired,load

START=-2.85


@dataclass(frozen=True)
class Link:
    immediate:bool=False
    speed:float=.32
    aim:float=-.015
    transverse:float=2.2
    turn:float=2.9
    rest:int=0


def model_for(case,level,side):
    xml=ET.parse(VENDOR/"assets/go1/walk.xml").getroot()
    world=xml.find("worldbody")
    trunk=world.find("body")
    for body in trunk.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class")=="visual":body.remove(geom)
            else:geom.attrib.update(contype="2",conaffinity="0",condim="3")
    fixture=add_box(trunk,"fixture",(.215,0,.055),(.08,.092,.041),".22 .26 .30 1")
    fixture.attrib.update(contype="2",conaffinity="0",mass="0")
    asset=xml.find("asset")
    for mesh in asset.findall("mesh"):asset.remove(mesh)
    xml.find(".//geom[@name='floor']").set("conaffinity","2")
    gate=baffle_layout(world,level,side)
    for geo in world.findall("geom"):
        if geo.get("name","").startswith("baffle_"):
            x,y,z=map(float,geo.get("pos").split())
            geo.set("pos",f"{x+START} {y} {z}")
    layout=replace(gate,route=tuple((x+START,y) for x,y in gate.route),
                   entry_x=gate.entry_x+START,exit_plane=gate.exit_plane+START)
    stairs=stair_layout(world,case.trial.level,case.trial.side,case.geometry)
    return mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode")),layout,stairs


class Timeline(Meter):
    def physics_step(self):
        super().physics_step()
        self.any_contact |= bool(self.touched_baffles)
        self.floor_touch |= self.hard_floor
        self.any_tilt |= self.data.xmat[self.model.body("trunk").id,8]<.65
        self.frames+=1
        if self.recording is not None:
            self.recording.append(self.data.qpos.copy())


class StairSegment(Forecast):
    def attach(self,passage,layout):
        self.sim=passage.sim
        self.layout=layout
        self.last_queued=passage.lagged

    def fresh(self,case,lag):
        # The command queue and actor history must correspond to the actual last stride.
        s=self.sim
        initial=s.data.qpos.copy(),s.data.qvel.copy(),float(s.data.time)
        self.active=False
        self.skill.fill(0.)
        self.decisions=0
        self.last_info=None
        self.lag=lag
        self.case=case
        self.trial=case.trial
        self.kind="stairs"
        self.trunk=s.model.body("trunk").id
        self.path=np.asarray(self.layout.route)
        self.path_index=0
        self.step_count=0
        self.max_steps=MAX_STEPS["stairs"]
        self.peak_tilt=0.
        self.had_stair_contact=False
        self.last[:]=s.last_action
        self.judge=CourseJudge("stairs")
        self.controller=self.down_controller=self.handoff_tick=self.final_support=None
        self.retired=self.on_top=False
        self.cross_step=self.hop_start=None
        self.previous_speed.fill(0.)
        self.pending_targets=deque()
        if lag:self.pending_targets.append(self.last_queued.copy())
        self.np_random=np.random.default_rng(TRAIN_SEED)
        assert s.spec["observation"]["fields"]==self.policy.spec["observation"]["fields"]
        s.policy=self.policy
        s.spec=self.policy.spec
        self.motor_obs=self._observation()
        assert np.array_equal(initial[0],s.data.qpos) and np.array_equal(initial[1],s.data.qvel)
        assert initial[2]==s.data.time


def setup():
    global passage,slalom_actor
    torch.set_num_threads(1)
    passage=Slalom()
    passage.policy.spec["default_qpos"][0]=START
    passage.tune=Tuning(MANIFEST["motion_profiles"]["baffle"])
    slalom_actor=PPO.load(MANIFEST["baffle"],device="cpu")
    trial.env=StairSegment(MANIFEST)
    trial.actor=PPO.load(MANIFEST["stairs"],device="cpu")


def state(s):
    m=s.data.xmat[s.model.body("trunk").id].reshape(3,3)
    return dict(t=float(s.data.time),xy=s.data.qpos[:2].tolist(),yaw=math.atan2(m[1,0],m[0,0]),
                speed=float(np.linalg.norm(s.data.qvel[:2])),stance=int(np.sum(s.contact_levels>=0)),
                speed_ticks=int(s.rate_excess),angle_ticks=int(s.angle_excess))


def line_up(p):
    s=passage.sim
    if p.immediate:return True
    for _ in range(225):
        xy,_,yaw,to_body=passage._kinematics()
        aim=np.array([p.aim,0.])+passage.offset
        e=aim-xy
        if abs(e[0])<.065 and abs(e[1])<.075 and abs(yaw)<.155:
            for j in range(p.rest):
                passage.send(np.zeros(3),None)
            return True
        v=np.clip(1.95*e[0],-.22,p.speed)
        if .065<=abs(e[0]) and abs(v)<.21:v=math.copysign(.21,v)
        if abs(e[0])<.025:v=0.
        lateral=np.clip(p.transverse*e[1],-.21,.21)
        target=np.r_[to_body@np.array([v,lateral]),np.clip(-p.turn*yaw,-.69,.69)]
        passage.send(target,None)
        if s.floor_touch or s.any_tilt or s.any_contact or s.data.qpos[0]>.16:return False
    return False


@torch.inference_mode()
def run(job,*,recording=None):
    input_row,config=job
    entry=input_row["stairs"]
    case=JointCase.from_json(entry["case"])
    walk=CourseTrial(**input_row["walk"])
    passage.delay=entry["delay"]
    passage.offset=np.asarray(input_row["shift"])
    m,layout,stair=model_for(case,walk.level,walk.side)
    s=Timeline(passage.policy,m)
    s.reset_contacts()
    s.any_tilt=s.any_contact=s.floor_touch=False
    s.frames=0
    s.recording=recording
    root=m.body("trunk")
    key=("baffle",walk.level,walk.side,None)
    passage.simulators={key:(s,layout,float(root.mass[0]),root.inertia.copy())}
    o,_=passage.reset(options={"trial":walk})
    data=s.data
    while True:
        o,_,done,timeout,info=passage.step(slalom_actor.predict(o,deterministic=True)[0])
        if done or timeout:break
    first=state(s)
    ok=info["score"]==20
    aligned=bool(ok and line_up(config))
    change=state(s)
    stairs=None
    tail=None
    if aligned and not (s.floor_touch or s.any_tilt or s.any_contact):
        trial.env.attach(passage,stair)
        stairs=trial.rollout((entry,CHOICE))
        if stairs["passed"]:tail=recovery_record(trial.env,True)
    passed=bool(stairs and stairs["passed"] and not (s.any_contact or s.floor_touch or s.any_tilt))
    valid=bool(passed and limit_ok(s) and tail["stable"])
    assert s.data is data and passage.sim is s
    assert s.audit_steps==10*s.frames and abs(data.time-.02*s.frames)<1e-7
    return dict(case_id=case.case_id,level=walk.level,mm=round(1000*case.geometry.height),lag=entry["delay"],
                baffle=ok,aligned=aligned,passed=passed,stable=valid,contacts=bool(s.any_contact),
                fall=bool(s.any_tilt or s.floor_touch or info["fallen"] or
                       (stairs and stairs["fallen"]) or (tail and tail["tail_fall"])),
                limits=not limit_ok(s),peak_rate=s.peak_rate,peak_effort=s.peak_effort,
                total_s=s.data.time,substeps=s.audit_steps,baffle_exit=first,at_stairs=change,
                stairs=stairs,tail=tail)


def scenarios(seed,n,hard=False):
    rng=np.random.default_rng(seed+1209)
    result=[]
    for i,r in enumerate(cases(seed,[48,56,64,73,82,90],n//6,shift=hard,wide=hard)):
        tr=CourseTrial(**r["case"]["trial"])
        b=replace(tr,kind="baffle",level=int(rng.integers(3)),side=int(rng.choice((-1,1))))
        bias=rng.uniform(-.015,.015,2).tolist() if hard else [0.,0.]
        result.append(dict(stairs=r,walk=asdict(b),shift=bias))
    return result


def summarize(rows):
    d={k:sum(r[k] for r in rows) for k in ("baffle","aligned","passed","stable","contacts","fall","limits")}
    d.update(n=len(rows),time=float(np.mean([r["total_s"] for r in rows])),
        where=dict(Counter((r["stairs"]["phase"] if r["stairs"] else "baffle" if not r["baffle"]
                            else "registration") for r in rows if not r["stable"])))
    return d


def group(pool,folder,name,entries,profiles):
    save(folder/(name+"_protocol.json"),dict(inputs=entries,approaches=list(map(asdict,profiles))))
    stream=iter(pool.map(run,((r,c) for c in profiles for r in entries)))
    stats=[];parts=[]
    for i,profile in enumerate(profiles):
        records=[next(stream) for _ in entries]
        m=summarize(records)
        if i:m["paired"]=paired(parts[0],records,"stable")
        stats.append(m);parts.append(records)
        save(folder/f"{name}_{i}.json",dict(summary=m,episodes=records))
        print(name,i,m,flush=True)
    return stats


def score(m):
    return (m["stable"]-.65*m["fall"]-.8*m["contacts"]-.34*m["limits"],-m["time"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    o=a.output
    o.mkdir(exist_ok=False,parents=True)
    options=[Link(immediate=True),Link(),Link(rest=21),Link(speed=.255,aim=-.065,rest=14),
             Link(speed=.36,aim=-.04,transverse=3.2,turn=3.8,rest=8)]
    with ProcessPoolExecutor(a.workers,initializer=setup) as pool:
        dev=group(pool,o,"dev",scenarios(13818001,24),options)
        ids=[0,*sorted(range(1,len(options)),key=lambda i:score(dev[i]),reverse=True)[:2]]
        val=group(pool,o,"val",scenarios(13818011,36,True),[options[i] for i in ids])
        j=max(range(1,len(ids)),key=lambda i:score(val[i]))
        selected=ids[j]
        save(o/"selection.json",dict(selected=selected,profile=asdict(options[selected]),validation=val))
        report={}
        for tag,seed,n,hard in (("test",13818041,120,False),("wide",13818057,72,True)):
            report[tag]=group(pool,o,tag,scenarios(seed,n,hard),[options[0],options[selected]])
            save(o/"summary.json",report)


if __name__=="__main__":main()
