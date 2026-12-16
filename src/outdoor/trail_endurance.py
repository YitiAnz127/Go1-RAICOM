"""100 metre uninterrupted Go1 circuit on unseen, stitched rigid height fields.
Every episode keeps a single plant, velocity history and actuator state. No
waypoint/pose resets at segment boundaries. The only goal is a terminal fix.
"""
import argparse
import json
import numpy as np
import mujoco
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from survey_ground import Surface,ROADS,record
from go1_terrain import Go1Walk
from terrain_suite import plant_parameters
from field_round import controller,verify_protocol,end_check,load,fingerprint,save,brief
from walk_gate_dec13 import paired


class Circuit(Surface):
    def __init__(self,seed,hard):
        super().__init__("mixed",seed,hard)
        rng=np.random.default_rng([seed,81033])
        self.order=rng.permutation([*ROADS,"mixed"]).tolist()
        parts=[]
        for i,kind in enumerate(self.order):
            patch=Surface(kind,seed+9283*(i+1),hard)
            parts.append(patch.grid[:,40:370])
        self.grid=np.pad(np.hstack(parts),((0,0),(40,90)),mode="constant")
        self.minimum=float(self.grid.min()-.025)
        self.span=float(self.grid.max()-self.minimum+.025)
        self.goal=(100.45,self.goal[1])
        self.kind="circuit"

    def install(self,root):
        super().install(root)
        n=self.grid.shape[1]
        half=.025*(n-1)
        field=root.find(".//hfield[@name='survey']")
        field.set("ncol",str(n))
        field.set("size",f"{half} 2.5 {self.span} .075")
        floor=root.find(".//geom[@name='floor']")
        floor.set("pos",f"{half-2} 0 {self.minimum}")

    def verify(self,plant):
        super().verify(plant)
        for i in range(6):
            j=83+330*i
            point=np.array([j*.05-2.,0.,1.5])
            hit=mujoco.mj_ray(plant.model,plant.data,point,np.array([0.,0.,-1.]),
                np.array([0,0,0,0,0,1],np.uint8),1,-1,np.empty(1,np.int32))
            if hit<0 or abs(1.5-hit-self.grid[50,j])>5.e-5:
                raise ValueError("Physical segment discontinuity")


class Continuous(Go1Walk):
    def __init__(self,seed,hard,params,plant_factory):
        self.seed=seed
        self.suite,self.fault,self.transfer="circuit",None,None
        self.scene=Circuit(seed,hard)
        self.robot=plant_factory(self.scene,**plant_parameters(params))
        self.scene.populate(self.robot.model)
        self.scene.attach(self.robot)
        self.body,self.feet,self.dt=self.robot.base,self.robot.foot_ids,.10

    def reset(self):
        obs=super().reset()
        self.scene.verify(self.robot)
        return obs


def load_route(cfg,seed,hard):
    agent,params,plant_factory=controller(cfg)
    env=Continuous(seed,hard,params,plant_factory)
    return env,agent


def check(job):
    tag,cfg,seed,hard=job
    env,agent=load_route(cfg,seed,hard)
    robot=env.robot
    clock=[]
    last=robot.step
    def tick(*args):
        state=last(*args)
        if not robot.warming and len(clock)<6 and robot.data.qpos[0] >= 16.5*(len(clock)+1):
            clock.append([float(robot.data.time),round(float(robot.data.qpos[0]),4),
                          round(float(robot.data.qpos[1]),4),float(robot.energy)])
        return state
    robot.step=tick
    try:
        result=record(env,agent,tag,deadline=390.)
    finally:del robot.step
    stop=end_check(robot) if result["reached"] else None
    steady=bool(result["strict"] and result["advance"]>=100. and len(clock)==6 and stop and stop["stable"])
    result.update(stable=steady,hold=stop,reason=robot.stop_reason,
                  crashed=bool(result["fallen"] or stop and stop["fallen"]),
                  worst_lean=robot.worst_lean,min_clearance=robot.min_height,order=env.scene.order,crossings=clock)
    if cfg.get("adaptation"):result.update(robot.walk.estimate_log())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--selection",type=Path,default=Path("runs/field_dec13/selection.json"))
    a=p.parse_args()
    verify_protocol()
    state=load(a.selection)
    cfg=state["config"]
    if state["sha"]:assert state["sha"]==fingerprint(cfg["weights"])
    candidates={"long":dict(method="long"),"classic":dict(method="classic"),"selected":cfg}
    a.output.mkdir(exist_ok=False,parents=True)
    protocol=dict(start=13833011,n=8,deadline=390.,goal=100.45,guards="same limits plus 1 second stop",
                  controllers=candidates)
    save(a.output/"protocol.json",protocol)
    report={}
    with ProcessPoolExecutor(a.workers) as pool:
        for hard in (False,True):
            name="stress" if hard else "standard"
            rows={tag:[None]*8 for tag in candidates}
            work={pool.submit(check,(tag,policy,13833011+i+100*int(hard),hard)):(tag,i) for i in range(8)
                  for tag,policy in candidates.items()}
            for future in as_completed(work):
                tag,i=work[future]
                r=rows[tag][i]=future.result()
                print(name,tag,i,"stable",r["stable"],round(r["advance"],2),"m",r["reason"],flush=True)
                save(a.output/f"{name}.json",rows)
            report[name]={k:dict(**brief(v),net_m=[r["advance"] for r in v]) for k,v in rows.items()}
            report[name]["paired"]=paired(rows["classic"],rows["selected"],"stable")
            save(a.output/"summary.json",report)
