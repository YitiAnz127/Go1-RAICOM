"""Deterministic Go1 field courses on physical MuJoCo height fields.

The surface is a static height map, not a model of loose soil, grass or deformation.
No height field is exposed to the policy; the simulator supplies a local goal vector.
"""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import json
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from go1_terrain import Go1Walk,Go1Plant
from terrain_suite import plant_parameters
from go1_ground.terrain import _geom,MAX_DEPTH
from outdoor_incline import InclineControl
from descent_exit import ReturnControl

from src.resources import settings
BASE=settings(prior=True)
ROADS=("ripples","roots","cross_slope","rubble","mixed")
DIMS=(101,441)
X0=-2.
X1=20.
Y=2.5


def texture(rng,x,y,nx,ny):
    # Smooth interpolation across a coarse random lattice; same scale in every condition.
    a=rng.uniform(-1.,1.,(ny,nx))
    xx=(x-X0)/(X1-X0)*(nx-1)
    yy=(y+Y)/(2*Y)*(ny-1)
    ix,iy=np.minimum(xx.astype(int),nx-2),np.minimum(yy.astype(int),ny-2)
    u,v=xx-ix,yy-iy
    u=u*u*(3.-2.*u)
    v=v*v*(3.-2.*v)
    return (1-v)*((1-u)*a[iy,ix]+u*a[iy,ix+1])+v*((1-u)*a[iy+1,ix]+u*a[iy+1,ix+1])


def field(kind,seed,intensity):
    rng=np.random.default_rng(np.random.SeedSequence([seed,ROADS.index(kind),1111]))
    x,y=np.meshgrid(np.linspace(X0,X1,DIMS[1]),np.linspace(-Y,Y,DIMS[0]))
    h=.003*texture(rng,x,y,95,24)
    if kind in ("mixed","ripples","cross_slope"):
        h+=.058*np.sin(1.87*x+rng.uniform(-3,3))+.023*texture(rng,x,y,21,5)
    if kind in ("cross_slope","mixed"):
        # Alternating sign of lateral grade; peak inclination bounded by construction.
        h+=np.clip(y,-1.15,1.15)*(.125 if kind=="cross_slope" else .085)*np.sin(.69*x+rng.uniform(-2,2))
    if kind in ("roots","mixed"):
        for a in np.linspace(1.4,14.1,10)+rng.uniform(-.25,.25,10):
            width=rng.uniform(.074,.143)
            skew=rng.uniform(-.46,.46)
            h+=rng.uniform(.030,.068)*np.exp(-((x-a-skew*y)/width)**2)
    if kind in ("mixed","rubble"):
        h+=(.047 if kind=="rubble" else .028)*texture(rng,x,y,115,26)
        for i in range(25):
            pos=rng.uniform([.85,-.67],[14.6,.67])
            rx,ry=rng.uniform(.065,.175,2)
            h+=rng.uniform(.018,.062)*np.exp(-((x-pos[0])/rx)**2-((y-pos[1])/ry)**2)
    mask=np.minimum(np.clip((x-.6)/1.8,0,1),np.clip((16.0-x)/1.5,0,1))
    mask=mask*mask*(3-2*mask)
    return h*mask*intensity


class Surface:
    case="sidewalk"
    heldout=True
    loss_interval=None
    def __init__(self,kind,seed,stress):
        self.kind=kind
        self.seed=seed
        self.stress=stress
        rng=np.random.default_rng(np.random.SeedSequence([seed,ROADS.index(kind),1967]))
        self.intensity=float(rng.uniform(1.13,1.36) if stress else rng.uniform(.78,1.04))
        self.grid=field(kind,seed,self.intensity)
        self.start=(0.,float(rng.uniform(-.18,.18)))
        self.goal=(16.5,float(rng.uniform(-.25,.25)))
        self.heading=float(rng.uniform(-.15,.15))
        self.friction=float(rng.uniform(.38,.54) if stress else rng.uniform(.55,.93))
        self.load=float(rng.uniform(.7,1.2) if stress else rng.uniform(.18,.74))
        self.mount=np.array([.065,rng.uniform(-.025,.025),.098])
        self.minimum=float(self.grid.min()-.025)
        self.span=float(self.grid.max()-self.minimum+.025)
        self.xy=0.

    def update(self,model,data,t):
        pass

    def install(self,root):
        world=root.find("worldbody")
        for old in list(world.findall("geom")):
            if old.get("name")=="floor":world.remove(old)
        asset=root.find("asset")
        if asset is None:asset=ET.SubElement(root,"asset")
        ET.SubElement(asset,"hfield",name="survey",nrow=str(DIMS[0]),ncol=str(DIMS[1]),
                      size=f"{(X1-X0)*.5} {Y} {self.span} .075")
        ET.SubElement(world,"geom",name="floor",type="hfield",hfield="survey",
                      pos=f"{(X1+X0)*.5} 0 {self.minimum}",group="5",contype="1",conaffinity="2",
                      friction=f"{self.friction} .01 .001",priority="1",solref=".005 1",rgba=".54 .52 .41 1")

    def populate(self,model):
        model.hfield_data[:]=((self.grid-self.minimum)/self.span).ravel()

    def verify(self,plant):
        m=plant.model
        g=m.geom("floor")
        assert m.nhfield==1 and g.priority[0]==1 and g.contype[0] and g.conaffinity[0]
        assert abs(g.friction[0]-self.friction)<1e-9
        group=np.array((0,0,0,0,0,1),np.uint8)
        for i,j in ((50,40),(47,105),(54,237),(50,316)):
            xyz=np.array([X0+(X1-X0)*j/(DIMS[1]-1),-Y+2*Y*i/(DIMS[0]-1),1.])
            hit=mujoco.mj_ray(m,plant.data,xyz,np.array([0.,0.,-1.]),group,1,-1,np.empty(1,np.int32))
            if not np.isclose(1.-hit,self.grid[i,j],atol=5e-5):
                raise ValueError((i,j,1.-hit,self.grid[i,j]))

    def attach(self,robot):
        m,d=robot.model,robot.data
        trunk=m.body("trunk")
        mass=trunk.mass[0]
        delta=self.mount-trunk.ipos
        # Approximate diagonal inertia after moving the trunk's COM; principal axes unchanged.
        R=np.empty(9)
        mujoco.mju_quat2Mat(R,trunk.iquat)
        off=R.reshape(3,3).T@delta
        trunk.inertia[:]+=mass*self.load/(mass+self.load)*(float(off@off)-off*off)
        trunk.ipos[:]+=delta*self.load/(mass+self.load)
        trunk.mass[:]+=self.load
        mujoco.mj_setConst(m,d)


class FieldEnv(Go1Walk):
    def __init__(self,kind,seed,stress,profile,*,factory=Go1Plant):
        self.seed=seed
        self.suite,self.fault,self.transfer="survey",None,None
        self.scene=Surface(kind,seed,stress)
        self.robot=factory(self.scene,**plant_parameters(profile))
        self.scene.populate(self.robot.model)
        self.scene.attach(self.robot)
        self.body,self.feet,self.dt=self.robot.base,self.robot.foot_ids,.10
    def reset(self):
        obs=super().reset()
        self.scene.verify(self.robot)
        return obs


def summarize(rows):
    m={"n":len(rows)}
    for k in ("reached","strict","fallen","exited","timeout","collision","angle_excess","overspeed"):
        m[k]=sum(int(r[k]) for r in rows)
    for k in ("distance","advance","elapsed","energy","angular95","inclination95","speed","trigger_count"):
        m[k]=float(np.mean([r[k] for r in rows]))
    m["by_kind"]={kind:[sum(r['strict'] for r in rows if r['kind']==kind),
                           sum(r['kind']==kind for r in rows)] for kind in ROADS if any(r['kind']==kind for r in rows)}
    return m


def simulate(args):
    kind,seed,stress,variant,settings=args
    profile=dict(BASE["terrain_profile"])
    if variant=="long":profile.update(descent_speed=.44,level_exit=True)
    profile.update(settings)
    env=FieldEnv(kind,seed,stress,profile)
    cls=ReturnControl if variant=="long" else InclineControl
    agent=cls(Path(BASE["terrain_model"]),"learned",profile)
    return record(env,agent,variant)


def record(env,agent,variant,deadline=76.,perturb=None):
    obs=env.reset()
    scene=env.scene
    plant=env.robot
    body=env.body
    data=plant.data
    origin=data.qpos[:2].copy()
    angular=[]
    heights=[]
    drift=0.
    max_y=0.
    distance=joules=0.
    causes=Counter()
    last=origin
    exited=fallen=collision=reached=False
    while obs["t"] < deadline-1.e-8:
        action=agent.act(perturb(obs) if perturb else obs)
        causes[agent.last_reason]+=1
        obs,info=env.step(action)
        xy=data.qpos[:2].copy()
        distance+=float(np.linalg.norm(xy-last))
        last=xy
        joules+=info["work_j"]
        max_y=max(max_y,abs(xy[1]))
        exited=bool(max_y>1.48)
        if obs["speed"]>.1:
            angular.append(float(np.degrees(np.linalg.norm(data.qvel[3:6]))))
            heights.append(float(np.degrees(math.acos(np.clip(data.xmat[body,8],-1.,1.)))))
        fallen,collision,reached=info["fallen"],info["collision"],info["reached"]
        if fallen or collision or reached or exited:break
    elapsed=float(obs["t"])
    excess=float(max(0.,np.max(plant.q_max-plant.command_limits[:,1]),
                       np.max(plant.command_limits[:,0]-plant.q_min)))
    ok=bool(reached and not(fallen or collision or exited or plant.speed_exceeded or plant.position_exceeded)
            and plant.max_effort<=1.00001)
    record=dict(kind=scene.kind,seed=int(scene.seed),stress=bool(scene.stress),method=variant,
        friction=scene.friction,payload=scene.load,intensity=scene.intensity,amplitude_m=float(np.ptp(scene.grid)),
        reached=bool(reached),strict=ok,fallen=bool(fallen),collision=bool(collision),exited=exited,
        angle_excess=bool(plant.position_exceeded),overspeed=bool(plant.speed_exceeded),
        timeout=bool(elapsed>=deadline-1e-8 and not reached),speed_ticks=plant.speed_exceeded,
        angle_ticks=plant.position_exceeded,peak_limit_difference=excess,max_speed_ratio=plant.max_speed,
        effort_ticks=plant.effort_at_limit,peak_effort=plant.max_effort,elapsed=elapsed,distance=distance,
        advance=float(xy[0]-origin[0]),energy=joules,speed=distance/elapsed,position=xy.tolist(),
        max_y=float(max_y),angular95=float(np.percentile(angular or [0.],95)),
        inclination95=float(np.percentile(heights or [0.],95)),behavior=dict(causes),
        trigger_count=sum(v for k,v in causes.items() if k in ("confirmed_grade","verified_descent")))
    env.close()
    return record


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from outdoor_fit import save
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--seeds",type=int,default=4)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    groups={}
    with ProcessPoolExecutor(a.workers) as pool:
        for phase in ("ordinary","stress"):
            for variant in ("current","long"):
                jobs=[(kind,9732100+i,phase=="stress",variant,{})
                      for i in range(a.seeds) for kind in ROADS]
                rows=list(pool.map(simulate,jobs))
                m=summarize(rows)
                print(phase,variant,m,flush=True)
                tag=phase+"_"+variant
                save(a.output/f"{tag}.json",dict(metrics=m,episodes=rows))
                groups[tag]=m
                save(a.output/"summary.json",groups)


if __name__=="__main__":main()
