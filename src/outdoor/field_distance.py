"""Held-out 100 m routes for simulated Go1. One continuous rollout per case and policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

import outdoor_fit as study
from outdoor_incline import InclineControl, protocol
from go1_ground.terrain import Scene, Box, _geom, _vec


class Road(Scene):
    def install(self,root):
        super().install(root)
        slab=root.find(".//geom[@name='terrain_walkway']")
        slab.set("pos",_vec((50.,0,-.1)))
        slab.set("size",_vec((55.,self.half_width,.1)))
        for i,(a,h) in enumerate(self.hills):
            for j,(start,end,low,high) in enumerate(((a,a+1.,0.,h),(a+1.,a+2.3,h,h),(a+2.3,a+3.3,h,0.))):
                pitch=np.arctan2(high-low,end-start)
                geom=_geom(root.find("worldbody"),f"terrain_hill_{i}_{j}","box",
                           ((start+end)/2+.02*np.sin(pitch),0,(low+high)/2-.02*np.cos(pitch)),
                           (np.hypot(end-start,high-low)/2,self.half_width,.02),
                           ".58 .56 .55 1",quat=_vec((np.cos(pitch/2),0,-np.sin(pitch/2),0)))
                geom.attrib.update(priority="1",solref=".005 1",friction=_vec((self.friction,.01,.01)))


def road(layout,seed):
    rng=np.random.default_rng(seed)
    base=study.make_scene("sidewalk",seed,heldout=True)
    boxes,ridges,hills=[],[],[]
    for i in range(10):
        start=1+9.9*i
        for j in (-1,0,1):
            x=start+rng.uniform(0,.10)
            while x<start+2.8:
                w=rng.uniform(.32,.64)
                boxes.append(Box(x+w/2,j*.48,w/2,.24,-.004,rng.uniform(.004,.046),f"patch_{len(boxes)}"))
                x+=w
        ridges.append((start+4,start+4.36,rng.uniform(.024,.067)))
        if layout=="hills":
            hills.append((start+5.2,rng.uniform(.12,.225)))
        else:
            ridges.append((start+7.8,start+8.2,rng.uniform(.024,.067)))
    obj=Road(**vars(replace(base,feature_x=1.,feature_end_x=98.5,half_width=.72,boxes=tuple(boxes),
                             seams=tuple(ridges),friction=float(rng.uniform(.56,.85)),goal=(100.,.0))))
    object.__setattr__(obj,"hills",hills)
    return obj


def start():
    study.OutdoorControl=InclineControl
    study.outdoor_scene=road
    protocol.PROTOCOL["time_limit_s"]=380.


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--manifest",type=Path,default=Path("runs/go1_prior_b/active_go1.json"))
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    cfg=json.loads(a.manifest.read_text())
    candidate=json.loads(Path("runs/incline_1212b/profile.json").read_text())
    profiles=[cfg["terrain_profile"],candidate]
    jobs=[(("outdoor",layout,"sidewalk",seed),Path(cfg["terrain_model"]),profile,None)
          for seed in range(8452700,8452704) for layout in ("pavement","hills") for profile in profiles]
    study.save(a.output/"protocol.json",dict(profiles=profiles,goal_m=100,limit_s=380,seeds=[8452700,8452703]))
    with ProcessPoolExecutor(a.workers,initializer=start) as pool:
        records=[]
        for r in pool.map(study.evaluate,jobs):
            records.append(r)
            print(r["layout"],r["seed"],r["passed"],r["fallen"],round(r["goal_progress_m"],2),flush=True)
            study.save(a.output/"episodes.json",records)
    result={}
    for name in ("pavement","hills"):
        group=[r for r in records if r["layout"]==name]
        result[name]={}
        for i,key in enumerate(("prior","candidate")):
            rows=group[i::2]
            result[name][key]=dict(**study.metrics(rows),progress=[r["goal_progress_m"] for r in rows])
    study.save(a.output/"summary.json",result)
