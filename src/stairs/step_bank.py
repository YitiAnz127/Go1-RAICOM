"""Full Go1 stair starts for the landing curriculum. Only training uses cached states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from dataclasses import replace,asdict
import torch
from step_predict import start,option,designs,cases,read,save,prior
from joint_data import JointCase
import raistair_fit
import numpy as np

HEIGHTS=(48,56,64,73,78,82,85,87,89,90,92,94)


def approach(r,i):
    first=list(designs())[1]
    if i==0:return option(first,phases="d")
    if i==1:return option(first,phases="asd")
    if i==2:return option(prior(r),phases="d")
    if i==3:return option(list(designs())[9],phases="d")
    raise ValueError(i)


def state(job):
    r,i=job
    mode=approach(r,i)
    env=raistair_fit.env
    if len(env.simulators)>85:env.simulators.clear()
    env.configure(mode,tuple(r["bias"]))
    ok=env.run_approach(JointCase.from_json(r["case"]),r["delay"])
    result=dict(id=r["case"]["case_id"],plan=i,step=env.step_count,
                reached=ok,fallen=env.last_info['fallen'],angle=env.sim.angle_excess,rate=env.sim.rate_excess,
                peak=env.sim.peak_effort)
    if ok:
        saved=env.snapshot()
        saved.update(plan=asdict(mode),bias=r['bias'],contact_levels=env.sim.contact_levels.tolist(),
                     body_at_turn=env.had_stair_contact,rotation=env.sim.data.xmat[env.trunk].tolist(),
                     foot_xyz=env.sim.data.geom_xpos[env.sim.feet_ids].tolist(),
                     up_angle=env.sim.angle_excess,up_rate=env.sim.rate_excess)
        return result,saved
    return result,None


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(a.workers,initializer=start) as pool:
        for name,seed,n in (("validation",961101,16),("train",961105,128)):
            data=cases(seed,HEIGHTS,n,shift="half")
            rng=np.random.default_rng(seed+1)
            # Generate a balanced mix of full-course entries, without resampling misses.
            jobs=[(r,0 if name=="validation" else int(rng.choice(4,p=[.58,.17,.10,.15]))) for r in data]
            save(a.output/(name+"_inputs.json"),jobs)
            rows,states=[],[]
            for r,s in pool.map(state,jobs,chunksize=1):
                rows.append(r)
                if s:states.append(s)
                if len(rows)%96==0:
                    print(name,len(rows),len(states),flush=True)
            save(a.output/(name+"_results.json"),rows)
            save(a.output/(name+".json"),states)
            print(name,dict(total=len(rows),reached=len(states),
                    groups=dict(Counter((c["lag"] for c in states)))),flush=True)


if __name__=="__main__":
    main()
