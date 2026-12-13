"""Simulation diagnostic for contact order, limit events and fall dynamics. Training scenes only."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import numpy as np
import raistair_fit
from step_study import cases, designs, run, save
from step_predict import start, option


def trace(job):
    folder,row,plan=job
    env=raistair_fit.env
    ob=env._actuate
    trace=[]
    events=Counter()
    def observed(action,xy,yaw,to_body):
        reply=ob(action,xy,yaw,to_body)
        sim=env.sim
        d=sim.data
        m=sim.model
        c=env.controller
        landing=bool(c and c.leg is not None)
        feet=d.geom_xpos[sim.feet_ids]
        hit=set()
        for contact in d.contact:
            if contact.efc_address<0:continue
            for first,other in (contact.geom,contact.geom[::-1]):
                if first in sim.stairs and other not in sim.feet:
                    hit.add(m.body(m.geom_bodyid[other]).name)
        events.update(hit)
        trace.append(dict(n=env.step_count+1,active=env.active,phase=env.phase(),
            idx=env.path_index,yaw=float(yaw),pos=d.qpos[:3].tolist(),feet=feet.tolist(),
            tilt=d.xmat[env.trunk].reshape(3,3)[2].tolist(),v=d.qvel[:6].tolist(),
            levels=list(map(int,sim.contact_levels)),contact=sorted(hit),
            nmove=c.n_moves if c else None,swing_leg=int(c.leg) if landing else None,
            swing_tick=c.t if landing else None,goal=c.end.tolist() if landing else None,
            q=d.qpos[7:].tolist(),dq=d.qvel[6:].tolist(),control=d.ctrl.tolist(),
            angle_excess=sim.angle_excess,rate_excess=sim.rate_excess,
            action=np.array(action).tolist()))
        return reply
    env._actuate=observed
    try:
        r=run((row,plan))
    finally:
        del env._actuate
    r["hits"]=dict(events)
    r["snapshots"]=[{k:v for k,v in b.items() if k in ("n","pos","v","tilt","nmove","levels","swing_leg","contact")} for b in trace[-31::10]]
    # Store raw arrays compactly. The summary contains frame-level diagnostic excerpts.
    np.savez_compressed(folder/(r["case_id"]+".npz"),
          **{key:np.array([tick[key] for tick in trace]) for key in ("n","pos","v","tilt","feet","q","dq","control","levels","action","angle_excess","rate_excess")})
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    scenarios=cases(960121,(82,90),16,shift="half")
    mode=option(list(designs())[9])
    with ProcessPoolExecutor(a.workers,initializer=start) as pool:
        reports=list(pool.map(trace,[(a.output,r,mode) for r in scenarios]))
    save(a.output/"records.json",dict(mode=asdict(mode),scenarios=scenarios,reports=reports))
    for r in reports:
        if not r["strict"]:
            print(r["case_id"],r["phase"],r["lag"],r["hits"],np.round(r['snapshots'][-1]["tilt"],2),flush=True)
