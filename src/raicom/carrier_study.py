"""Evaluate a complete two-item Go1 transfer at a prescribed destination on level ground."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import permutations
from dataclasses import replace,asdict
from pathlib import Path
import argparse
import json
import numpy as np
from carrier_task import Run,Draw,Design,OBJECTS,save


def panel(seed,repeats,stress):
    return [Draw(a,b,dest,seed+100*i+2*j+dest,stress)
            for i in range(repeats) for j,(a,b) in enumerate(permutations(OBJECTS,2)) for dest in (1,2)]


def evaluate(job):
    case,design=job
    r=Run(case,design).run()
    r["travel_ok"]=r["strict"] and r["unsupported"]==0
    r["saturation_free"]=r["travel_ok"] and r["arm_saturations"]==0
    return r


def metrics(rows):
    m=dict(n=len(rows),success=sum(r["success"] for r in rows),strict=sum(r["strict"] for r in rows),
           held=sum(r["travel_ok"] for r in rows),saturation_free=sum(r["saturation_free"] for r in rows),
           stages=[sum(r["stage"]>=k for r in rows) for k in (1,2,3,4)],
           falls=sum(r["fallen"] for r in rows),speed_ticks=sum(r["speed_ticks"] for r in rows),
           angle_ticks=sum(r["angle_ticks"] for r in rows),tool_limits=sum(r["arm_limit_ticks"] for r in rows),
           tool_contacts=sum(r["tool_hits"] for r in rows),body_contacts=sum(r["table_hits"] for r in rows),
           arm_saturations=sum(r["arm_saturations"] for r in rows),
           faults=dict(Counter(r["failure"] or "audit" for r in rows if not r["travel_ok"])),
           mean_duration_success_s=np.mean([r["elapsed"] for r in rows if r["success"]]) if any(r["success"] for r in rows) else None,
           max_speed=max(r["speed_ratio"] for r in rows),
           by_shape={k:[sum(r["travel_ok"] for r in rows if k in (r["draw"]["first"],r["draw"]["second"])),
                       sum(k in (r["draw"]["first"],r["draw"]["second"]) for r in rows)] for k in OBJECTS})
    views=[v for r in rows for v in r["estimates"]]
    if views:
        m["views"]=len(views)
        m["recognised"]=sum(v["kind"]==v["actual"] for v in views)
        m["xy_p95_mm"]=1000*float(np.percentile([v["centre_error_m"] for v in views],95))
    return m


def rank(m):
    return (m["falls"]+m["body_contacts"],-m["held"],-m["strict"],-m["saturation_free"],
            -sum(m["stages"]),m["arm_saturations"])


def candidates():
    yield Design()
    leader=Design(hold_force=2.6,anchor=.046,realign=True)
    yield leader
    yield replace(leader,quiet=True)
    yield replace(leader,anchor=.069,realign=False,quiet=True)
    yield replace(leader,cone=.0029,touch=.0115,hold_force=2.1,closing=.00105)
    yield replace(leader,cone=.00255,touch=.013,hold_force=1.65,quiet=True)
    yield replace(leader,cone=.0029,touch=.013,hold_force=2.2,cube=.00175,closing=.0016)
    yield replace(leader,walk=.295,cone=.0027,hold_force=1.9)


def group(pool,out,name,draws,p,job=evaluate):
    rows=list(pool.map(job,[(case,p) for case in draws]))
    m=metrics(rows)
    save(out/f"{name}.json",dict(settings=asdict(p),metrics=m,episodes=rows))
    print(name,[m[k] for k in ("n","strict","held","saturation_free","stages","falls","faults")],flush=True)
    return m


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    o=a.output
    o.mkdir(exist_ok=False,parents=True)
    choices=list(candidates())
    save(o/"protocol.json",dict(choices=[asdict(p) for p in choices],
         assumptions="Fictional 0.833 kg slide wrist, 42g nominal cargo, overhead depth, marker pose, level floor, preset destination.",
         seeds=[9812000,9813000,9814000,9815000,9816000]))
    with ProcessPoolExecutor(a.workers) as pool:
        dev=panel(9812000,1,False)
        screen=[group(pool,o,f"dev{i}",dev,p) for i,p in enumerate(choices)]
        best=sorted(range(1,len(choices)),key=lambda i:rank(screen[i]))[:3]
        val=panel(9813000,1,False)+panel(9814000,1,True)
        validation={i:group(pool,o,f"val{i}",val,choices[i]) for i in [0,*best]}
        j=min(validation,key=lambda i:rank(validation[i]))
        save(o/"selection.json",dict(index=j,chosen=asdict(choices[j]),validation=validation))
        reports={}
        for name,seed,stress in (("test",9815000,False),("shift",9816000,True)):
            cases=panel(seed,2,stress)
            for key in dict.fromkeys([0,j]):
                tag=name+str(key)
                reports[tag]=group(pool,o,tag,cases,choices[key])
                save(o/"summary.json",reports)
