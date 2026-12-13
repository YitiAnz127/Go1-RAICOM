"""Compare short-range Go1 camera controllers with identical contact and task checks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace,asdict
from pathlib import Path
import tempfile
import json
import time
import numpy as np
from go1_pair import PairWalk,PairFault,LocalPair,Settings
from outdoor_fit import save,metrics,compare,rank,panel,plant_parameters,run_one
from go1_ground.terrain import CASES

FROZEN=json.loads(Path("runs/go1_selected_b/candidate.json").read_text())
PLANT=plant_parameters(FROZEN["terrain_profile"])


def create(r,shift):
    suite,layout,case,seed=r
    cls=PairWalk if suite in ("regular24","unseen") else PairFault
    env=cls(case,seed,suite=suite,tuning=PLANT)
    env.perturb=shift
    return env


def simulate(args):
    r,setting,shift,record=args
    env=create(r,shift)
    suite,layout,case,seed=r
    control=LocalPair(setting)
    return trial(env,r,control,shift,record)


def trial(env,r,control,shift,record):
    suite,layout,case,seed=r
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        result=run_one(case,seed,"learned",Path(FROZEN["terrain_model"]),folder,False,
                      env_factory=lambda *a,**kw:env,controller_factory=lambda *a,**kw:control)
        trace=json.loads((folder/result["trace"]).read_text())
        acts=Counter(row["controller_reason"] for row in trace["steps"])
        result["trace"]=None
        if record:
            path=Path(record)/suite/layout/(str(seed)+".json")
            save(path,trace)
            result["trace"]=str(path)
    body=env.robot
    result.update(suite=suite,layout=layout,shift=shift,behavior=dict(acts),camera=None,
                  speed_exceeded_ticks=body.speed_exceeded,go1_limit_clips=body.saturations,
                  angle_ticks=body.position_exceeded,torque_ticks=body.effort_at_limit,
                  physics_ticks=body.physics_steps,max_speed_ratio=body.max_speed,
                  max_effort_ratio=body.max_effort,hazards=sorted(body.contact_names))
    result["strict"]=bool(result["passed"] and not(body.speed_exceeded or body.position_exceeded)
                          and body.max_effort<=1.00001)
    return result


def aggregate(rows):
    m=metrics(rows)
    m["strict"]=sum(r["strict"] for r in rows)
    m["angle_ticks"]=sum(r["angle_ticks"] for r in rows)
    m["reached"]=sum(r["goal_reached"] for r in rows if r["case"]!="edge")
    m["edge_overruns"]=sum(not r["checks"]["feet_and_body_before_edge"] for r in rows if r["case"]=="edge")
    m["outage_failures"]=sum(not r["checks"].get("parked_during_outage",True) for r in rows)
    m["min_cliff_m"]=min([r["closest_front_clearance_m"] for r in rows if r["case"]=="edge"] or [None])
    m["min_person_distance_m"]=min([r["min_person_center_distance_m"] for r in rows if r["case"]=="pedestrian"] or [None])
    m["peaks"]={k:max(r[k] for r in rows) for k in ("max_speed_ratio","max_effort_ratio")}
    return m


def group(pool,out,tag,specs,settings,shift=False,record=False,worker=simulate):
    folder=out/tag
    rows=list(pool.map(worker,[(r,settings,shift,folder if record else None) for r in specs]))
    m=aggregate(rows)
    save(folder/"summary.json",dict(settings=asdict(settings),shift=shift,summary=m,episodes=rows))
    print(tag,m["passed_within_rate"],m["n"],"falls",m["falls"],"hits",m["collisions"],
          "cliff",m["edge_overruns"],"outage",m["outage_failures"],m["by_layout"],flush=True)
    return m,rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    out=a.output
    out.mkdir(exist_ok=False,parents=True)
    save(out/"protocol.json",dict(seed=9710000,scene_sets="16 layouts, development only",
         depth="Go1 mount and 10-85 cm Euclidean limit, two 24x16 synthetic rectified views",
         assumptions="112x94 degrees. Local target heading from simulator. No true depth beyond sensor cap."))
    results={}
    specs=list(panel(9710000,6))
    with ProcessPoolExecutor(a.workers) as pool:
        for tag,settings,perturb in (("constant",Settings(baseline=True),False),
                                      ("pair",Settings(),False),("error",Settings(),True)):
            results[tag]=group(pool,out,tag,specs,settings,perturb,True)[0]
            save(out/"summary.json",results)


if __name__=="__main__":main()
