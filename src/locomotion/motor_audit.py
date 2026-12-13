"""Classify historical early exits by replay, and perform a geometry-feasibility sensitivity check.
This does not change the historical scores or select another checkpoint.
"""
import argparse,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import torch
from motor_train import setup,run
import motor_train
from motor_env import Trial,aggregate,episode
from walk_gate_dec13 import load,motor_decision,paired
from outdoor_fit import save

PREV=Path("runs/motor_q1")
SOURCE=Path("runs/motor_balance_q1")
METHODS=("rough","bias","q1","trained")


def trajectory(c):
    x,y,theta=c.start_x,c.start_y,c.orientation
    xy=[(x,y)]
    for n,(vx,vy,wz) in c.segments:
        for k in range(n):
            cos,sin=math.cos(theta),math.sin(theta)
            x+=.02*(cos*vx-sin*vy)
            y+=.02*(sin*vx+cos*vy)
            theta+=.02*wz
            xy.append((x,y))
    return np.array(xy)


def fits(c):
    path=trajectory(c)
    return bool(np.abs(path[:,1]).max()<=2.12 and path[:,0].min()>-1.65 and path[:,0].max()<19.65)


def orient(c):
    # Only change the initial direction to align the prescribed displacement with the long axis.
    xy=trajectory(c)
    yaw=math.atan2(*(xy[-1]-xy[0])[::-1])
    result=replace(c,orientation=math.remainder(c.orientation-yaw,math.tau))
    if not fits(result):raise ValueError("Insufficient test surface")
    return result


def replay(job):
    case,name=job
    return episode(motor_train.ENVS[name],case)


def report(pairs):
    all_metrics={key:aggregate([r[key] for r in pairs]) for key in METHODS}
    both=[r for r in pairs if r["trained"]["complete"] and r["bias"]["complete"]]
    matched={k:aggregate([r[k] for r in both]) for k in ("trained","bias")}
    stats=paired([r["bias"] for r in pairs],[r["trained"] for r in pairs],"strict")
    return dict(overall=all_metrics,pair_means=matched,paired=stats)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.output
    root.mkdir(exist_ok=False,parents=True)
    weights=dict(rough=None,bias=None,q1=load(PREV/"selection.json")["path"],
                 trained=load(SOURCE/"selection.json")["path"])
    corrected={}
    schedule=[]
    examples={}
    for key in ("nominal","stress","sustained"):
        data=load(SOURCE/(key+".json"))["episodes"]
        cases=[Trial(**r) for r in load(SOURCE/(key+"_cases.json"))]
        for i,(row,case) in enumerate(zip(data,cases,strict=True)):
            for name,record in row.items():
                assert case.seed==record["id"]
                if record["fallen"]:schedule.append((key,i,name,case))
                else:record.update(terminated=False,outside=False,body_hit=False,tilt_limit=False)
        corrected[key]=data
        examples[key]=cases
    print("replay prior terminations",len(schedule),flush=True)
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(weights,)) as pool:
        arrivals=pool.map(replay,[(case,name) for key,i,name,case in schedule])
        for trial,(key,i,name,case) in zip(arrivals,schedule,strict=True):
            earlier=corrected[key][i][name]
            assert all(trial[k]==earlier[k] for k in ("id","ticks","strict","complete","rate_ticks","angle_ticks"))
            assert abs(trial["max_tilt"]-earlier["max_tilt"])<1.e-7
            corrected[key][i][name]=trial
        tables={}
        for name,data in corrected.items():
            info=report(data)
            info["reference_path_violations"]=sum(not fits(c) for c in examples[name])
            for method in METHODS:
                assert info["overall"][method]["strict"]==load(SOURCE/(name+".json"))["metrics"]["overall"][method]["strict"]
            tables[name]=info
            save(root/f"{name}.json",dict(cases=list(map(asdict,examples[name])),episodes=data,report=info))
            print(name,"infeasible",info["reference_path_violations"],
                  [(k,r["strict"],r["falls"],r["exits"]) for k,r in info["overall"].items()],flush=True)
        gate=motor_decision(tables)
        save(root/"summary.json",dict(scores=tables,gate=gate,terminal_replay_matches=len(schedule)))
        prior=examples["sustained"]
        cases=[orient(c) for c in prior]
        results=list(pool.map(run,cases))
        stats=report(results)
        stats["reference_path_violations"]=sum(not fits(c) for c in cases)
        save(root/"reoriented.json",dict(cases=list(map(asdict,cases)),episodes=results,report=stats,
            note="Post-hoc diagnostic only. All sustained cases, same limits and seeds, only initial heading differs."))
        print("aligned",(stats["reference_path_violations"]),
              [(k,r["strict"],r["falls"],r["exits"]) for k,r in stats["overall"].items()],flush=True)
        save(root/"summary.json",dict(scores=tables,gate=gate,diagnostic=stats,terminal_replay_matches=len(schedule)))


if __name__=="__main__":main()
