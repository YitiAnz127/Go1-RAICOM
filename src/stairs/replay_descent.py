"""Audit the complete stair pipeline against the original gait on identical starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from descent_rehearsal import RehearsalEnv, courses, evaluate
from experiment import save_json
from joint_benchmark import DelayedEnv, shifted_panel
from joint_data import JointCase

env=None


def setup():
    global env
    torch.set_num_threads(1)
    env=RehearsalEnv()


def original(item):
    case,lag=item
    env.fresh(case,lag)
    while True:
        motor=env.gait(env.motor_obs)
        # Original gait: full physical integration, no learned high-level residual.
        obs,_,done,timeout,info=DelayedEnv.step(env,motor)
        env.motor_obs=obs
        if done or timeout:
            return {k:info[k] for k in ("score","fallen","timeout","off_course","numeric_failure")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    summary=json.loads((args.run/"summary.json").read_text())
    cfg=json.loads((args.run/"config.json").read_text())
    name=summary["trained"]
    assert cfg["epochs"]==12
    model=PPO.load(args.run/f"{name}.zip",device="cpu")
    torch.set_num_threads(1)
    policy_replay=RehearsalEnv()
    test=summary["test"]["episodes"]
    # Re-execute a success at the highest available height with one-action inference.
    successes=[r for r in test if r["results"][name]["score"]==30]
    check=max(successes,key=lambda r:r["case"]["geometry"]["height"])
    case=JointCase.from_json(check["case"])
    assert policy_replay.run_approach(case,check["lag"])
    obs=policy_replay.features()
    while True:
        obs,_,end,timeout,info=policy_replay.step(model.predict(obs,deterministic=True)[0])
        if end or timeout:
            break
    expected=check["results"][name]
    assert (info["score"],policy_replay.step_count)==(expected["score"],expected["ticks"])
    previous_set=[(c,d) for c,d in shifted_panel("stairs") if c.trial.level==2]
    old=evaluate(args.run,["fixed",name],previous_set,8)
    with ProcessPoolExecutor(max_workers=8,initializer=setup) as pool:
        ref=list(pool.map(original,courses("test",96),chunksize=2))
        old_ref=list(pool.map(original,previous_set,chunksize=1))
    for result,rows in ((summary["test"],ref),(old,old_ref)):
        for rec,plain in zip(result["episodes"],rows):
            rec["results"]["previous_gait"]=plain
        result["metrics"]["previous_gait"]={"n":len(rows),"full":sum(r["score"]==30 for r in rows),
                  "falls":sum(r["fallen"] for r in rows),"off_course":sum(r["off_course"] for r in rows),
                  "timeouts":sum(r["timeout"] for r in rows)}
    report={}
    for key,result in (("test",summary["test"]),("legacy_8_1",old)):
        height_groups=sorted({r["case"]["geometry"]["height"] for r in result["episodes"]})
        report[key]={"metrics":result["metrics"],"by_height":{},"episodes":result["episodes"]}
        for h in height_groups:
            rows=[r for r in result["episodes"] if r["case"]["geometry"]["height"]==h]
            report[key]["by_height"][round(h*100,2)]={n:sum(r["results"][n]["score"]==30 for r in rows)
                                                    for n in ("previous_gait","fixed",name)}
        print(json.dumps({"panel":key,"metrics":result["metrics"],"height":report[key]["by_height"]}),flush=True)
    report["reloaded"]={"checkpoint":name,"height":case.geometry.height,"case":case.case_id,"ticks":policy_replay.step_count}
    save_json(args.run/"full_course_replay.json",report)


if __name__=="__main__":
    main()
