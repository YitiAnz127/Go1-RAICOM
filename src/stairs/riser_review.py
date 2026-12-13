"""One paired full-start holdout for the frozen Go1 stair model and its existing controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import json
import numpy as np
import torch
from stable_baselines3 import PPO

import raistair_fit
import step_optimize as opt
from step_predict import cases,read
from step_benchmark import compare_rows
from step_finish import recovery_record
from step_study import run
from riser_reflex import Reflex,MANIFEST,CHOICE
from walk_gate_dec13 import load,fingerprint,PROTOCOL,stair_decision
from outdoor_fit import save


def init(selection):
    global envs,nets
    torch.set_num_threads(1)
    envs={"before":opt.Metered(MANIFEST),"after":Reflex(MANIFEST)}
    nets={name:PPO.load(path,device="cpu") for name,path in
          (("before",MANIFEST["stairs"]),("after",selection))}
    if not (nets["before"].observation_space.shape==(60,) and nets["after"].observation_space.shape==(84,)):
        raise ValueError("Wrong policy / features")


def one(job):
    name,case=job
    e=raistair_fit.env=envs[name]
    raistair_fit.actor=nets[name]
    r=run((case,CHOICE))
    s=e.sim
    r.update(contacts=s.strike_counts.copy(),nonfoot_peak=s.nonfoot_peak,nonfoot_impulse=s.nonfoot_impulse,
             tail=recovery_record(e,r["passed"]))
    return r


def group(pool,out,name,scenes):
    data=list(pool.map(one,((k,c) for c in scenes for k in ("before","after"))))
    pre=data[::2]
    post=data[1::2]
    diffs=[i for i,(a,b) in enumerate(zip(pre,post)) if any(a[k]!=b[k] for k in
           ("case_id","up_steps","reached","contact_top","angle_up_ticks"))]
    save(out/(name+".json"),dict(cases=scenes,before=pre,after=post))
    if diffs:raise RuntimeError(f"Upstream trajectory mismatch in {name}: {diffs[:10]}")
    result=dict(before=opt.performance(pre),after=opt.performance(post),paired=compare_rows(pre,post))
    for label,rows in (("before",pre),("after",post)):
        r=result[label]
        r["post_reached"]=sum(t["reached"] for t in rows)
        r["foot_clear_eligible"]=sum(t["reached"] and t["nonfoot_impulse"]<1.e-6 for t in rows)
        print(name,label,[(k,r[k]) for k in ("n","strict","stable","stable_clean","high90","fallen",
              "tail_falls","violations","body_contacts","impulse","impact_p95")],flush=True)
    return result


def panel_report(out,workers,selection,*,diagnostic=False):
    spec=PROTOCOL["stair"]
    first=cases(spec["test"],spec["heights_mm"],spec["standard_repeats"],shift="half")
    wider=cases(spec["wide"],[51,67,75,82,90,94],spec["wide_repeats"],shift=True,wide=True)
    historical=[dict(**r["final"],bias=(0.,0.,0.))
                for r in read(Path(MANIFEST["servo_results"])/"stairs.json")["cases"]]
    out.mkdir(exist_ok=False,parents=True)
    save(out/"frozen.json",dict(weights=selection,sha256=fingerprint(selection),approach=asdict(CHOICE),
                 diagnostic_only=diagnostic,
                 reference=fingerprint(MANIFEST["stairs"]),spec=spec,gate=fingerprint(Path(__file__).resolve().parents[1] / "evaluation/walk_gate_dec13.py")))
    report={}
    with ProcessPoolExecutor(workers,initializer=init,initargs=(selection,)) as pool:
        for name,rows in (("test",first),("wide",wider),("historical",historical)):
            report[name]=group(pool,out,name,rows)
            save(out/"summary.json",report)
    archive=read(MANIFEST["stair_route"])["checks"]
    prior=load(out/"historical.json")["before"]
    diffs=[i for i,(a,b) in enumerate(zip(archive,prior,strict=True)) if any(a[k]!=b[k] for k in a)]
    if diffs:raise RuntimeError(f"Previous controller could not be reproduced: {diffs}")
    a,b=report["test"]["before"],report["test"]["after"]
    c,d=report["historical"]["before"],report["historical"]["after"]
    report["gate"]=stair_decision(a,b,c,d)
    if diagnostic:
        report["diagnostic_gate"]=report["gate"]
        report["gate"]=dict(promote=False,reason="incumbent won validation")
    report["prior_differences"]=len(diffs)
    save(out/"summary.json",report)
    print("decision",report["gate"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    barrier=load("runs/walk_dec13_pm/protocol.json")
    if barrier["active_sha"]!=fingerprint("runs/active_go1.json") or barrier["scoring_sha"]!=fingerprint(Path(__file__).resolve().parents[1] / "evaluation/walk_gate_dec13.py"):
        raise ValueError("Protocol has changed")
    choice=load("runs/riser_reflex_dec13/selection.json")
    if choice["selected"]=="old":
        # Retain the incumbent unconditionally. Use the identical validation score
        # to name one runner-up for full-start reporting, never for promotion.
        def value(k):
            m=choice["metrics"][k]
            return (m["stable"]+.20*m["hard_stable"]+.32*m["clean_stable"]-.3*m["violations"]
                    -.65*(m["fallen"]+m["tail_falls"])-1.8*m["mean_impulse"]-.016*m["peak_p95"])
        best=max((k for k in choice["metrics"] if k!="old"),key=value)
        panel_report(args.output,args.workers,Path("runs/riser_reflex_dec13")/(best+".zip"),diagnostic=True)
    else:
        panel_report(args.output,args.workers,choice["file"])
