"""Paired full-course stair test. Re-run frozen go1-1212-b as the physical control."""
from collections import Counter
from dataclasses import asdict,replace
import math
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from step_predict import start, read, save, option, prior, designs, cases, run, OLD, stats, Preview
from step_finish import SOURCE, recovery_record, summarize_finish
import raistair_fit


def task_plan(r,key):
    if key=="old":return option(prior(r))
    if key=="lower":return option(list(designs())[1],phases="d")
    if key=="start":return option(list(designs())[1],phases="asd")
    raise ValueError(key)


def boot(mapping):
    global policies
    start()
    policies={k:PPO.load(p,device="cpu") for k,p in mapping.items()}


def one(job):
    r,mode,key=job
    raistair_fit.actor=policies[key]
    rec=run((r,mode))
    env=raistair_fit.env
    rec.update(ghost_ticks=env.ghost_ticks,tail=recovery_record(env,rec["passed"]))
    return rec


def probability(g,l):
    n=g+l
    return min(1.,(2*sum(math.comb(n,i) for i in range(min(g,l)+1)))/(2**n))


def compare_rows(old,new):
    assert [r['case_id'] for r in old]==[r['case_id'] for r in new]
    out={}
    for k,fn in (("strict",lambda r:r["strict"]),("stable",lambda r:r["strict"] and r["tail"]["stable"]),
                 ("upright",lambda r:not(r["fallen"] or r["tail"]["tail_fall"]))):
        g=sum(fn(b) and not fn(a) for a,b in zip(old,new))
        l=sum(fn(a) and not fn(b) for a,b in zip(old,new))
        out[k]=dict(gain=g,loss=l,exact_p=probability(g,l))
    return out


def summary(rows):
    m=stats(rows)
    m.update(summarize_finish(rows))
    m["heights"]={str(h):summarize_finish([r for r in rows if r["mm"]==h])
                  for h in sorted({r["mm"] for r in rows})}
    m["delays"]={str(j):summarize_finish([r for r in rows if r["lag"]==j]) for j in (0,1)}
    m["mean_s"]=sum(r["steps"] for r in rows)/len(rows)*.02
    return m


def test(panel,options,pool,folder,runner=one):
    all_trials={}
    jobs=[(r,mode,key) for r in panel for key,mode in options(r).items()]
    ids=list(options(panel[0]))
    assert len(jobs)==len(panel)*len(ids)
    save(folder.with_suffix(".json"),dict(cases=panel,configs={k:asdict(v) for k,v in options(panel[0]).items()}))
    results=list(pool.map(runner,jobs))
    result={}
    for j,k in enumerate(ids):
        trials=results[j::len(ids)]
        all_trials[k]=trials
        save(folder.with_name(folder.name+"_"+k+".json"),trials)
        m=summary(trials)
        result[k]=m
        if j:m["paired"]=compare_rows(all_trials[ids[0]],trials)
        print(folder.name,k,{p:m[p] for p in ("n","strict","stable","fallen","tail_falls","violations","high90","by_lag")},flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--selection",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    mapping={"old":SOURCE,"lower":SOURCE,"start":SOURCE}
    selected=read(a.selection) if a.selection else None
    if selected and selected["selected"]!="previous":
        mapping={"old":SOURCE,"lower":SOURCE,"learned":Path(selected["file"])}
    def policy(r):
        return {k:task_plan(r,"lower" if k=="learned" else k) for k in mapping}
    if a.selection:
        panels={"dev":cases(961281,[48,64,73,82,87,90],20,shift="half")}
    else:
        panels={"dev":cases(961171,[64,73,82,90],20,shift="half"),
                "rough":cases(961173,[76,83,90,94],16,shift=True,wide=True)}
    save(a.output/"protocol.json",dict(actors={k:str(v) for k,v in mapping.items()},role="development"))
    report={}
    with ProcessPoolExecutor(a.workers,initializer=boot,initargs=(mapping,)) as pool:
        for name,rows in panels.items():
            report[name]=test(rows,policy,pool,a.output/name)
            save(a.output/"summary.json",report)


if __name__=="__main__":main()
