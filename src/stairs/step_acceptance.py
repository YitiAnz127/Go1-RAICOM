"""Read-only, paired full starts for one frozen stair candidate. No fitting in this file."""
import argparse
from pathlib import Path
import json,hashlib
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from step_optimize import boot,performance,rollout,compare_rows
from step_predict import Preview, cases, read, save, OLD
from step_finish import SOURCE


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def compare(pool,out,label,rows,plan):
    result=list(pool.map(rollout,[(r,p,k) for r in rows for k,p in (("old",None),("new",plan))]))
    a,b=result[::2],result[1::2]
    report=dict(old=performance(a),new=performance(b),paired=compare_rows(a,b))
    if label=="historical":
        baseline=read(read(OLD)["stair_route"])["checks"]
        report["prior_differences"]=sum(any(row[k]!=v for k,v in ref.items()) for row,ref in zip(a,baseline,strict=True))
        assert len(a)==96
    save(out/f"{label}.json",dict(cases=rows,baseline=a,candidate=b))
    for k in ("old","new"):
        print(label,k,{w:report[k][w] for w in ("n","strict","stable","fallen","tail_falls","violations","high90","body_contacts")},flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=14)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    approach=read("runs/step_opt_q1/selection.json")["mode"]
    model=read("runs/landing_ppo_q1/selection.json")["file"]
    plan=Preview(**approach)
    first=cases(961521,(48,56,64,73,82,90),32,shift="half")
    olddata=read(Path(read(OLD)["servo_results"])/"stairs.json")
    old=[dict(**row["final"],bias=(0.,0.,0.)) for row in olddata["cases"]]
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    # Do not combine scenes, rerank or optimise on this final panel.
    gates=dict(strict="higher",stable="higher",high90="no decrease",falls="no increase including tail",
               limits="no increase",regression="no fewer strict successes or more falls on 96 previous",prior_differences=0)
    save(out/"frozen.json",dict(approach=approach,file=model,sha256=sha(model),gates=gates,
         prior=sha(OLD),seed=961521,n=192,
         end_test="One second after finish. Final average planar speed <= .14 m/s, upright cosine >= .9, no fall or limit violation."))
    reports={}
    with ProcessPoolExecutor(args.workers,initializer=boot,initargs=({"old":SOURCE,"new":model},)) as pool:
        for name,entries in (("test",first),("historical",old)):
            reports[name]=compare(pool,out,name,entries,plan)
            save(out/"summary.json",reports)
    a,b=reports["test"]["old"],reports["test"]["new"]
    x,y=reports["historical"]["old"],reports["historical"]["new"]
    checks=dict(strict=b["strict"]>a["strict"],stable=b["stable"]>a["stable"],high90=b["high90"]>=a["high90"],
        falls=b["fallen"]+b["tail_falls"]<=a["fallen"]+a["tail_falls"],limits=b["violations"]<=a["violations"],
        regression=y["strict"]>=x["strict"] and y["fallen"]+y["tail_falls"]<=x["fallen"]+x["tail_falls"],
        prior_differences=reports["historical"]["prior_differences"]==0)
    save(out/"gate.json",dict(promote=all(checks.values()),checks=checks))
    print("gates",checks,flush=True)


if __name__=="__main__":main()
