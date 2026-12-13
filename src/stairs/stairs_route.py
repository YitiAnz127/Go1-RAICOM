"""Use conservative ascent when measured step height approaches the high-step regime."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from raistair_robust import (Alignment, SEEDS, panel, setup, rollout, measures,
                             compare, read, save)

HEIGHT=0.078


def route(row,profile):
    # Perceived riser = simulator sensor model with episode-level height bias and,
    # in misregistration trials, the extra signed height estimation error.
    case=row["case"]
    measured=case["geometry"]["height"]+case["height_bias"]+row["bias"][2]
    return (Alignment() if measured>=profile["threshold_m"] else Alignment(**profile["approach"])),measured


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=16)
    a=p.parse_args()
    out=a.output
    out.mkdir(exist_ok=False,parents=True)
    active=read("runs/active_go1.json")
    chosen=read("runs/robust_1212b/selection.json")
    assert chosen["validation_gate"]
    profile=dict(threshold_m=HEIGHT,approach=chosen["selected"],policy=active["stairs"],
                 seeds=dict(test=378021,shift=378023),
                 note="Threshold fixed before fresh paired studies. Earlier panels are diagnostics only.")
    save(out/"selection.json",profile)
    report={}
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(active,)) as pool:
        for part,n in (("test",180),("shift",144),("historical",96)):
            if part=="historical":
                cases=read("runs/robust_1212b/historical.json")["cases"]
            else:
                SEEDS[part]=profile["seeds"][part]
                cases=panel(part,n)
            options=[route(r,profile) for r in cases]
            jobs=[(r,Alignment()) for r in cases]
            dest=[]
            for i,(option,_) in enumerate(options):
                if option!=Alignment():
                    dest.append((len(jobs),i))
                    jobs.append((cases[i],option))
            rows=list(pool.map(rollout,jobs))
            prior=rows[:n]
            trials=prior.copy()
            for idx,i in dest:
                trials[i]=rows[idx]
            stats=compare(prior,trials)
            stats.update(baseline=measures(prior),candidate=measures(trials),changed_controller=len(dest))
            save(out/f"{part}.json",dict(cases=cases,baseline=prior,candidate=trials,
                                           estimated_m=[x[1] for x in options]))
            report[part]=stats
            save(out/"summary.json",report)
            print(part,[(r["strict"],r["fallen"],r["violations"],r["hard"]) for r in (stats["baseline"],stats["candidate"])],flush=True)


if __name__=="__main__":
    main()
