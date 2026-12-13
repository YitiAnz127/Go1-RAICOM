"""Equal-wall-clock sensitivity analysis for the fixed baffle-to-stair transition.

A slalom exit starts one shared clock. Every connector tick, including waiting,
is charged to that clock. The separate one-second post-exit stability check
is mandatory for both. No parameter is learned or re-selected on this panel.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from course_env import MAX_STEPS
import passage_stairs as link
from passage_stairs import MANIFEST,Link,load,save
from walk_gate_dec13 import fingerprint,paired

MAX=MAX_STEPS["stairs"]+225
FIRST=Path("runs/passage_dec13")


class SharedClock(link.StairSegment):
    def attach(self,passage,layout):
        super().attach(passage,layout)
        self.connector=passage.sim.frames-15-passage.step_count
        if not 0<=self.connector<MAX:raise ValueError(self.connector)

    def fresh(self,case,lag):
        super().fresh(case,lag)
        self.max_steps=MAX-self.connector


def setup():
    link.setup()
    link.trial.env=SharedClock(MANIFEST)


def run(job,recording=None):
    row=link.run(job,recording=recording)
    interval=row["total_s"]-row["baffle_exit"]["t"]-(1. if row["stable"] else 0.)
    if row["stable"] and interval>MAX*.02+1.e-7:raise ValueError("Shared clock violated")
    row["net_after_baffle_s"]=interval
    return row


def timing(rows):
    windows={}
    for budget in (15.6,17.,18.,19.,20.1):
        eligible=[r for r in rows if r["stable"] and
                  r["total_s"]-r["baffle_exit"]["t"]-1.<=budget+1e-6]
        windows[str(budget)]=len(eligible)
    aligned=[r for r in rows if r["aligned"]]
    ok=[r for r in rows if r["stable"]]
    return dict(reached_by_s=windows,
        mean_connector=float(np.mean([r["at_stairs"]["t"]-r["baffle_exit"]["t"] for r in aligned])),
        mean_switch_speed=float(np.mean([r["at_stairs"]["speed"] for r in aligned])),
        mean_elapsed_success=float(np.mean([r["total_s"] for r in ok])) if ok else None,
        timeouts=sum(bool(r["stairs"] and r["stairs"]["timeout"]) for r in rows),
        by_height={str(h):[sum(x["stable"] for x in rows if x["mm"]==h),sum(x["mm"]==h for x in rows)]
                   for h in sorted({r["mm"] for r in rows})})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=a.output
    out.mkdir(exist_ok=False,parents=True)
    selection=load(FIRST/"selection.json")
    modes=[Link(immediate=True),Link(**selection["profile"])]
    plan=dict(selection_digest=fingerprint(FIRST/"selection.json"),max_steps=MAX,dt=.02,
             original=MAX_STEPS["stairs"],post_stop_seconds=1.,seeds=[13819183,13819264],
             note="Only the shared 20.1s controller clock is simulated; other cutoffs are retrospective counts. No retuning.")
    save(out/"frozen.json",plan)
    save(out/"selection.json",selection)
    report={}
    with ProcessPoolExecutor(a.workers,initializer=setup) as pool:
        for name,n,hard,seed in (("test",144,False,plan["seeds"][0]),("wide",96,True,plan["seeds"][1])):
            scenes=link.scenarios(seed,n,hard)
            save(out/(name+"_protocol.json"),dict(inputs=scenes,approaches=list(map(link.asdict,modes))))
            stream=iter(pool.map(run,((row,mode) for mode in modes for row in scenes)))
            data=[]
            metrics=[]
            for i in range(2):
                rows=[next(stream) for _ in scenes]
                m=link.summarize(rows)
                m.update(timing(rows))
                if i:
                    assert all(a["baffle_exit"]==b["baffle_exit"] for a,b in zip(data[0],rows,strict=True))
                    m["paired"]=paired(data[0],rows,"stable")
                metrics.append(m)
                data.append(rows)
                save(out/f"{name}_{i}.json",dict(episodes=rows,summary=m))
                print(name,i,m["stable"],m["fall"],m["limits"],m["reached_by_s"],m.get("paired"),flush=True)
            report[name]=metrics
            save(out/"summary.json",report)
    save(out/"gate.json",dict(prefer_alignment=all(b["stable"]>a["stable"] and b["fall"]<=a["fall"]
        and b["limits"]<=a["limits"] and b["contacts"]<=a["contacts"] for a,b in report.values())))


if __name__=="__main__":main()
