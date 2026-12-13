"""Re-evaluate command policies with a common 500 Hz actuator envelope and paired loads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from motion_train import Mixed, jobs, panel, SpeedGuide, summarize, episode, save_json

SOURCE=Path("runs/motion_1212b")
# Same guard as the existing Go1 stair/hurdle feedback. All compared arms use it.
GUARD=json.loads(Path("runs/go1_prior_b/active_go1.json" if Path("runs/go1_prior_b/active_go1.json").is_file()
                      else "runs/active_go1.json").read_text())["motion_profiles"]["stairs"]


def init(paths):
    global agents, env
    torch.set_num_threads(1)
    agents={k:SpeedGuide(np.load(p)) for k,p in paths.items()}
    env=Mixed(audit=True)
    env.sim.configure_servo(GUARD)
    # Foot-ground contact must use the sampled coefficient, not max(foot, floor).
    env.sim.model.geom_priority[env.floor]=1


def run(task):
    case,kick=task
    env.test_kick=kick
    pair={}
    for name,act in agents.items():
        result=episode(env,act,case)
        s=env.sim
        assert s.audit_steps>0
        valid=not s.angle_excess and not s.rate_excess and s.peak_effort<=1.00001
        result.update(kick=kick,peak_rate=s.peak_rate,peak_effort=s.peak_effort,substeps=int(s.audit_steps),
                      angles=int(s.angle_excess),rates=int(s.rate_excess),
                      strict=bool(result["completed"] and not result["failed"] and valid))
        pair[name]=result
    return pair


def evaluate(args,paths,cases,name):
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(paths,)) as pool:
        rows=list(pool.map(run,cases))
    report={}
    for key in paths:
        group=[r[key] for r in rows]
        report[key]=dict(**summarize(group),strict=sum(r["strict"] for r in group),
                         rate_ticks=sum(r["rates"] for r in group),angle_ticks=sum(r["angles"] for r in group))
    save_json(args.output/(name+".json"),dict(episodes=rows,metrics=report))
    print(name,[(k,m["strict"],round(m["selection_cost"],4)) for k,m in report.items()],flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    paths={f.stem:f for f in sorted(SOURCE.glob("*.npz"))}
    val=evaluate(a,paths,jobs(60,624107),"validation")
    choice=min(val,key=lambda k:(-val[k]["strict"],val[k]["selection_cost"]))
    trial=dict(prior=paths["prior"],selected=paths[choice])
    selection=dict(servo=GUARD,winner=choice,validation=val,weights=str(trial["selected"]),
                   note="500 Hz servo, floor friction priority one. Paired comparisons only.")
    save_json(a.output/"selection.json",selection)
    metrics={}
    for name,group in (("nominal",jobs(120,624109)),("push",jobs(96,624111,True)),
                       ("previous_commands",[(c,0.) for c in panel("walk","test")])):
        metrics[name]=evaluate(a,trial,group,name)
        save_json(a.output/"summary.json",dict(**selection,tests=metrics))


if __name__=="__main__":
    main()
