"""Frozen follow-up after a false squat in a neutral sequence. Compare on new identities."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import shutil
from imitation_servo import setup
from imitation_turn import episode, PROFILES, EXTENDED, summarize, save, check_gate

PRIOR=Path("runs/turn_1212b")


def run(job):
    folder,params,phase,name,seed=job
    record=episode((folder,params,phase,name,seed,"turn",None))
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    shutil.copyfile(PRIOR/"squat.npz",out/"squat.npz")
    cfg=json.loads((PRIOR/"selection.json").read_text())
    cfg["calibration"]["squat_confirm_s"]=.08
    cfg["confirm_test_seeds"]=[193600,193639]
    save(out/"selection.json",cfg)
    servo=json.loads(Path("runs/guard_1212b/selection.json").read_text())["servo"]
    report=dict(servo=servo,watchdog=check_gate(out),
                scope="Frozen 80 ms confirmation using capture times; synthetic COCO-17 and MuJoCo only")
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(servo,)) as pool:
        for phase,profiles,seeds in (("legacy",PROFILES,(72013,72028,72039)),
                                     ("regression",EXTENDED,range(123400,123432)),
                                     ("test",EXTENDED,range(193600,193640))):
            jobs=[(directory,cfg["gains"],phase,name,i) for name in profiles for i in seeds
                  for directory in ((PRIOR,out) if phase=="test" and name in ("sweep","still") else (out,))]
            batch=list(pool.map(run,jobs))
            rows=[r for r,j in zip(batch,jobs) if j[0]==out]
            base=[r for r,j in zip(batch,jobs) if j[0]==PRIOR]
            save(out/f"{phase}.json",dict(candidate=rows,prior=base))
            report[phase]=summarize(rows)
            report[phase]["violations"]=sum(r["angle_ticks"]+r["speed_ticks"]>0 or r["peak_effort"]>1.00001 for r in rows)
            if base: report["prior_sweep_still"]=summarize(base)
            print(phase,report[phase]["strict"],len(rows),report[phase]["violations"],
                  [(r["profile"],r["seed"]) for r in rows if not r["strict"]][:15],flush=True)
            save(out/"summary.json",report)
