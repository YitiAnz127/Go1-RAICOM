"""Compare frozen command mappings under the motion controller's selected servo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from imitation_turn import episode, summarize, PROFILES, EXTENDED, save, check_gate
from mini2_go1 import simulation


def setup(servo):
    sim=simulation(())
    sim.start_limit_audit()
    sim.configure_servo(servo)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    model=Path("runs/turn_1212b")
    servo=json.loads(Path("runs/guard_1212b/selection.json").read_text())["servo"]
    gains=json.loads((model/"selection.json").read_text())["gains"]
    report=dict(servo=servo,model=str(model),watchdog=check_gate(model),
                scope="Synthetic keypoints only. New actuator configuration, paired, no coefficient fitting.")
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(servo,)) as pool:
        for phase,profiles,seeds in (("legacy",PROFILES,(72013,72028,72039)),
                                     ("regression",EXTENDED,range(95000,95016)),
                                     ("unseen",EXTENDED,range(123400,123432))):
            jobs=[(model,gains,phase,profile,seed,method,None) for profile in profiles
                  for seed in seeds for method in ("follow","turn")]
            data=list(pool.map(episode,jobs))
            save(a.output/(phase+".json"),data)
            report[phase]={}
            for method in ("follow","turn"):
                group=[r for r in data if r["method"]==method]
                s=summarize(group)
                s["violations"]=sum(r["angle_ticks"]+r["speed_ticks"]>0 or r["peak_effort"]>1.00001 for r in group)
                report[phase][method]=s
                print(phase,method,s["strict"],s["n"],"violations",s["violations"],flush=True)
            save(a.output/"summary.json",report)


if __name__=="__main__":
    main()
