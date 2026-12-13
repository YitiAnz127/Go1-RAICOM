"""Return control to normal walking on confirmed level ground after a descent."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import numpy as np

import outdoor_descent as down
import outdoor_fit as study
from outdoor_incline import project


class ReturnControl(down.DescentControl):
    count_flat = 0
    stamp_flat = -1.

    def act(self, obs):
        action=super().act(obs)
        if not self.profile.get("level_exit"):
            return action
        stamp=obs.get("depth_source_t",obs["t"])
        if (self.last_reason!="descent_unverified_stop" or not self.in_grade
                or self.footprint_latched or abs(obs["bearing"])>.32
                or abs(obs["pitch"])>.085 or abs(obs["roll"])>.12
                or not 0 <= obs["t"]-stamp <= .18 or stamp<=self.stamp_flat):
            self.count_flat=0
            return action
        if stamp-self.stamp_flat>.16:
            self.count_flat=0
        self.stamp_flat=stamp
        d=obs["depth"]
        valid=obs["valid"] & np.isfinite(d) & (d>0)
        x,y,z=project(d,valid,*self._capture_pose_for_reacquire(obs)).T
        front=(x>.38)&(x<1.6)&(abs(y)<.36)
        consistent=(valid[-5:,6:18].mean()>.63 and np.count_nonzero(front)>17
                    and not np.any(front & ((z<-.085)|(z>.105)))
                    and all(np.count_nonzero(front & (x>a) & (x<=b) & (y*sign>0))>=2
                            for a,b in ((.38,.8),(.8,1.12),(1.12,1.6)) for sign in (-1,1)))
        self.count_flat=self.count_flat+1 if consistent else 0
        if self.count_flat>=3:
            # This tick is still a stop. The underlying controller must independently
            # approve the next tick. Never clear a latched edge while recovering.
            self.in_grade=self.on_slope=False
            self.count_flat=self.hits=self.supported=self.clear_frames=0
            self.last_reason="level_again"
        return action


def setup():
    down.setup()
    study.OutdoorControl=ReturnControl


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    base=json.loads(Path("runs/descent_1212c/profile.json").read_text())
    new=dict(base,level_exit=True)
    model=Path(json.loads(Path("runs/active_go1.json").read_text())["terrain_model"])
    study.save(out/"profile.json",new)
    report={}
    with ProcessPoolExecutor(args.workers,initializer=setup) as pool:
        for name,specs in (
            ("hills",[("outdoor","hills","sidewalk",i) for i in range(9010210,9010218)]),
            ("pavement",[("outdoor","pavement","sidewalk",i) for i in range(9010210,9010214)]),
            ("hazards",[("outdoor",layout,case,i) for i in range(9010260,9010272)
                         for layout,case in (("slope_then_edge","edge"),("slope_outage","depth_loss"))]),
            ("regression",down.regression())):
            records=[[None]*len(specs) for _ in range(2)]
            work={pool.submit(down.evaluate,(spec,model,profile,None)):(j,i)
                  for i,spec in enumerate(specs) for j,profile in enumerate((base,new))}
            for future in as_completed(work):
                j,i=work[future]
                row=records[j][i]=future.result()
                if name=="hills":
                    print(i,j,round(row["goal_progress_m"],2),row["passed"],row["fallen"],
                          row["behavior"].get("level_again",0),flush=True)
            study.save(out/(name+".json"),dict(prior=records[0],candidate=records[1]))
            report[name]=dict(prior=down.summary(records[0]),candidate=down.summary(records[1]),
                              paired=study.compare(*records))
            print(name,[(r["passed_within_rate"],r["falls"],r["collisions"]) for r in
                        (report[name]["prior"],report[name]["candidate"])],flush=True)
            study.save(out/"summary.json",report)


if __name__=="__main__":
    main()
