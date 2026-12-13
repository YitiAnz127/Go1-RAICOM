"""Small staged calibration of the independent Go1 dual short-range policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
from pair_nav import Waypoint,navigate
from pair_trials import group,panel,save,compare
from terrain_suite import scenarios


def rank(m):
    safety=m["collisions"]+m["edge_overruns"]+m["outage_failures"]
    return (safety,m["falls"],-m["strict"],m["angle_ticks"],m["mean_time_s"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    out=a.output
    out.mkdir(exist_ok=False,parents=True)
    b=Waypoint()
    rates=[b]+[replace(b,grade_speed=v,grade_lift=h,lift=lift)
       for v,h,lift in ((.44,.0,.072),(.49,.015,.064),(.52,.032,.068),(.60,.014,.072),
                        (.64,.018,.072),(.67,.022,.073),(.71,.03,.056),(.76,.045,.072))]
    gaps=[b]+[replace(b,gap=g,width=w,pace=v,rate=k)
       for g,w,v,k in ((.35,.256,.255,1.7),(.37,.253,.24,2.1),(.315,.245,.29,2.1),(.31,.227,.27,1.62))]
    with ProcessPoolExecutor(a.workers) as pool:
        def run(name,scenes,policy,error=False,record=False):
            return group(pool,out,name,scenes,policy,error,record,navigate)
        slopes=[("dev_stress",k,k,9710010+i) for i in range(8) for k in ("ramp","curb")]
        static=[("unseen",k,k,9710010+i) for i in range(8) for k in ("sidewalk","indoor")]
        opt=[]
        for name,scenes,choices in (("rise",slopes,rates),("bypass",static,gaps)):
            m=[run(f"dev/{name}{i}",scenes,p,False)[0] for i,p in enumerate(choices)]
            ix=min(range(len(m)),key=lambda i:rank(m[i]))
            opt.append(choices[ix])
        rate,clear=opt
        combined=replace(clear,grade_lift=rate.grade_lift,grade_speed=rate.grade_speed,lift=rate.lift)
        candidates=list(dict.fromkeys([b,combined,rate,clear]))
        val=[s for s in panel(9710100,6) if s[2] in ("curb","pedestrian","ramp","indoor","sidewalk","edge")]
        checks=[run(f"validation/{i}",val,p,True)[0] for i,p in enumerate(candidates)]
        i=min(range(len(checks)),key=lambda j:rank(checks[j]))
        selected=candidates[i]
        save(out/"selection.json",dict(choices=list(map(asdict,candidates)),validation=checks,winner=i,
             selected=asdict(selected),note="Nominal approximate mounts; no calibration on test."))
        results={}
        for tag,specs,err in (("test",list(panel(9711110,10)),False),
                             ("error",list(panel(9711210,10)),True),
                             ("transfer",[*scenarios("4900"),*scenarios("5200")],False)):
            m,rows=run(tag,specs,selected,err,True)
            results[tag]=m
            save(out/"summary.json",results)


if __name__=="__main__":main()
