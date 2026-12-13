"""Calibrate Go1 proprioceptive corrections on development layouts only."""
from pathlib import Path
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib,json
import numpy as np
from traction_walk import Tread,evaluate
from walk_field import run,Scheme,metrics,ROADS
from outdoor_fit import save


def brief(rows):
    out=metrics(rows)
    out["geometric_stop"]=sum(r["reason"]=="world_height" for r in rows)
    out["physical_loss"]=sum(r["reason"] in ("body_hit","tilt","local_clearance") for r in rows)
    out["over_limit"]=sum(r["angle_excess"] or r["overspeed"] or r["peak_effort"]>1.00001 or
                          (r.get("hold") or {}).get("violations",False) for r in rows)
    ok=[r for r in rows if r["stable"]]
    out["good_w95"]=float(np.mean([r["angular95"] for r in ok])) if ok else None
    out["travel_s"]=float(np.mean([r["elapsed"] for r in ok])) if ok else None
    out["good_energy_per_m"]=float(np.mean([r["energy"]/r["distance"] for r in ok])) if ok else None
    out["stop_drift95"]=float(np.quantile([r["hold"]["travel"] for r in ok],.95)) if ok else None
    return out


def loss(m):
    n=m["n"]
    return (1.-m["stable"]/n+1.45*m["crashed"]/n+.8*m["over_limit"]/n+1.2*m["exited"]/n
            +2*m["collision"]/n+.002*(m["good_w95"] or 150)+.00075*(m["travel_s"] or 90))


def study_rows(seed,n,both=False,roads=("roots","rubble","mixed")):
    return [(r,seed+i,s) for i in range(n) for r in roads for s in ((False,True) if both else (True,))]


def proposals():
    first=Tread()
    yield first
    for v in (.33,.485,.54):
        yield replace(first,cruise=v)
    for v in (.35,.43,.52):
        b=replace(first,cruise=v,ramp=.042,roll=.62,vertical=.28,pitch_speed=.12)
        yield b
        yield replace(b,roll=-.42,vertical=-.22,brace=.33,damping=.12)
        yield replace(b,roll=.4,vertical=.14,brace=.93,crouch=-.07,slew=.34)
        yield replace(b,roll=.72,damping=.15,lean=.37,flat_ride=.52,brace=.73,vertical=0.)
        yield replace(b,roll=.6,vertical=.2,trim=.50,direction=.34,crouch=.045)
        yield replace(b,over=.05,lift=.02,roll=.4,lean=-.32,vertical=.2,brace=.62)
        yield replace(b,over=.014,lift=.0,roll=.3,lean=.18,vertical=.05,brace=.36,direction=-.25)
    yield replace(first,roll=.8,brace=.8,derivative=.10,vertical=.12,damping=.16,ramp=.025)
    yield replace(first,ramp=.018,slew=.25,over=.056,damping=.115,roll=.6,vertical=-.11,
                  pitch_speed=.10)
    yield replace(first,cruise=.37,pitch_speed=.1,throttle=.09,roll=.52,vertical=.12,
                  damping=.21,brace=1.1)


def run_one(args):
    spec,profile,short,weight=args
    if profile is None:
        return run((*spec,Scheme(kind="classic",current_servo=True),None,short))
    return evaluate(spec,profile,policy=weight,short=short)


def batch(pool,out,name,specs,configs,short=False,weight=None,worker=run_one):
    save(out/f"{name}_protocol.json",dict(cases=specs,controllers=[asdict(c) if c else None for c in configs],
                                      short=short,weights=str(weight)))
    jobs=((case,p,short,weight) for p in configs for case in specs)
    it=iter(pool.map(worker,jobs,chunksize=1))
    table=[]
    for i,config in enumerate(configs):
        rows=[next(it) for _ in specs]
        stats=brief(rows)
        table.append(stats)
        save(out/f"{name}_{i:02d}.json",dict(summary=stats,rows=rows))
        print(name,i,"stable,fail,limits,boundary",stats["stable"],stats["crashed"],stats["over_limit"],
              stats["exited"],"J",round(loss(stats),3),flush=True)
    order=sorted(range(len(configs)),key=lambda i:loss(table[i]))
    save(out/f"{name}_board.json",dict(metrics=table,order=order))
    return table,order


def refine(best):
    # Continuous paired coordinate perturbations. Hyperparameters do not depend on seed at inference.
    rng=np.random.default_rng(13808023)
    delta=dict(cruise=(.05,.305,.56),roll=(.28,-.48,1.24),damping=(.03,.04,.22),lift=(.009,0,.035),
               over=(.011,.0,.064),brace=(.27,.19,1.29),direction=(.23,-.48,.61),vertical=(.10,-.29,.42),
               flat_ride=(.22,-.40,.81),pitch_speed=(.04,0,.16),slew=(.1,.215,.69),lean=(.22,-.45,.48))
    for p in best:
        yield p
        for _ in range(4):
            changes={k:float(np.clip(getattr(p,k)+rng.normal()*width,lo,hi))
                     for k,(width,lo,hi) in delta.items()}
            yield replace(p,**changes)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        choices=[None,*proposals()]
        coarse,ids=batch(pool,out,"dev",study_rows(13808000,5),choices,True)
        leading=[choices[i] for i in ids if i][:4]
        fine=[None,*refine(leading)]
        table,ids=batch(pool,out,"fine",study_rows(13808100,8),fine)
        candidates=[None,*[fine[i] for i in ids if i][:4]]
        val,ids=batch(pool,out,"val",study_rows(13808200,6,True,ROADS),candidates)
        i=next(i for i in ids if i)
        save(out/"selection.json",dict(winner=i,profile=asdict(candidates[i]),validation=val,
                  matched_prior=val[0],improved=loss(val[i])<loss(val[0]),tags=["dev","fine","val"]))
        print("frozen",i,asdict(candidates[i]),flush=True)
