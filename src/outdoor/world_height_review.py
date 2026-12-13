"""Counterfactual continuation for world-Z stops. Offline only, never used for promotion.

Keep original classifications in the source. Confirm the original first-stop
position and time, then measure the remaining path using terrain-relative
clearance, contact, orientation, speed, limits and deadline. No controller edits.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import argparse
import numpy as np
import mujoco
from field_round import full_environment,imager_disturbance,record,end_check,load,save,verify_protocol
from trail_endurance import load_route


def examine(job):
    panel,tag,setup,old=job
    long=panel.startswith("circuit")
    k,seed,hard=old["kind"],old["seed"],old["stress"]
    if long:
        env,ctrl=load_route(setup,seed,hard)
    else:
        env,ctrl=full_environment(setup,k,seed,hard)
    change=imager_disturbance(env,seed) if panel=="sensor" else None
    s=env.robot
    tick=s.step
    stops=[]
    def audit(*args):
        status=tick(*args)
        if not s.warming and s.stop_reason=="world_height":
            if not stops:
                d=s.data
                point=d.qpos[:3].copy()
                point[2]+=.4
                gap=mujoco.mj_ray(s.model,d,point,np.array([0.,0.,-1.]),
                      np.array([0,0,0,0,0,1],np.uint8),1,-1,np.empty(1,np.int32))-.4
                assert gap>=.15 and d.xmat[s.base,8]>=.65 and not s.body_hit
                stops.append(dict(t=float(d.time),position=d.qpos[:3].tolist(),local_m=float(gap),
                    up=float(d.xmat[s.base,8]),floor=float(d.qpos[2]-gap)))
            # Continue only the already-rejected trace for diagnosis. All other
            # conditions in FieldDrive.step retain their original precedence.
            s.legacy_below=False
            s.stop_reason=None
            status["fallen"]=False
        return status
    s.step=audit
    r=record(env,ctrl,"diagnostic",390. if long else 76.,change)
    hold=end_check(s) if r["reached"] else None
    stable=bool(r["strict"] and hold and hold["stable"] and (not long or r["advance"]>=100))
    if not stops:raise ValueError((panel,seed,"prefix not reproduced"))
    snap=stops[0]
    if abs(snap["t"]-old["elapsed"])>1.e-6 or not np.allclose(snap["position"][:2],old["position"],atol=1.e-8,rtol=0.):
        raise ValueError((seed,"trajectory prefix changed",snap,old["position"],old["elapsed"]))
    return dict(panel=panel,config=tag,seed=seed,kind=k,prefix=snap,stable=stable,
                final_reason=s.stop_reason,progress=r["advance"],after_time=r["elapsed"]-old["elapsed"],
                limits=r["angle_excess"] or r["overspeed"],exited=r["exited"],timeout=r["timeout"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    verify_protocol()
    root=Path("runs/field_dec13")
    tasks=[]
    for phase in ("nominal","hard","sensor"):
        for tag in ("long","classic","candidate"):
            obj=load(root/phase/(tag+".json"))
            tasks.extend((phase,tag,obj["settings"],r) for r in obj["rows"]
                         if r["reason"]=="world_height" and not r["reached"])
    base=Path("runs/endurance_dec13")
    configs=load(base/"protocol.json")["controllers"]
    for group in ("standard","stress"):
        for tag,records in load(base/(group+".json")).items():
            tasks.extend(("circuit_"+group,tag,configs[tag],r) for r in records
                         if r["reason"]=="world_height" and not r["reached"])
    a.output.mkdir(parents=True,exist_ok=False)
    print("world-height cases",len(tasks),flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(examine,tasks))
    total={}
    for panel,tag in sorted(set((r['panel'],r['config']) for r in rows)):
        group=[r for r in rows if (r["panel"],r["config"])==(panel,tag)]
        x=dict(n=len(group),stable=sum(r["stable"] for r in group),
            min_clearance_m=min(r["prefix"]["local_m"] for r in group),
            max_clearance_m=max(r["prefix"]["local_m"] for r in group),
            eventual=dict(Counter(r["final_reason"] or ("completed" if r["stable"] else "other") for r in group)))
        print(panel,tag,x,flush=True)
        total[panel+"/"+tag]=x
    save(a.output/"summary.json",dict(groups=total,rows=rows,scope="Diagnostic only; no original pass is reclassified."))


if __name__=="__main__":main()
