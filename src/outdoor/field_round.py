"""Blindly paired, load-bearing Go1 field audit. Selection cannot access test layouts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
import json
import math
import numpy as np
import mujoco

from walk_gate_dec13 import load, fingerprint, paired, field_decision, PROTOCOL
from field_fit import SurveyControl,Survey,tuning
from walk_field import Scheme,FieldDrive,FieldEnv,BASE,ROADS,end_check,ReturnControl,record
from traction_fit import brief,study_rows,save
from traction_walk import TractionPlant,Tread,vision_setup
from foot_feedback import FootFeedback
from go1_terrain import Go1Walk,Go1Stress
from go1_ground.terrain import DepthCamera
from go1_ground.evaluate import run_one
from go1_pair import rotation

from src import ROOT
RIGID=PROTOCOL["field"]


class ObservedDrive(FieldDrive):
    def __init__(self,scene,mode,policy,feet=False,**params):
        super().__init__(scene,mode,policy,**params)
        if feet:
            self.walk=FootFeedback(self,mode.kind,mode.lag,policy)


def controller(setup):
    """No case or seed enters controller creation."""
    kind=setup["method"]
    if kind=="balance":
        from balance_drive import build_controller
        return build_controller(setup)
    if kind=="traction":
        p=Tread(**setup["profile"])
        vision=vision_setup(p)
        return SurveyControl(vision),tuning(vision),partial(TractionPlant,profile=p,policy=None,delay=0)
    if kind=="long":
        profile=dict(BASE["terrain_profile"],descent_speed=.44,level_exit=True)
        return (ReturnControl(ROOT/BASE["terrain_model"],"learned",profile),profile,
                partial(FieldDrive,mode=Scheme(kind="classic",current_servo=True),policy=None))
    surf=Survey(cruise=setup.get("speed",.43),throttle=setup.get("throttle",0.),
                roll_gain=setup.get("side",0.))
    plant=Scheme(kind="classic",current_servo=True) if kind=="classic" else Scheme(
              kind="residual",pose=setup.get("gain",1.),soft=setup.get("soft",0.),
              lift=setup.get("lift",0.),current_servo=False)
    ref=ROOT/setup["weights"] if "weights" in setup else None
    return SurveyControl(surf),tuning(surf),partial(ObservedDrive,mode=plant,policy=ref,feet=kind=="feet")


def full_environment(setup,road,seed,hard):
    agent,profile,factory=controller(setup)
    env=FieldEnv(road,seed,hard,profile,factory=factory)
    return env,agent


def imager_disturbance(env,seed):
    # Different actual extrinsics, not a change to assumed camera geometry in the agent.
    rng=np.random.default_rng(seed+926185)
    m=env.robot.model
    c=m.camera("depth_camera")
    c.pos[:]+=rng.uniform(-.006,.006,3)
    rot=np.empty(9)
    mujoco.mju_quat2Mat(rot,c.quat)
    deviation=rotation(*np.deg2rad(rng.uniform(-1.55,1.55,3)))
    mujoco.mju_mat2Quat(c.quat,(deviation@rot.reshape(3,3)).ravel())
    mujoco.mj_setConst(m,env.robot.data)
    delay=[None]
    bias=rng.normal(0.,[.008,.008,.019,.019])
    def noisy(o):
        t=o["t"]
        out=o.copy()
        if delay[0] is None or not o["valid"].any():
            out["valid"]=np.zeros_like(o["valid"])
            out["depth"]=np.zeros_like(o["depth"])
            out["depth_source_t"]=t
        else:
            earlier=delay[0]
            out["depth_source_t"]=earlier["t"]
            out["depth"]=earlier["depth"]
            out["valid"]=earlier["valid"]
        delay[0]=o if o["valid"].any() else None
        for i,k in enumerate(("roll","pitch","bearing","yaw_rate")):
            out[k]=float(o[k]+bias[i]+rng.normal()*[.003,.003,.009,.016][i])
        return out
    return noisy


def scene(job):
    setup,spec,short,disturbed=job
    k,seed,hard=spec
    env,ctrl=full_environment(setup,k,seed,hard)
    if short:env.scene.goal=(9.5,env.scene.goal[1])
    fn=imager_disturbance(env,seed) if disturbed else None
    plant=env.robot
    decimated=[]
    old=plant.step
    def sense(*args):
        value=old(*args)
        if not plant.warming and np.linalg.norm(plant.data.qvel[:2])>=.10:
            decimated.append(tuple(plant.data.qvel[3:6]))
        return value
    plant.step=sense
    try:r=record(env,ctrl,setup["method"],46. if short else 76.,fn)
    finally:del plant.step
    cause=plant.stop_reason
    hold=end_check(plant) if r["reached"] and not r["fallen"] else None
    fast=np.asarray(decimated)
    w95=float(np.degrees(np.percentile(np.linalg.norm(fast,axis=1),95))) if len(fast) else None
    if setup.get("adaptation"):r.update(plant.walk.estimate_log())
    return dict(**r,hold=hold,stable=bool(r["strict"] and hold and hold["stable"]),
                crashed=bool(r["fallen"] or hold and hold["fallen"]),reason=cause or plant.stop_reason,
                worst_lean=plant.worst_lean,min_clearance=plant.min_height,angular95_50hz=w95,
                altered_sensors=disturbed)


def emergency(job):
    import tempfile
    setup,spec=job
    family,layout,k,seed=spec
    ctrl,profile,plant_class=controller(setup)
    from terrain_suite import plant_parameters
    typ=Go1Walk if family=="unseen" else Go1Stress
    env=typ(k,seed,suite=family,tuning=plant_parameters(profile))
    env.robot=plant_class(env.scene,**plant_parameters(profile))
    env.body=env.robot.base
    env.feet=env.robot.foot_ids
    with tempfile.TemporaryDirectory() as t:
        r=run_one(k,seed,"learned",Path(BASE["terrain_model"]),Path(t),False,
                  env_factory=lambda *a,**kw:env,controller_factory=lambda *a,**kw:ctrl)
        r.pop("trace",None)
    checks=r["checks"]
    ok=not(r["collision"] or r["fallen"] or env.robot.speed_exceeded or env.robot.position_exceeded
           or env.robot.max_effort>1.00001)
    if k=="edge":ok=ok and checks["feet_and_body_before_edge"] and checks["parked_at_edge"]
    if k=="depth_loss":ok=ok and checks["parked_during_outage"]
    return dict(**r,layout=layout,family=family,safety=bool(ok),angle_ticks=env.robot.position_exceeded,
                speed_ticks=env.robot.speed_exceeded)


def hazards(start,n):
    return [(s,l,c,j) for j in range(start,start+n)
            for s,l,c in (("unseen","edge","edge"),("dev_stress","edge","edge"),
                          ("mixed8","outage_before_edge","edge"),("dev_stress","depth_loss","depth_loss"),
                          ("dev_stress","pedestrian","pedestrian"),("unseen","pedestrian","pedestrian"))]


def summarize_faults(rows):
    return dict(n=len(rows),passed=sum(r["passed"] and r["safety"] for r in rows),
        safety_errors=sum(not r["safety"] for r in rows),collisions=sum(r["collision"] for r in rows),
        falls=sum(r["fallen"] for r in rows),limits=sum(bool(r["angle_ticks"] or r["speed_ticks"]) for r in rows),
        boundary_errors=sum(not r["checks"].get("feet_and_body_before_edge",True) for r in rows),
        outage_errors=sum(not r["checks"].get("parked_during_outage",True) for r in rows),
        min_clearance=min(r["closest_front_clearance_m"] for r in rows if r["case"]=="edge"),
        min_human_range=min(r["min_person_center_distance_m"] for r in rows if r["case"]=="pedestrian"))


def paired_stats(data):
    groups={}
    for k,items in data.items():
        base=data["classic"]
        assert [(r["kind"],r["seed"],r["stress"],r["payload"],r["friction"]) for r in items]==[
                (r["kind"],r["seed"],r["stress"],r["payload"],r["friction"]) for r in base]
    for k,rows in data.items():
        samples=[r for i,r in enumerate(rows) if data["candidate"][i]["stable"] and data["classic"][i]["stable"] and r["stable"]]
        if samples:
            groups[k]=dict(n=len(samples),w95=float(np.mean([r["angular95_50hz"] for r in samples])),
                        time=float(np.mean([r["elapsed"] for r in samples])),
                        drift95=float(np.percentile([r["hold"]["travel"] for r in samples],95)),
                        energy_per_m=float(np.mean([r["energy"]/r["distance"] for r in samples])))
        else:groups[k]=dict(n=0,w95=None)
    return groups


def quality(m):
    return (1.-m["stable"]/m["n"]+2.2*m["crashed"]/m["n"]+1.3*m["over_limit"]/m["n"]
            +m["exited"]/m["n"]+.004*(m["good_w95"] or 120)+.0008*(m["travel_s"] or 80))


def assess(pool,root,name,configs,specs,short=False,disturb=False,alarm=False):
    results={}
    stats={}
    for key,setup in configs.items():
        if alarm:
            rows=list(pool.map(emergency,[(setup,r) for r in specs]))
            m=summarize_faults(rows)
            print(name,key,m,flush=True)
        else:
            rows=list(pool.map(scene,[(setup,r,short,disturb) for r in specs]))
            m=brief(rows)
            m["w95_50hz"]=float(np.mean([r["angular95_50hz"] for r in rows if r["stable"]])) if m["stable"] else None
            print(name,key,[(x,m[x]) for x in ("n","stable","crashed","over_limit","exited","w95_50hz")],flush=True)
        save(root/name/(key+".json"),dict(summary=m,scenes=specs,settings=setup,rows=rows))
        results[key]=rows
        stats[key]=m
    return stats,results


def verify_protocol():
    path=Path("runs/walk_dec13_pm/protocol.json")
    cfg=load(path)
    if cfg["active_sha"]!=fingerprint("runs/active_go1.json") or cfg["scoring_sha"]!=fingerprint(Path(__file__).resolve().parents[1] / "evaluation/walk_gate_dec13.py"):
        raise ValueError("Release or decision criteria changed during the run")


def validate(pool,out):
    seed=RIGID["validation"]
    profiles=load("runs/traction_fit_dec13/val_protocol.json")["controllers"]
    choices={f"traction{k}":dict(method="traction",profile=p) for k,p in enumerate(profiles) if p is not None}
    for name,src in (("balanced","motor_balance_q1"),("feet","foot_train_dec13")):
        path=load(f"runs/{src}/selection.json")["path"]
        for v in (.335,.405,.48):
            for g in (.68,1.):
                choices[f"{name}_{v}_{g}"]=dict(method=name,weights=path,speed=v,gain=g)
        choices[f"{name}_soft"]=dict(method=name,weights=path,speed=.445,gain=.93,lift=.55,soft=.06)
    save(out/"entrants.json",choices)
    scores,_=assess(pool,out,"dev",choices,study_rows(seed-155,6),short=True)
    ids=sorted(choices,key=lambda k:quality(scores[k]))[:4]
    # Include at least the strongest example of each actuator family.
    for family in ("traction","balanced","feet"):
        best=min((k for k in choices if k.startswith(family)),key=lambda k:quality(scores[k]))
        if best not in ids:ids.append(best)
    shortlist={k:choices[k] for k in ids}
    val,outcomes=assess(pool,out,"validation",shortlist,study_rows(seed,6,True,ROADS))
    alarm,_=assess(pool,out,"guard",shortlist,hazards(seed+70,4),alarm=True)
    best=min(ids,key=lambda k:(alarm[k]["safety_errors"],quality(val[k])))
    setup=choices[best]
    save(out/"selection.json",dict(selected=best,config=setup,development=scores,validation=val,guard=alarm,
         sha=fingerprint(setup["weights"]) if "weights" in setup else None))
    print("FROZEN",best,flush=True)


def final(pool,out):
    selection=load(out/"selection.json")
    chosen=selection["config"]
    if "weights" in chosen:assert fingerprint(chosen["weights"])==selection["sha"]
    profiles={"classic":dict(method="classic"),"long":dict(method="long"),"candidate":chosen}
    seed=RIGID["test"]
    specs=study_rows(seed,RIGID["per_class"],True,ROADS)
    report={"matched":{},"paired":{}}
    for tag,entries in (("nominal",[e for e in specs if not e[2]]),("hard",[e for e in specs if e[2]]),
                        ("sensor",study_rows(seed+100,6,True,ROADS))):
        m,rows=assess(pool,out,tag,profiles,entries,disturb=tag=="sensor")
        report[tag]=m
        report["matched"][tag]=paired_stats(rows)
        report["paired"][tag]={k:paired(rows[k],rows["candidate"],"stable") for k in ("long","classic")}
        save(out/"summary.json",report)
    report["faults"],_=assess(pool,out,"faults",profiles,hazards(RIGID["fault_seed"],12),alarm=True)
    gate=field_decision(report,("long","classic"))
    report["gate"]=gate
    save(out/"summary.json",report)
    print("Gate",gate)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--only-final",action="store_true")
    args=p.parse_args()
    verify_protocol()
    if not args.only_final:args.output.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.only_final:validate(pool,args.output)
        final(pool,args.output)
