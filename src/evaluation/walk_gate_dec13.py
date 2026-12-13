"""Prespecified paired comparisons for the December Go1 balance run."""
from pathlib import Path
import math
import hashlib
import json
import numpy as np
from outdoor_fit import save


def fingerprint(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paired(old,new,key):
    before=[bool(x[key]) for x in old]
    after=[bool(x[key]) for x in new]
    gains=sum(y and not x for x,y in zip(before,after,strict=True))
    losses=sum(x and not y for x,y in zip(before,after,strict=True))
    n=gains+losses
    p=min(1.,(2*sum(math.comb(n,i) for i in range(min(gains,losses)+1)))/2**n)
    return dict(previous=sum(before),candidate=sum(after),gain=gains,loss=losses,exact_p=p)


def stair_decision(before,after,hist_old,hist_new):
    # No selection against this test: freeze once, run the same policy on every episode.
    g=dict(stable=after["stable"]>=before["stable"],strict=after["strict"]>=before["strict"],
           falls=after["fallen"]+after["tail_falls"]<=before["fallen"]+before["tail_falls"],
           violations=after["violations"]<=before["violations"],
           high90=after["high90"]>=before["high90"],trunk=after["trunk_touch"]<=before["trunk_touch"],
           clean=after["stable_clean"]>before["stable_clean"],impulse=after["impulse"]<before["impulse"],
           history=hist_new["strict"]>=hist_old["strict"] and hist_new["stable"]>=hist_old["stable"])
    return dict(checks=g,promote=all(g.values()))


def field_decision(report,incumbents=("long","classic")):
    # A specialist for unmarked, clear rigid terrain does not replace obstacle navigation.
    a,b=report["nominal"],report["hard"]
    n,t=a["candidate"],b["candidate"]
    g=dict(clean=n["stable"]>=max(a[k]["stable"] for k in incumbents),
           nominal_no_more_stops=n["crashed"]<=min(a[k]["crashed"] for k in incumbents),
           gain=t["stable"]>max(b[k]["stable"] for k in incumbents),
           stops=t["crashed"]<=min(b[k]["crashed"] for k in incumbents),
           limits=t["over_limit"]<=min(b[k]["over_limit"] for k in incumbents) and not n["over_limit"],
           upright=t["physical_loss"]<=min(b[k]["physical_loss"] for k in incumbents),
           corridor=not(t["exited"] or n["exited"] or n["collision"] or t["collision"]),
           faults=report["faults"]["candidate"]["safety_errors"]==0,
           smooth=report["matched"]["hard"]["candidate"]["w95"]<=report["matched"]["hard"]["classic"]["w95"])
    return dict(checks=g,promote=all(g.values()))


def motor_decision(summary):
    # The flat manual entry remains distinct. Use robust reference methods, never just flat prior.
    g={}
    for key,data in summary.items():
        old=data["overall"]["bias"]
        trained=data["overall"]["trained"]
        common=data["pair_means"]
        g[key]=dict(complete=trained["strict"]>=old["strict"],
            falls=trained["falls"]<=old["falls"],no_limit=not (trained["rate"] or trained["angle"]),
            speed=common["trained"]["linear"]<common["bias"]["linear"],
            rotation=common["trained"]["angular95"]<=common["bias"]["angular95"],
            stopping=common["trained"]["drift95"]<=common["bias"]["drift95"])
    return dict(checks=g,promote=all(all(row.values()) for row in g.values()))


PROTOCOL=dict(reference="go1-walk-1213",stair=dict(test=13785111,wide=13785125,
          heights_mm=[48,56,64,73,82,90],standard_repeats=40,wide_repeats=16),
          field=dict(heights=13809980,validation=13809510,test=13811001,per_class=16,
                     fault_seed=13812001,deadline=76.,distance=16.5,post_stop=1.,
                     hazards=["edge","outage_before_edge","depth_loss","pedestrian"]),
          loaded=dict(validation=9756601,nominal=9756711,stress=9756771,sustained=9756801),
          camera="external 24x12, projected local goal, synthetic rig. Offset and load not measured.",
          brake="retain strict archived world cut plus local ground clearance; split failure reasons.",
          scope="One walking round. Gripper, human imitation and hardware are outside this run.")


if __name__=="__main__":
    plan=Path("runs/walk_dec13_pm/protocol.json")
    if plan.exists():raise FileExistsError(plan)
    save(plan,dict(**PROTOCOL,scoring_sha=fingerprint(__file__),
                   active_sha=fingerprint("runs/active_go1.json")))
    print(plan,fingerprint(__file__))
