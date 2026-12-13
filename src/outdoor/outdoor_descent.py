"""Specialist candidate for descending a visually verified, continuous grade."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

import outdoor_fit as study
from field_distance import road, Road
from outdoor_incline import InclineControl, project, protocol


def evidence(obs, pose):
    """Return (start grade, near height) or None for an unsupported corridor."""
    d = obs["depth"]
    valid = obs["valid"] & np.isfinite(d) & (d > 0)
    if valid[-5:, 6:18].mean() < .54:
        return None
    x, y, z = project(d,valid,*pose).T
    near = (abs(y) < .30) & (x > .35) & (x < 1.64)
    if not near.any() or np.any(near & ((z < -.292) | (z > .07))):
        return None
    if np.any((abs(y)<.42) & (x < 1.65) & (z > .17)):
        return None
    row = np.nonzero(valid)[0]
    surface = []
    for i in range(d.shape[0]-1, -1, -1):
        band = near & (row==i)
        if band.sum() < 3:
            continue
        sides = y[band]
        if (sides.min()>-.06 or sides.max()<.06):
            continue
        # Reject spurious averages over occlusions or a discontinuous edge.
        if np.ptp(z[band]) > .05:
            return None
        surface.append((np.median(x[band]),np.median(z[band])))
    if len(surface)<4 or surface[0][0]>.84 or surface[-1][0]<1.02:
        return None
    delta = np.diff(surface,axis=0)
    dx, dz = delta.T
    if np.any((dx<.02)|(dx>.45)|(dz < -.28*dx-.008)|(dz>.03)):
        return None
    # Three successive surface samples with a bounded, consistent downhill
    # tangent. A low flat floor seen across a cliff cannot initiate a descent.
    ok = (dz < -.075*dx) & (dz > -.276*dx)
    links = ok[:-1] & ok[1:] & (dx[:-1]+dx[1:]>.265)
    top = float(surface[0][1])
    onset = bool(links.any() and -.089 < top < .02 and
                 top-surface[-1][1]>.049 and abs(pose[1])<.085)
    return onset, top


class DescentControl(InclineControl):
    """Release a simulated slope stop only with sustained close-range support."""
    def __init__(self,path,mode,profile):
        super().__init__(path,mode,profile)
        self.hits = self.clear_frames = self.supported = 0
        self.valid_until = self.previous_stamp = -1.
        self.in_grade = self.on_slope = False

    def act(self,obs):
        action = super().act(obs)
        if not self.profile.get("descent_speed"):
            return action
        t = obs["t"]
        stamp = obs.get("depth_source_t",t)
        if (not 0<=t-stamp<=.22 or stamp<=self.previous_stamp or
                self.last_reason in {"missing_depth","reacquire_clearance","crossing_person",
                                     "wait_for_clearance"}):
            self.hits = self.supported = self.clear_frames = 0
            if self.in_grade:
                self.last_reason = "descent_sensor_stop"
                return 0.,0.,0.
            return action
        if stamp-self.previous_stamp>.16:
            self.hits = self.supported = 0
        self.previous_stamp = stamp
        if (not self.in_grade and self.last_reason not in ("downward_edge","avoid")
                and not self.hits and not self.footprint_latched):
            return action
        ev = evidence(obs,self._capture_pose_for_reacquire(obs))
        if ev is None or abs(obs["bearing"])>.42 or abs(obs["roll"])>.18:
            self.hits = self.supported = self.clear_frames = 0
            if self.in_grade:
                self.last_reason = "descent_unverified_stop"
                return 0.,0.,0.
            return action
        onset, height = ev
        self.hits = self.hits+1 if onset else 0
        self.supported += 1
        if not self.in_grade:
            if self.hits < 3:
                return action
            self.in_grade = True
            self.valid_until = t + 9.
            self.on_slope = False
            self.clear_frames = 0
        if self.supported < 2 or t>self.valid_until:
            self.last_reason = "descent_unverified_stop"
            return 0.,0.,0.
        self.on_slope |= height < -.095
        clear = self.on_slope and height > -.077 and not onset
        self.clear_frames = self.clear_frames + 1 if clear else 0
        self.footprint_latched = False
        if self.clear_frames >= 3:
            self.in_grade = False
            self.hits = self.supported = 0
        self.last_reason = "verified_descent"
        return self.profile["descent_speed"], float(np.clip(1.8*obs["bearing"],-.35,.35)), 0.


class ExitTest(Road):
    """A held-out cliff immediately after a full downhill transition."""
    def install(self,root):
        super().install(root)
        if self.case=="edge":
            slab=root.find(".//geom[@name='terrain_walkway']")
            slab.set("pos",f"{(self.feature_x-5)/2} 0 -.1")
            slab.set("size",f"{(self.feature_x+5)/2} {self.half_width} .1")


def route(layout, seed):
    if layout in ("pavement","hills"):
        return road(layout, seed)
    original = road("hills",seed)
    if layout=="single":
        # First hill of a route, unobstructed exit to the short-course goal.
        route = replace(original,boxes=tuple(b for b in original.boxes if b.x<5),
                        seams=original.seams[:1],feature_end_x=9.5,goal=(10.6,0.))
        route.hills=original.hills[:1]
        return route
    rng=np.random.default_rng(seed+407)
    is_edge=layout=="slope_then_edge"
    if not is_edge and layout!="slope_outage":
        raise ValueError(layout)
    lip=float(rng.uniform(4.93,5.32))
    onset=float(rng.uniform(6.9,7.6))
    obj=ExitTest(**vars(study.make_scene("edge" if is_edge else "depth_loss",seed,heldout=True)))
    obj.boxes=obj.seams=()
    obj.feature_x=obj.feature_end_x=lip
    obj.half_width=.72
    obj.goal=(6.2,0.)
    obj.friction=original.friction
    obj.loss_interval=None if is_edge else (onset,onset+1.6)
    obj.hills=[(1.2,float(rng.uniform(.12,.225)))]
    return obj


def setup():
    study.OutdoorControl=DescentControl
    study.outdoor_scene=route


def evaluate(job):
    layout=job[0][1]
    protocol.PROTOCOL["time_limit_s"]=380. if layout in ("pavement","hills") else 40.
    return study.evaluate(job)


def summary(rows):
    m=study.metrics(rows)
    m["stops"]=sum(r["parked_at_end"] for r in rows)
    m["downhill_used"]=sum("verified_descent" in r["behavior"] for r in rows)
    m["mean_progress_m"]=float(np.mean([r["goal_progress_m"] for r in rows]))
    m["min_progress_m"]=float(min(r["goal_progress_m"] for r in rows))
    m["min_cliff_clearance_m"]=min((r["closest_front_clearance_m"] for r in rows
                                     if r["case"]=="edge"),default=None)
    return m


def order(m):
    return (m["collisions"],m["falls"],m["speed_exceeded_ticks"],-m["passed_within_rate"],
            -m["mean_progress_m"],m.get("rate_p95_deg_s",1e6),m["mean_time_s"])


def regression():
    old=[s for group in ("fixed","4900","5200","rate_test") for s in study.scenarios(group)]
    new=list(study.panel(8570600,8))
    return [s for s in old+new if s[2] in ("edge","depth_loss")]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=16,choices=range(1,17))
    p.add_argument("--manifest",type=Path,default=Path("runs/active_go1.json"))
    p.add_argument("--profile",type=Path,default=Path("runs/incline_1212b/profile.json"))
    p.add_argument("--seeds",type=int,default=6,choices=range(2,21))
    args=p.parse_args()
    cfg=json.loads(args.manifest.read_text())
    model=Path(cfg["terrain_model"])
    base=json.loads(args.profile.read_text())
    if base.get("descent_speed") or not base.get("lock_edge") or not base.get("grade_velocity"):
        p.error("Expected the frozen, edge-latching incline profile")
    output=args.output
    output.mkdir(parents=True,exist_ok=False)
    profiles=[base,*[dict(base,descent_speed=s) for s in (.29,.32,.35,.38,.41,.44)]]
    paths=[Path(__file__),Path(study.__file__),Path(__file__).with_name("outdoor_incline.py"),
           Path(__file__).with_name("field_distance.py"),model,model.with_name("reference.onnx"),
           model.with_suffix(".controller.json"),args.profile]
    report=dict(profiles=profiles, model=str(model),seeds=args.seeds,goal_m=100,limit_s=380,
                sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
                splits=dict(dev=8570300,val=8570400,roads=8570500,regression=8570600,hazards=8570700),
                note="Specialist only. MuJoCo, local goal supplied. Hard-surface road, 10 hills "
                     "per 100 m hills route. Motion data is not optical image quality.")
    study.save(output/"protocol.json",report)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
        def run(name,specs,indices):
            rows={i:[None]*len(specs) for i in indices}
            tasks={pool.submit(evaluate,(s,model,profiles[i],None)):(i,k)
                   for k,s in enumerate(specs) for i in indices}
            for future in as_completed(tasks):
                i,k=tasks[future]
                row=rows[i][k]=future.result()
                if name=="distance":
                    print(name,row["layout"],row["seed"],i,row["passed"],
                          round(row["goal_progress_m"],3),flush=True)
                    study.save(output/name/"partial.json",rows)
            metrics={i:summary(rows[i]) for i in indices}
            for i in indices:
                print(json.dumps(dict(panel=name,profile=i,**metrics[i])),flush=True)
                study.save(output/name/f"{i}.json",
                           dict(profile=profiles[i],summary=metrics[i],episodes=rows[i]))
            return metrics,rows

        def single(start,n):
            return [("outdoor","single","sidewalk",s) for s in range(start,start+n)]
        dev,_=run("development",single(8570300,8),list(range(len(profiles))))
        valids=[0,*sorted(range(1,len(profiles)),key=lambda i:order(dev[i]))[:2]]
        val,_=run("validation",single(8570400,12),valids)
        chosen=min(valids[1:],key=lambda i:order(val[i]))
        study.save(output/"selection.json",dict(dev=dev,validation=val,chosen_candidate=chosen))
        study.save(output/"profile.json",profiles[chosen])
        print("specialist frozen",chosen,flush=True)
        report.update(chosen_candidate=chosen,results={})
        def paired(name,records):
            left,right=records[0],records[chosen]
            report["results"][name]=dict(incline=summary(left),candidate=summary(right),
                paired=study.compare(left,right))
            study.save(output/"summary.json",report)

        _,safety=run("regression",regression(),[0,chosen])
        paired("regression",safety)
        stress=[("outdoor",layout,case,s) for s in range(8570700,8570708)
                for layout,case in (("slope_then_edge","edge"),("slope_outage","depth_loss"))]
        _,hazards=run("post_slope",stress,[0,chosen])
        for label,case in (("slope_then_edge","edge"),("slope_outage","depth_loss")):
            paired(label,{i:[r for r in rows if r["case"]==case] for i,rows in hazards.items()})
        distance=[("outdoor",layout,"sidewalk",s) for s in range(8570500,8570500+args.seeds)
                  for layout in ("hills","pavement")]
        _,results=run("distance",distance,[0,chosen])
        for name in ("hills","pavement"):
            paired(name,{i:[r for r in rows if r["layout"]==name] for i,rows in results.items()})
        report["gate"]=dict(
            no_safety_regressions=not report["results"]["regression"]["paired"]["losses"],
            no_unverified_edge_crossing=all(r["checks"]["feet_and_body_before_edge"]
                                            for r in hazards[chosen] if r["case"]=="edge"),
            outage_stop=all(r["checks"]["parked_during_outage"]
                            for r in hazards[chosen] if r["case"]=="depth_loss"),
            no_speed_events=all(not r["speed_exceeded_ticks"] for key in (results,hazards,safety)
                                for r in key[chosen]),
            no_collisions_or_falls=all(not r["collision"] and not r["fallen"]
                                       for key in (results,hazards,safety) for r in key[chosen]))
        study.save(output/"summary.json",report)


if __name__=="__main__":
    main()
