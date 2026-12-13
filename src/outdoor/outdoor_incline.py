"""Select a depth-gated grade response with separate, paired terrain tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

import outdoor_fit as study
from go1_ground import evaluate as protocol
from go1_ground.terrain import Scene, Box
from outdoor_fit import OutdoorControl, metrics, compare, save, rank, panel, scenarios, project


def grade_visible(obs, pose):
    """Require a contiguous sloping surface. A vertical riser fails the dx test."""
    valid = obs["valid"] & np.isfinite(obs["depth"]) & (obs["depth"] > 0)
    if valid.sum() < 12:
        return False
    x, y, z = project(obs["depth"], valid, *pose).T
    corridor = (x > 0.4) & (x < 2.18) & (np.abs(y) < 0.29)
    rows = np.nonzero(valid)[0]
    last = None
    for i in range(valid.shape[0]-1, -1, -1):
        group = (rows == i) & corridor
        if group.sum() < 2:
            last = None
            continue
        a, h = float(np.median(x[group])), float(np.median(z[group]))
        if last is not None:
            dx, dh = a - last[0], h - last[1]
            if 0.03 < dx < 0.39 and 0.105 * dx < dh < 0.365 * dx:
                count += 1
                if count >= 4 and a-start >= 0.40 and h-low > 0.092:
                    return True
                last = a, h
                continue
        start, low, count = a, h, 1
        last = a, h
    return False


class InclineControl(OutdoorControl):
    def __init__(self, path, mode, profile):
        super().__init__(path, mode, profile)
        self.positive = 0
        self.expiry = self.last_depth_time = -1.

    def act(self, obs):
        vx, wz, lift = result = super().act(obs)
        p = self.profile
        if not p.get("grade_velocity"):
            return result
        t = float(obs["t"])
        stamp = float(obs.get("depth_source_t", t))
        if self.footprint_latched or vx <= 0.04 or not 0 <= t - stamp <= 0.25:
            self.positive = 0
            self.expiry = -1.
            return result
        if stamp > self.last_depth_time:
            if stamp - self.last_depth_time > 0.15:
                self.positive = 0
            self.last_depth_time = stamp
            # Only evaluate when moving toward a potential rise. Confirm using
            # measured depth geometry, not the underlying surface label alone.
            detected = (lift > .003 or self.surface == "incline") and grade_visible(
                obs, self._capture_pose_for_reacquire(obs))
            self.positive = self.positive + 1 if detected else 0
            if self.positive >= 2:
                self.expiry = t + p["grade_memory"]
        if t < self.expiry and abs(obs["bearing"]) < 0.55 and abs(wz) < 0.60:
            self.last_reason = "confirmed_grade"
            return p["grade_velocity"], float(np.clip(2 * obs["bearing"], -0.49, 0.49)), p["grade_raise"]
        return result


class LongPath(Scene):
    def install(self, root):
        super().install(root)
        # The standard terrain support slab ends at x=10 m.
        slab = root.find(".//geom[@name='terrain_walkway']")
        pos = slab.get("pos").split()
        size = slab.get("size").split()
        pos[0], size[0] = "11", "16"  # [-5, 27]
        slab.set("pos"," ".join(pos))
        slab.set("size"," ".join(size))


def long_road(layout, seed):
    if layout != "long_road":
        raise ValueError(layout)
    rng = np.random.default_rng(seed + 91)
    origin = study.make_scene("sidewalk", seed, heldout=True)
    boxes, ridges = [], []
    for index in range(4):
        left = 0.85 + 5.7 * index
        for j in range(3):
            x = left + rng.uniform(0., .08)
            while x < left + 3.65:
                width = float(rng.uniform(.29, .58))
                h = float(rng.uniform(.004, .048))
                boxes.append(Box(x + width/2, (j-1)*.46, width/2, .23, -.004,
                                 h, f"rough_{len(boxes)}"))
                x += width
        ridges.append((left + 4.56, left + 4.85, float(rng.uniform(.027,.065))))
    route = replace(origin, feature_x=.85, feature_end_x=ridges[-1][1],
                    half_width=.69, boxes=tuple(boxes), seams=tuple(ridges),
                    friction=float(rng.uniform(.56,.86)), goal=(24.,float(rng.uniform(-.12,.12))))
    return LongPath(**vars(route))


def worker_init():
    # Private worker bindings keep the original evaluator and its protocol
    # identical for both policies. No changes to the installed source files.
    study.OutdoorControl = InclineControl
    study.outdoor_scene = long_road


def episode(job):
    long = job[0][1] == "long_road"
    limit = protocol.PROTOCOL["time_limit_s"]
    try:
        if long:
            protocol.PROTOCOL["time_limit_s"] = 110.
        row = study.evaluate(job)
        row["confirmed_frames"] = row["behavior"].get("confirmed_grade", 0)
        return row
    finally:
        protocol.PROTOCOL["time_limit_s"] = limit


def screen(start, count, full=False):
    for i in range(start,start+count):
        for case in ("ramp","curb"):
            yield "dev_stress",case,case,i
            if full:
                yield "unseen",case,case,i
        if full:
            yield "dev_stress","threshold","threshold",i
            yield "mixed8","pedestrian_ridge","pedestrian",i


def summarize(rows):
    report = metrics(rows)
    report["triggered"] = {
        key:sum(int(r["confirmed_frames"]>0) for r in rows if r["layout"]==key)
        for key in report["by_layout"]
    }
    report["minimum_progress_m"] = min(r["goal_progress_m"] for r in rows)
    report["mean_distance_m"] = float(np.mean([r["actual_distance_m"] for r in rows]))
    return report


def grade_rank(m):
    return (m["triggered"].get("curb",0),m["triggered"].get("threshold",0),*rank(m))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,default=Path("runs/active_go1.json"))
    p.add_argument("--output", required=True,type=Path)
    p.add_argument("--workers",type=int,choices=range(1,17),default=12)
    args = p.parse_args()
    root = args.output
    cfg = json.loads(args.manifest.read_text())
    base = cfg["terrain_profile"]
    if base.get("restore_heading") or base.get("slope_speed") or base.get("grade_velocity"):
        p.error("Expected the original terrain profile without earlier experimental options.")
    model = Path(cfg["terrain_model"])
    options = [base, *[dict(base,grade_velocity=v,grade_raise=h,grade_memory=d)
            for v,h,d in ((.36,0.,3.6),(.44,0.,4.5),(.50,0.,4.5),(.56,.010,4.2),
                          (.62,.012,3.6),(.54,.022,4.5),(.68,0.,3.6),(.52,.004,3.2),
                          (.59,.006,3.5),(.64,.018,3.5),(.74,.035,4.5),(.78,.030,3.4),
                          (.70,.045,3.8),(.64,.045,4.),(.54,.049,4.4),(.80,.050,3.6))]]
    root.mkdir(parents=True,exist_ok=False)
    hashes = {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (
        Path(__file__),Path(study.__file__),model,model.with_suffix(".controller.json"),
        model.with_name("reference.onnx"),args.manifest)}
    report = dict(sha256=hashes, baseline=base, model=str(model),candidates=options,
                  splits=dict(dev=8326100,validation=8326200,locked=8341700,long_road=8341800),
                  note="MuJoCo grade response paired with the original Go1 terrain profile. "
                       "10 new seeds, plus 10 rigid roads to a 24 m target within 110 s. "
                       "Moving-body angular motion proxies evaluated at 50 Hz, not image sharpness.")
    save(root/"protocol.json",report)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=worker_init) as pool:
        def run(name,specs,profile):
            folder=root/name
            jobs=[(spec,model,profile,None) for spec in specs]
            rows=list(pool.map(episode,jobs))
            m=summarize(rows)
            save(folder/"summary.json",dict(profile=profile,summary=m,episodes=rows))
            print(json.dumps(dict(panel=name,**m)),flush=True)
            return m,rows

        dev = [run(f"dev/{i}",screen(8326100,8),profile)[0] for i,profile in enumerate(options)]
        finalists = [0,*sorted(range(1,len(options)),key=lambda i:grade_rank(dev[i]))[:3]]
        val = {i:run(f"validation/{i}",screen(8326200,8,True),options[i])[0] for i in finalists}
        chosen = min(finalists,key=lambda i:grade_rank(val[i]))
        save(root/"selection.json",dict(development=dev,validation=val,chosen=chosen))
        save(root/"profile.json",options[chosen])
        print(json.dumps({"freeze":chosen,"profile":options[chosen]}),flush=True)
        report.update(selected=chosen,results={})
        parts = dict(locked=list(panel(8341700,10)),fixed=list(scenarios("fixed")),
                     transfer=[*scenarios("4900"),*scenarios("5200")],
                     prior96=list(scenarios("rate_test")),
                     long_road=[("outdoor","long_road","sidewalk",i) for i in range(8341800,8341810)])
        for name,specs in parts.items():
            a,r=run(name+"/baseline",specs,base)
            b,s=run(name+"/selected",specs,options[chosen]) if chosen else (a,r)
            report["results"][name]=dict(baseline=a,selected=b,paired=compare(r,s))
            save(root/"summary.json",report)


if __name__ == "__main__":
    main()
