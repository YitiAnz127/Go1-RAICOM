"""Paired CPU study for Go1 navigation. Run from the Go1 root.

Learn controller parameters only on development layouts, freeze on validation
and record the same physical tasks for both policies on the locked split.
No scene, geometry or simulated world pose is supplied to OutdoorControl.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from go1_terrain import Go1Plant, Go1Walk, Go1Stress, make_scene
from terrain_suite import Go1Control, plant_parameters, project, scenarios, run_one, summarize
from go1_ground.terrain import Box


class OutdoorControl(Go1Control):
    """Stabilize sustained inclines and discourage swerving after a crossing."""

    def __init__(self, path, mode, profile):
        super().__init__(path, mode, profile)
        self.rise_count = 0
        self.rise_end = self.align_end = -1.0

    def act(self, obs):
        vx, wz, lift = action = super().act(obs)
        p = self.profile
        t, heading = obs["t"], obs["bearing"]
        if self.last_reason == "crossing_person":
            self.align_end = t + 5.5
        # Never override any stop issued by the underlying controller.
        if (vx <= 0.04 and abs(wz) < 0.15) or self.footprint_latched:
            return action
        if p.get("restore_heading") and t < self.align_end and abs(heading) < 0.84:
            valid = obs["valid"] & (obs["depth"] > 0)
            if valid[-5:, 6:18].mean() >= 0.57:
                x, y, z = project(obs["depth"], valid, *self._capture_pose_for_reacquire(obs)).T
                c, s = math.cos(heading), math.sin(heading)
                u, v = x * c + y * s, y * c - x * s
                corridor = (u > 0.28) & (u < 1.70) & (abs(v) < 0.40)
                clear = (np.count_nonzero(corridor & (abs(z) < 0.14)) >= 8
                         and not np.any(corridor & ((z > 0.18) | (z < -0.15))))
                if clear:
                    self.last_reason = "restore_heading"
                    return (float(np.clip(vx, 0.29, 0.34)) if lift < 0.01 else vx,
                            float(np.clip(heading * p["restore_heading"], -0.64, 0.64)), lift)
        if vx > 0.04 and p.get("slope_speed"):
            climbing = self.surface == "incline" and self.traversing_until > t
            self.rise_count = self.rise_count + 1 if climbing else 0
            if self.rise_count >= 3:
                self.rise_end = t + p["slope_hold"]
            if t < self.rise_end and abs(heading) < 0.55 and abs(wz) < 0.60:
                self.last_reason = "sustained_incline"
                return p["slope_speed"], float(np.clip(heading * 2, -0.49, 0.49)), p["slope_lift"]
        return action


def outdoor_scene(layout, seed):
    """Two continuous, rigid-ground layouts with no route-specific guidance."""
    rng = np.random.default_rng(seed + 802)
    scene = make_scene("sidewalk", seed, heldout=True)
    if layout == "uneven_tiles":
        # Three staggered lanes with asymmetrical heights under left and right feet.
        boxes = []
        for j in range(3):
            x = 0.75 + rng.uniform(0, 0.1)
            while x < 7.0:
                width = float(rng.uniform(0.27, 0.53))
                boxes.append(Box(x + width / 2, (j - 1) * 0.46, width / 2, 0.23, -0.005,
                                 float(rng.uniform(0.005, 0.048)), f"tile_{len(boxes)}"))
                x += width
        seams = ((0.52, 0.65, 0.014), (7.64, 7.8, 0.026))
    elif layout == "ridge_series":
        boxes = []
        seams = tuple((x, x + float(rng.uniform(0.14, 0.53)), float(rng.uniform(0.024, 0.070)))
                      for x in (0.90, 1.92, 3.18, 4.44, 5.55, 6.65, 7.64))
    else:
        raise ValueError(layout)
    return replace(scene, feature_x=seams[0][0], feature_end_x=seams[-1][1], half_width=0.69,
                   boxes=tuple(boxes), seams=seams, friction=float(rng.uniform(0.58, 0.86)),
                   goal=(8.95, float(rng.uniform(-0.12, 0.12))))


class OutdoorEnv(Go1Walk):
    def __init__(self, layout, seed, tuning, *, scene_factory=None):
        self.seed = seed
        self.suite, self.transfer, self.fault = "outdoor", None, None
        self.scene = (scene_factory or outdoor_scene)(layout, seed)
        self.robot = Go1Plant(self.scene, **tuning)
        self.body, self.feet, self.dt = self.robot.base, self.robot.foot_ids, 0.1
        for b in self.scene.boxes:
            geom = self.robot.model.geom(b.name)
            geom.priority[0] = 1
            geom.friction[0] = self.scene.friction
            geom.solref[:] = (0.005, 1)

    def additional_checks(self, rows):
        return {"all_feet_on_path": all(abs(y) < self.scene.half_width - 0.023
                                         for r in rows for x, y, z in r["feet_xyz_m"])}


def evaluate(job):
    spec, model, profile, traces = job
    suite, layout, case, seed = spec
    tuning = plant_parameters(profile)
    if suite == "outdoor":
        env = OutdoorEnv(layout, seed, tuning)
    else:
        factory = Go1Walk if suite in ("regular24", "dev", "val", "unseen") else Go1Stress
        env = factory(case, seed, suite=suite, tuning=tuning)
    policy = OutdoorControl(model, "learned", profile)
    rates, poses = [], []
    plant = env.robot
    step = plant.step

    def measured_step(*args):
        state = step(*args)
        # 50 Hz rigid-mount attitude and angular speed while moving. Roll and pitch
        # are relative to the nominal camera mount, not optical blur measurements.
        if plant.data.time > 0.0 and np.linalg.norm(plant.data.qvel[:2]) >= 0.10:
            mat = plant.data.xmat[plant.base]
            poses.append((math.atan2(mat[7], mat[8]), math.asin(np.clip(-mat[6], -1, 1))))
            rates.append(float(np.linalg.norm(plant.data.qvel[3:6])))
        return state

    # Install after the reset warmup.
    def controller_factory(*args, **kwargs):
        plant.step = measured_step
        return policy

    with tempfile.TemporaryDirectory() as temp:
        folder = traces / suite / layout if traces else Path(temp)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            row = run_one(case, seed, "learned", model, folder, False,
                          env_factory=lambda *a, **k: env, controller_factory=controller_factory)
        finally:
            del plant.step
        trace = json.loads((folder / row["trace"]).read_text())
        row["behavior"] = dict(Counter(x["controller_reason"] for x in trace["steps"]))
        row["trace"] = str(folder / row["trace"]) if traces else None
        row["camera"] = None
        if rates:
            angles = np.rad2deg(poses)
            row["camera"] = dict(moving_ticks=len(rates),
                                 roll_rms_deg=float(np.sqrt(np.mean(angles[:, 0]**2))),
                                 pitch_rms_deg=float(np.sqrt(np.mean(angles[:, 1]**2))),
                                 rate_p95_deg_s=float(np.percentile(np.rad2deg(rates), 95)))
    row.update(suite=suite, layout=layout, go1_limit_clips=plant.saturations,
               speed_exceeded_ticks=plant.speed_exceeded, physics_ticks=plant.physics_steps,
               max_speed_ratio=plant.max_speed, max_effort_ratio=plant.max_effort,
               hazards=sorted(plant.contact_names))
    return row


def metrics(rows):
    m = summarize(rows)
    cams = [r["camera"] for r in rows if r["camera"] and r["passed"]]
    m["camera_successes"] = len(cams)
    if cams:
        for field in ("roll_rms_deg", "pitch_rms_deg", "rate_p95_deg_s"):
            m[field] = float(np.mean([c[field] for c in cams]))
    return m


def rank(m):
    return (m["collisions"], m["falls"], m["speed_exceeded_ticks"],
            -m["passed_within_rate"], m.get("rate_p95_deg_s", 1e5), m["mean_time_s"])


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def focused(start, count, part):
    for seed in range(start, start + count):
        if part != "person":
            yield "dev_stress", "ramp", "ramp", seed
        if part != "slope":
            yield "mixed8", "pedestrian_ridge", "pedestrian", seed
        if part == "both":
            yield "dev_stress", "pedestrian", "pedestrian", seed
            yield "dev_stress", "curb", "curb", seed
            yield "unseen", "threshold", "threshold", seed


def panel(start, count):
    for i, (suite, layout, case, _) in enumerate(scenarios("rate_test")):
        # All 16 task types from the original Go1 suite, with held-out seeds.
        if i >= 16:
            break
        for seed in range(start, start + count):
            yield suite, layout, case, seed


def extended(start, count):
    for seed in range(start, start + count):
        for layout in ("ridge_series", "uneven_tiles"):
            yield "outdoor", layout, "sidewalk", seed


def compare(left, right):
    pairs = list(zip(left, right, strict=True))
    for a, b in pairs:
        assert all(a[k] == b[k] for k in ("suite", "layout", "case", "seed", "goal_xy_m"))
    both = [(a, b) for a, b in pairs if a["passed"] and b["passed"] and a["camera"] and b["camera"]]
    def transitions(a, b):
        return [f"{y['suite']}/{y['layout']}/{y['seed']}" for x, y in pairs
                if x["passed"] == a and y["passed"] == b]
    result = {"gains": transitions(False, True), "losses": transitions(True, False),
              "both_passed_camera_n": len(both)}
    if both:
        for field in ("roll_rms_deg", "pitch_rms_deg", "rate_p95_deg_s"):
            result[field] = [float(np.mean([pair[i]["camera"][field] for pair in both])) for i in (0,1)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8, choices=range(1,17))
    parser.add_argument("--test-seeds", type=int, default=6, choices=range(1,49))
    parser.add_argument("--regression", choices=("all","fixed","none"), default="all")
    parser.add_argument("--manifest", type=Path, default=Path("runs/active_go1.json"))
    args = parser.parse_args()
    root = args.output
    root.mkdir(exist_ok=False, parents=True)
    config = json.loads(args.manifest.read_text())
    base = config["terrain_profile"]
    model = Path(config["terrain_model"])
    options = dict(
        slope=[{}, *[dict(slope_speed=v, slope_lift=h, slope_hold=d)
                     for v,h,d in [(0.36,0.,3.6), (0.44,0.,4.5), (0.50,0.,4.5), (0.56,0.01,4.2),
                                   (0.62,0.012,3.6), (0.54,0.022,4.5), (0.68,0.,3.6)]]],
        person=[{}, *[dict(restore_heading=k) for k in (1.25,1.8,2.4,3.1)]])
    report = {"model": str(model), "baseline":base, "options":options,
              "sha256":{str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in (model, model.with_suffix(".controller.json"),
                                  model.with_name("reference.onnx"), Path(__file__))},
              "scope":"MuJoCo controller parameter search. Goal from simulation. Camera metrics are "
                      "motion proxies on matched passes at speeds >=0.10 m/s, no optical image test.",
              "splits": {"screen": 8326100,"validation":8326200,
                         "locked":8326300,"extended":8326400,"test_seeds":args.test_seeds}}
    save(root / "protocol.json",report)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        def run(name, specs, profile, traces=False):
            folder = root / name
            samples = [(s,model,profile,folder if traces else None) for s in specs]
            rows = list(pool.map(evaluate, samples))
            m = metrics(rows)
            save(folder / "summary.json",dict(profile=profile,summary=m,episodes=rows))
            print(json.dumps({"panel":name,**m}),flush=True)
            return m,rows

        best = {}
        for part, choices in options.items():
            scores = [run(f"dev/{part}{i}",focused(8326100,8,part),{**base,**opt})[0]
                      for i,opt in enumerate(choices)]
            best[part] = choices[min(range(1,len(choices)),key=lambda i:rank(scores[i]))]
        candidates = [base,{**base,**best["slope"]},{**base,**best["person"]},
                      {**base,**best["slope"],**best["person"]}]
        val = [run(f"validation/{i}",focused(8326200,8,"both"),p)[0] for i,p in enumerate(candidates)]
        chosen = min(range(4),key=lambda i:rank(val[i]))
        selected = candidates[chosen]
        save(root/"selection.json",dict(index=chosen,validation=val,profiles=candidates))
        save(root/"profile.json",selected)
        print(json.dumps({"freeze":chosen,"profile":selected}),flush=True)
        report["selected"] = chosen
        report["results"] = {}
        panels = {"locked":list(panel(8326300,args.test_seeds)),
                  "extended":list(extended(8326400,args.test_seeds))}
        if args.regression != "none":
            panels["fixed"] = list(scenarios("fixed"))
        if args.regression == "all":
            panels["transfer"] = [*scenarios("4900"),*scenarios("5200")]
            panels["prior96"] = list(scenarios("rate_test"))
        for name, specs in panels.items():
            m0,r0 = run(name+"/baseline",specs,base,name=="extended")
            m1,r1 = run(name+"/selected",specs,selected,name=="extended") if chosen else (m0,r0)
            report["results"][name] = dict(baseline=m0,selected=m1,paired=compare(r0,r1))
            save(root/"summary.json",report)


if __name__ == "__main__":
    main()
