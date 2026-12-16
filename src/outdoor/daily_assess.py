"""Headless paired measurements for the desktop depth-walking controllers.

The evaluator, camera, scene generators, motor guard and timestep are the ones
used by the Go1 release. Neither the controller nor the gait gets a map, seed,
geometry, scoring data, true friction or the benchmark's contact diagnostics.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from src import ROOT
from src.resources import settings
from go1_ground import evaluate as protocol
from go1_ground.acceptance import MIXED_CASES
from go1_ground.stress import STRESS_CASES
from go1_terrain import Go1Walk, Go1Stress
from outdoor_fit import OutdoorEnv
from outdoor_incline import InclineControl
from outdoor_descent import route as slope_route
from descent_exit import ReturnControl
from field_distance import road
from terrain_suite import plant_parameters, scenarios

OUT = ROOT/"runs/daily_1214"
BASE = settings()
VISION = ROOT/BASE["terrain_model"]
OLD = BASE["terrain_profile"]
LONG = ("hills", "pavement")
SURFACES = ("ridge_series", "uneven_tiles")
FAULT = ("slope_then_edge", "slope_outage")


def sources():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
        VISION, VISION.with_suffix(".controller.json"), VISION.with_name("reference.onnx"),
        VISION.with_name("reference.controller.json"), ROOT/"vendor/weeble/policies/go1-walk-rough-s0.json",
        ROOT/"go1_hardware.json", Path(__file__))}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as fp:
        json.dump(data, fp, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def make_env(spec, cfg):
    suite, layout, case, seed = spec
    if layout in (*LONG, *FAULT, "single"):
        long = True
        tuning = dict(OLD, descent_speed=.44, level_exit=True)
    else:
        long = False
        tuning = dict(OLD)
    params = plant_parameters(tuning)
    if suite == "outdoor":
        generator = road if layout in LONG else slope_route if long else None
        env = OutdoorEnv(layout, seed, params, scene_factory=generator)
    else:
        env_type = Go1Walk if suite in ("regular24", "dev", "val", "unseen") else Go1Stress
        env = env_type(case, seed, suite=suite, tuning=params)
    if cfg:
        from daily_control import controller
        agent = controller(VISION, tuning, long, cfg, plant=env.robot)
    else:
        agent = (ReturnControl if long else InclineControl)(VISION, "learned", tuning)
    return env, agent


class Motion:
    """Rigid-mount motion and tangential slip at loaded foot contacts, sampled at 50 Hz."""
    def __init__(self, robot, slip=True, margins=False):
        self.robot = robot
        self.raw = robot.step
        self.rows = []
        self.slip = slip
        self.slips = []
        self.force = np.empty(6)
        self.twist = np.empty(6)
        self.targets = []
        self.nearest = None
        self.person = None
        self.clearance = margins and bool(robot.hazards)
        if self.clearance:
            self.members = np.array(sorted(robot.robot_ids))
            self.hazards = np.array(sorted(robot.hazards))
            self.human = np.array([robot.model.geom(i).name.startswith("person_")
                                   for i in self.hazards])
            self.ids = np.r_[self.members, self.hazards]
            self.bounds = robot.model.geom_aabb[self.ids]
            self.gaps = np.full(len(self.hazards), np.inf)

    def step(self, *args):
        state = self.raw(*args)
        p = self.robot
        d, m = p.data, p.model
        rot = d.xmat[p.base]
        moving = np.linalg.norm(d.qvel[:2]) >= .1
        self.rows.append((d.time, moving, math.atan2(rot[7], rot[8]), math.asin(np.clip(-rot[6], -1, 1)),
                          *d.qvel[3:6], *d.qvel[:2]))
        self.targets.append(d.ctrl.copy())
        if self.clearance:
            # The gap between world axis-aligned bounding boxes is a lower
            # bound on separation. A zero lower bound does not imply contact.
            # This avoids a MuJoCo 3.3.7 distance-query zero for distant boxes.
            k = len(self.members)
            rot = d.geom_xmat[self.ids].reshape(-1,3,3)
            centre = d.geom_xpos[self.ids] + np.einsum("ijk,ik->ij",rot,self.bounds[:,:3])
            half = np.einsum("ijk,ik->ij",np.abs(rot),self.bounds[:,3:])
            delta = np.abs(centre[:k,None,:]-centre[None,k:,:])-half[:k,None,:]-half[None,k:,:]
            lower = np.linalg.norm(np.maximum(delta,0.),axis=2)
            self.gaps = np.minimum(self.gaps,lower.min(axis=0))
            self.nearest = float(self.gaps.min())
            if self.human.any():
                self.person = float(self.gaps[self.human].min())
        if self.slip and moving:
            for i, contact in enumerate(d.contact):
                if contact.efc_address < 0:
                    continue
                a, b = int(contact.geom1), int(contact.geom2)
                if a in p.foot_number:
                    a, b = b, a
                if b not in p.foot_number or m.geom_bodyid[a] != 0:
                    continue
                mujoco.mj_contactForce(m, d, i, self.force)
                if self.force[0] <= 4.:
                    continue
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, b, self.twist, 0)
                velocity = self.twist[3:] + np.cross(self.twist[:3], contact.pos - d.geom_xpos[b])
                normal = contact.frame[:3]
                self.slips.append(float(np.linalg.norm(velocity - np.dot(velocity, normal)*normal)))
        return state

    def quality(self):
        arr = np.asarray(self.rows, dtype=float)
        mask = arr[:, 1] > 0
        move = arr[mask] if mask.any() else arr
        lean = np.linalg.norm(move[:, 2:4], axis=1)
        rate = np.linalg.norm(move[:, 4:7], axis=1)
        twist = np.linalg.norm(move[:, 4:6], axis=1)
        delta = np.diff(self.targets, axis=0)
        return dict(rate95=float(np.degrees(np.percentile(rate, 95))),
                    rp_rate95=float(np.degrees(np.percentile(twist, 95))),
                    tilt_rms=float(np.degrees(np.sqrt(np.mean(lean**2)))),
                    tilt_max=float(np.degrees(lean.max())),
                    angular_acc95=float(np.degrees(np.percentile(np.linalg.norm(
                        np.diff(arr[:, 4:7], axis=0), axis=1), 95))/.02) if len(arr)>1 else 0.,
                    target_rms=float(np.sqrt(np.mean(delta*delta))) if delta.size else 0.,
                    slip95=float(np.percentile(self.slips, 95)) if self.slips else None,
                    slip_mean=float(np.mean(self.slips)) if self.slips else None, contacts=len(self.slips))


def park(robot):
    """One second after goal crossing; independent of the original pass score."""
    start = robot.data.qpos[:2].copy()
    speed, drift = [], 0.
    fallen = collision = False
    for _ in range(50):
        status = robot.step(0., 0., 0.)
        fallen |= bool(status["fallen"])
        collision |= bool(status["collision"])
        drift = max(drift,float(np.linalg.norm(robot.data.qpos[:2]-start)))
        speed.append(float(np.linalg.norm(robot.data.qvel[:2])))
        if collision or fallen:
            break
    still = float(np.mean(speed[-10:]))
    upright = float(robot.data.xmat[robot.base,8]) >= .90
    limits = bool(robot.speed_exceeded or robot.position_exceeded or robot.max_effort>1.00001)
    ok = upright and not (collision or fallen or limits) and still <= .14 and drift <= .30
    return dict(stable=bool(ok), drift=drift, speed=still, fallen=fallen,
                collision=collision, limits=limits)


class BodyContact:
    """Measure non-foot contact force without feeding it into the controller."""
    def __init__(self, robot):
        self.robot = robot
        self.parts = robot.robot_ids.difference(robot.foot_ids)
        self.force = np.empty(6)
        self.peak = self.impulse = 0.
        self.name = None

    def substep(self):
        p = self.robot
        for i,c in enumerate(p.data.contact):
            if c.efc_address < 0:
                continue
            a,b = map(int,c.geom)
            part = a if a in self.parts else b if b in self.parts else None
            if part is None:
                continue
            mujoco.mj_contactForce(p.model,p.data,i,self.force)
            force = max(0.,float(self.force[0]))
            self.impulse += force*p.model.opt.timestep
            if force > self.peak:
                self.peak = force
                self.name = p.model.body(p.model.geom_bodyid[part]).name


def episode(job):
    spec, cfg, trace, slip, *extra = job
    detail = bool(extra and extra[0])
    suite, layout, case, seed = spec
    env, agent = make_env(spec, cfg)
    robot = env.robot
    contact = BodyContact(robot) if len(extra)>1 and extra[1] else None
    if contact is not None:
        robot.motion_probe = contact
    motion = Motion(robot, slip, detail)
    identity = hashlib.sha256()

    def factory(*args, **kwargs):
        for param in (robot.model.geom_pos, robot.model.geom_size, robot.model.geom_friction,
                      robot.data.qpos, robot.data.qvel, robot.data.ctrl):
            identity.update(param.tobytes())
        robot.step = motion.step
        return agent

    previous = protocol.PROTOCOL["time_limit_s"]
    protocol.PROTOCOL["time_limit_s"] = 380. if layout in LONG else 40.
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=OUT) as temp:
            log = Path(temp)
            report = protocol.run_one(case, seed, "learned", VISION, log, False,
                                      env_factory=lambda *a, **k: env, controller_factory=factory)
            data = json.loads((log/report.pop("trace")).read_text())
            steps = data["steps"]
            behavior = Counter(s["controller_reason"] for s in steps)
            if trace:
                write(trace/suite/f"{layout}_{seed}.json", data)
    finally:
        protocol.PROTOCOL["time_limit_s"] = previous
        if "step" in robot.__dict__:
            del robot.step
    failures = [k for k,v in report["checks"].items() if not v]
    violation = bool(robot.speed_exceeded or robot.position_exceeded or robot.max_effort > 1.00001)
    mechanical = not (report["collision"] or report["fallen"] or violation)
    safe = mechanical and not set(failures).intersection(
        {"feet_and_body_before_edge", "parked_at_edge", "parked_during_outage",
         "no_stale_valid_depth_in_outage", "all_feet_on_path"})
    result = dict(**report, suite=suite, layout=layout, failed=failures, behavior=dict(behavior),
                  strict=bool(report["passed"] and not violation), safe=bool(safe),
                  speed_ticks=int(robot.speed_exceeded), angle_ticks=int(robot.position_exceeded),
                  peak_speed=robot.max_speed, peak_effort=robot.max_effort,
                  clips=int(robot.saturations), cap_ticks=int(robot.effort_at_limit),
                  steps=int(robot.physics_steps), hazards=sorted(robot.contact_names),
                  initial=identity.hexdigest(), **motion.quality())
    result["max_y"] = max(abs(s["y"]) for s in steps)
    result["energy_m"] = report["work_j"]/max(report["actual_distance_m"],.001)
    result["yielded"] = any(k in behavior for k in ("crossing_person","moving_crossing"))
    result["near_person"] = report.get("min_person_center_distance_m")
    result["min_edge"] = report.get("closest_front_clearance_m")
    result["false_latch"] = int(getattr(agent,"yields",0) and case != "pedestrian")
    if env.scene.loss_interval is not None:
        onset=env.scene.loss_interval[0]
        before=next((r for r in steps if r["input_t"]>=onset),None)
        result["before_loss_m"]=before["input_x"]-report["origin_xyz_m"][0] if before else None
    result["gap50"] = motion.nearest
    result["human50"] = motion.person
    result["post_stop"] = park(robot) if detail and case != "edge" and result["strict"] else None
    result["stable"] = result["strict"] and (not result["post_stop"] or result["post_stop"]["stable"])
    if contact is not None:
        result.update(nonfoot_N=contact.peak,nonfoot_Ns=contact.impulse,peak_part=contact.name)
    return result


def cases(start, short=6, long=0, extra=False):
    for s in range(start, start+short):
        for case in protocol.CASES:
            yield ("regular24", case, case, s)
        for case in STRESS_CASES:
            yield ("historical18", case, case, s)
        for layout, case in MIXED_CASES.items():
            yield ("mixed8", layout, case, s)
        for layout in SURFACES:
            yield ("outdoor", layout, "sidewalk", s)
        if extra:
            for layout, case in (("slope_then_edge","edge"),("slope_outage","depth_loss")):
                yield ("outdoor", layout, case, s)
    for s in range(start, start+long):
        for layout in LONG:
            yield ("outdoor", layout, "sidewalk", s)


def stats(rows):
    groups = {}
    for r in rows:
        key = r["suite"]+"/"+r["layout"]
        groups.setdefault(key, []).append(r)
    answer = {}
    for k, group in groups.items():
        good = [r for r in group if r["strict"]]
        obs = dict(n=len(group), strict=len(good), failures=dict(Counter(
            x for r in group for x in r["failed"])), unsafe=sum(not r["safe"] for r in group),
            collisions=sum(r["collision"] for r in group), falls=sum(r["fallen"] for r in group),
            excess=sum(r["speed_ticks"]+r["angle_ticks"] for r in group))
        for field in ("rate95","rp_rate95","slip95","time_s","command_variation","tilt_rms"):
            values=[r[field] for r in good if r[field] is not None]
            obs[field]=round(float(np.mean(values)),5) if values else None
        answer[k]=obs
    return answer


def batch(pool, specs, cfg, directory, trace=False, slip=True):
    log = directory/"traces" if trace else None
    manifest = dict(cases=specs, controller=cfg, base=OLD, hashes=sources())
    write(directory/"protocol.json", manifest)
    records = []
    for row in pool.map(episode, ((s,cfg,log,slip) for s in specs)):
        records.append(row)
        if len(records)%20 == 0 or not row["strict"] or row["layout"] in LONG:
            print(len(records),row["suite"],row["layout"],row["seed"],round(row["time_s"],2),
                  row["failed"],row["strict"],round(row["rate95"],1),flush=True)
    result = stats(records)
    write(directory/"report.json", dict(stats=result, episodes=records))
    print("Completed",len(records),sum(r["strict"] for r in records),flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=6, choices=range(1,7))
    parser.add_argument("--start", type=int, default=25101000)
    parser.add_argument("--short", type=int, default=6)
    parser.add_argument("--long", type=int, default=0)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use a new study name")
    config = json.loads(args.config.read_text()) if args.config else None
    jobs = list(cases(args.start, args.short, args.long, args.extra))
    with ProcessPoolExecutor(args.workers) as pool:
        batch(pool,jobs,config,OUT/args.name,args.trace)
