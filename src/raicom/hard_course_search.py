"""Optimize full clears of hard stairs and hurdles on fixed paired catalogs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from bar_phase_train import PhaseBarEnv, PhasePlan
from bar_schedule_train import fit_arrays, rank_features
from bar_tune import Hop
from course_scene import CourseTrial, SceneGeometry
from experiment import save_json
from joint_benchmark import DelayedEnv
from joint_data import JointCase, TRAIN_SEED
from joint_env import COMMAND_LIMIT, SpeedGuide
from joint_experiment import episode

ROOT = Path("runs")
STAIRS = ROOT / "joint_stairs_20261209"
BAR = ROOT / "bar_high_phase_20261209"
CENTER_X = 1.05
STAIR_LOW = np.array([.265, .24, -.41, -.16, 0., 0., 0.])
STAIR_HIGH = np.array([.77, .67, .41, .16, .43, .47, 1.])
STAIR_CENTER = np.array([.49, .43, 0., 0., .16, .18, 1.])
BAR_LOW = np.array([.29, 2, 4, 5, .67, -1.36, -.20, 0, .20, .06, .15, 0.])
BAR_HIGH = np.array([.54, 7, 10, 12, 1.25, -.87, .17, 5, .72, .47, 1.15, .35])


class StaggeredStairs(DelayedEnv):
    parameters = None

    def _reference(self, xy, yaw, to_body):
        base = super()._reference(xy, yaw, to_body)
        if self.parameters is None or self.path_index or xy[0] < self.layout.entry_x + .045 or xy[0] > .997:
            return base
        _, _, tilt, lateral, _, _, _ = self.parameters
        intensity = np.clip((xy[0]-self.layout.entry_x-.045)/.12, 0, 1)
        intensity *= np.clip((.997-xy[0])/.143, 0, 1)
        sign = self.trial.side
        body = to_body @ np.array([.46, np.clip(1.75*(sign*lateral*intensity-xy[1]), -.24, .24)])
        return np.array([*body, np.clip(2.45*(sign*tilt*intensity-yaw), -.79, .79)], dtype=np.float32)

    def _stair_command(self, command, xy, yaw):
        command = super()._stair_command(command, xy, yaw)
        if self.parameters is None or self.path_index or not self.layout.entry_x - .15 < xy[0] < 1.07:
            return command
        speed, lag_speed, _, _, _, _, _ = self.parameters
        feet = self.sim.data.geom_xpos[self.sim.feet_ids, :2]
        levels = self._surface_height(feet)
        lag = np.clip((levels[:2].max()-levels[2:].min())/self.layout.riser-0.9, 0, 1)
        if abs(yaw) < .65:
            forward = ((1-lag)*speed+lag*lag_speed)*np.clip((1.045-xy[0])/.17, .18, 1.)
            command[0] = forward
        return np.clip(command, -COMMAND_LIMIT, COMMAND_LIMIT)

    def _stair_anchor(self, action, feet, to_body):
        nominal = super()._stair_anchor(action, feet, to_body)
        x = self.sim.data.qpos[0]
        if self.parameters is None or self.path_index or not self.layout.entry_x-.035 < x < 1.035:
            return nominal
        _, _, _, _, lift, posture, _ = self.parameters
        levels = self._surface_height(feet)
        lag = np.clip((levels[:2].max()-levels[2:].min())/self.layout.riser-.9, 0, 1)
        scale = float(self.sim.spec["control"]["action_scale"])
        pose = (self.sim.default_pose + scale*nominal).reshape(4, 3)
        true_pose = self.sim.data.qpos[7:].reshape(4, 3)
        forward = self._toe_forward(pose) - self._toe_forward(true_pose)
        swing = np.clip((forward-.005)/.044, 0, 1)
        lean = max(0, float(self.sim.data.xmat[self.trunk, 6])-.19)
        vertical = posture*lean*np.array([1, 1, -.65, -.65])*(1-swing)
        vertical[2:] += lag*lift*swing[2:]
        pose[:, 1] += .4*vertical
        pose[:, 2] -= vertical
        return (pose.ravel() - self.sim.default_pose)/scale


class ClearanceHurdle(PhaseBarEnv):
    margin_gain = 0.0

    def _observation(self):
        obs = super()._observation()
        if self.hop_start is None or self.margin_gain == 0:
            return obs
        tick = self.step_count-self.hop_start
        if tick < self.hop.crouch_ticks or tick >= self.hop.crouch_ticks+self.hop.push_ticks+self.hop.tuck_ticks:
            return obs
        feet = self.sim.data.geom_xpos[self.sim.feet_ids[:2]]
        room = self.layout.bar_x-feet[:, 0]
        forward = np.clip((.158-room)/.108, 0, 1)*(room > -.026)
        short = np.clip((self.layout.bar_height+.043-feet[:, 2])/.055, 0, 1)
        reduction = self.margin_gain*forward*short
        pose = self.anchor.copy().reshape(4, 3)
        pose[:2, 1] += reduction
        pose[:2, 2] -= 2*reduction
        self.anchor = np.clip(pose.ravel(), -2, 2)
        obs[-24:-12] = self.anchor
        return obs


def make_panel(task, split, repeats):
    seed = {
        "coarse": 1113, "refine": 1117, "labels": 1123, "validation": 1131, "test": 1143,
        "landing_train": 1213, "landing_validation": 1229, "landing_test": 1249,
    }[split]
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, seed, int(task == "bar")]))
    heights = (.058, .067, .077, .084) if task == "bar" else (.059, .072, .081, .088)
    cases = []
    for level, height in enumerate(heights):
        for i in range(repeats):
            initial = float(rng.uniform(-.19, .19))
            kind = "stairs" if task == "stairs" else ("bar_start", "bar_finish")[i % 2]
            side = (-1, 1)[(i//2) % 2]
            trial = CourseTrial(kind, level, side, float(rng.uniform(.5, 1.12)), float(rng.uniform(.03, .92)),
                                float(rng.uniform(-.115, .115)), initial)
            distance = float(rng.uniform(.72, .81) if kind == "bar_start" else rng.uniform(.9, 1.01))
            geometry = SceneGeometry(height, (.54, .60)[i % 2], (.125, .139)[i % 2],
                                     task == "stairs", distance if task == "bar" else 0.)
            # Canonicalize the rail positions to keep MuJoCo scene caches bounded.
            if task == "bar":
                geometry = replace(geometry, bar_x=round(distance / .02)*.02)
            cases.append((JointCase(f"{task}-{split}-{level}-{i}", level, trial, geometry,
                                    height_bias=float(rng.uniform(-.009, .009)), height_noise=.005,
                                    trigger_offset=float(rng.uniform(-.026, .026)) if task == "bar" else 0.),
                          (i//2) % 2))
    return cases


def encode_plan(plan):
    return np.array([*asdict(plan.hop).values(), plan.front_lead, plan.front_bend,
                     plan.rear_bend, plan.landing_feedback, 0.])


def decode_bar(values):
    return PhasePlan(Hop.from_data(values[:7]), int(round(values[7])), *map(float, values[8:11]))


def bounds(task):
    return (BAR_LOW, BAR_HIGH) if task == "bar" else (STAIR_LOW, STAIR_HIGH)


env = None
prior = None
base_plan = None


def setup(task):
    global env, prior, base_plan
    torch.set_num_threads(1)
    pretrained = ROOT / f"joint_{task}_20261209"
    config = json.loads((pretrained/"config.json").read_text())
    with np.load(pretrained/"speed_guide.npz") as source:
        guide = SpeedGuide(source)
    params = dict(task=task, bank=(), speed_guide=guide, hop=Hop(**config["hop_parameters"]))
    if task == "bar":
        base_plan = PhasePlan.from_json(json.loads((BAR/"selected_fixed_plan.json").read_text()))
        env = ClearanceHurdle(**params)
    else:
        env = StaggeredStairs(**params)
        prior = PPO.load(STAIRS/"weight_mix_25.zip", device="cpu")


def rollout(payload):
    case, lag, candidates = payload
    env.lag = lag
    rows = []
    for values in candidates:
        if case.trial.kind == "stairs":
            env.parameters = values
            model = prior if values is None or values[6] >= .5 else None
        else:
            plan = base_plan if values is None else decode_bar(values)
            env.plan = plan
            env.hop = plan.hop
            env.margin_gain = 0.0 if values is None else float(values[-1])
            model = None
        row = episode(env, case, model)
        rows.append((
            row["score"], int(row["fallen"]), int(row["bar_contacts"] > 0),
            int(row["timeout"]), int(row["off_course"]), row["stairs_top_feet"],
        ))
    return np.array(rows, dtype=np.int16)


def batch(pool, cases, candidates):
    return np.array(list(pool.map(rollout, ((case, lag, candidates) for case, lag in cases))))


def rank(outcomes, task):
    target = 10 if task == "bar" else 30
    return (-int((outcomes[:, 0] == target).sum()), -int(outcomes[:, 0].sum()),
            int(outcomes[:, 1].sum()), int(outcomes[:, 2].sum()), -int(outcomes[:, 5].sum()))


def aggregate(data, task):
    return {
        "n": len(data), "full": int((data[:, 0] == (30 if task == "stairs" else 10)).sum()),
        "partial": int((data[:, 0] == 20).sum()), "falls": int(data[:, 1].sum()),
        "collisions": int(data[:, 2].sum()), "timeouts": int(data[:, 3].sum()),
        "off_course": int(data[:, 4].sum()), "top_feet": int(data[:, 5].sum()),
    }


def feature(case, candidate):
    low, high = bounds("stairs" if case.trial.kind == "stairs" else "bar")
    values = (2*(np.asarray(candidate)-low)/(high-low)-1.0) if candidate is not None else np.zeros(len(low))
    g = case.geometry
    return np.asarray([
        (g.height-.072)*25, (g.outer-.56)*8,
        (g.bar_x-.85)*5 if case.trial.kind != "stairs" else 0,
        case.trial.start_y*8, case.trial.start_yaw*5, float(case.trial.side),
        float(candidate is None), *values,
    ], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("stairs", "bar"), required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be in [1, 16]")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    task = args.task
    low, high = bounds(task)
    if task == "stairs":
        center = STAIR_CENTER
    else:
        base = PhasePlan.from_json(json.loads((BAR/"selected_fixed_plan.json").read_text()))
        center = encode_plan(base)
    rng = np.random.default_rng(TRAIN_SEED)
    spread = (high-low)*.24
    coarse = make_panel(task, "coarse", 3)
    refine = make_panel(task, "refine", 5)
    history, archive = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=(task,)) as pool:
        elites = [center.copy()]
        observed = {}
        for generation in range(4):
            candidate = [None, *elites[:3], *np.clip(rng.normal(center, spread, (16, len(center))), low, high)]
            pending = {None if p is None else tuple(p): p for p in candidate}
            pending = {key: p for key, p in pending.items() if key not in observed}
            measured = batch(pool, coarse, list(pending.values()))
            observed.update({key: measured[:, i] for i, key in enumerate(pending)})
            data = np.stack([observed[None if p is None else tuple(p)] for p in candidate], axis=1)
            leaders = sorted(range(1, len(candidate)), key=lambda idx: rank(data[:, idx], task))
            elites = [candidate[idx] for idx in leaders[:4]]
            archive.extend(elites[:2])
            center = np.mean(elites, axis=0)
            spread = np.maximum(.65*spread + .35*np.std(elites, axis=0), (high-low)*.055)
            row = {"generation": generation+1, "baseline": aggregate(data[:, 0], task),
                   "winner": aggregate(data[:, leaders[0]], task)}
            history.append(row)
            print(json.dumps(row), flush=True)
        unique = [None]
        for node in archive:
            if not any(p is not None and np.array_equal(p, node) for p in unique):
                unique.append(node)
        details = batch(pool, refine, unique)
        kept = sorted(range(1, len(unique)), key=lambda i: rank(details[:, i], task))[:4]
        plans = [None, *(unique[i] for i in kept)]
        print(json.dumps({"event": "refine", "retained": len(plans)-1,
                          "comparison": [aggregate(details[:, i], task) for i in (0, *kept)]}), flush=True)
        catalog = make_panel(task, "labels", 7)
        labels = batch(pool, catalog, plans)
        x = np.array([feature(case, plan) for case, _ in catalog for plan in plans])
        flat = labels.reshape(-1, 6)
        y = np.column_stack((flat[:, 0] == (30 if task == "stairs" else 10), flat[:, 2], flat[:, 1])).astype(np.float32)
        model = fit_arrays(x, y, args.output/"selector")
        np.save(args.output/"labels.npy", labels)
        save_json(args.output/"catalog.json", {
            "seed": TRAIN_SEED, "cases": [{"case": c.to_json(), "delay": d} for c, d in catalog],
            "plans": [None if p is None else p.tolist() for p in plans],
            "search": history,
        })

        def evaluate(cases, fixed):
            requests, choices = [], []
            for case, lag in cases:
                idx = rank_features(model, torch.from_numpy(np.array([feature(case, p) for p in plans])))
                choices.append(idx)
                requests.append((case, lag, [None, plans[fixed], plans[idx]]))
            data = np.array(list(pool.map(rollout, requests)))
            names = ("previous", "fixed", "selector")
            return {
                "metrics": {name: aggregate(data[:, i], task) for i, name in enumerate(names)},
                "episodes": [
                    {"case": case.to_json(), "delay": delay, "selection": chosen,
                     **{name: scores[i].tolist() for i, name in enumerate(names)}}
                    for (case, delay), chosen, scores in zip(cases, choices, data)
                ],
            }, data

        validation_cases = make_panel(task, "validation", 5)
        fixed_choices = batch(pool, validation_cases, plans)
        fixed = min(range(1, len(plans)), key=lambda i: rank(fixed_choices[:, i], task))
        validation, val_data = evaluate(validation_cases, fixed)
        options = ("previous", "fixed", "selector")
        chosen = min(range(len(options)), key=lambda i: rank(val_data[:, i], task))
        test, _ = evaluate(make_panel(task, "test", 12), fixed)
        save_json(args.output/"summary.json", {
            "task": task, "training_seed": TRAIN_SEED, "fixed_index": fixed, "chosen": options[chosen],
            "validation": validation, "test": test,
            "fixed_parameters": plans[fixed].tolist(),
        })
        print(json.dumps({"selected": options[chosen], "validation": validation["metrics"],
                          "new_test": test["metrics"]}), flush=True)


if __name__ == "__main__":
    main()
