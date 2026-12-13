"""Learn asymmetric hop selection on high hurdles from approach-state labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch

from bar_schedule_train import (
    OUTPUTS, TRAIN_RUN, fit_arrays, make_plans, model_factory, rank_features,
    rank_predictions, state_features,
)
from bar_tune import Hop
from course_scene import CourseTrial, SceneGeometry
from experiment import save_json
from joint_benchmark import DelayedEnv
from joint_data import JointCase, TRAIN_SEED
from joint_env import SpeedGuide
from joint_experiment import episode

PREVIOUS = Path("runs/bar_schedule_fit_20261209")
PROBE_GAP = 0.596
worker = None


@dataclass(frozen=True)
class PhasePlan:
    hop: Hop
    front_lead: int = 0
    front_bend: float = 0.0
    rear_bend: float = 0.0
    landing_feedback: float = 0.0

    @classmethod
    def from_json(cls, row):
        return cls(Hop(**row["hop"]), row["front_lead"], row["front_bend"], row["rear_bend"],
                   row["landing_feedback"])


class PhaseBarEnv(DelayedEnv):
    plan = None

    def _observation(self):
        obs = super()._observation()
        if self.plan is None or self.hop_start is None:
            return obs
        tick = self.step_count - self.hop_start
        push_end = self.hop.crouch_ticks + self.hop.push_ticks
        tuck_end = push_end + self.hop.tuck_ticks
        begin = push_end - self.plan.front_lead
        pose = self.anchor.copy().reshape(4, 3)
        # The rear pair remains in the original push phase while the front
        # pair retracts before its lower legs reach the rail.
        if begin <= tick < push_end:
            front = self.plan.front_bend * min(1.0, (tick - begin + 1) / 3.0)
        elif push_end <= tick < tuck_end:
            front = 0.32 * self.plan.front_bend
        else:
            front = 0.0
        rear = self.plan.rear_bend if push_end + 2 <= tick < tuck_end + 1 else 0.0
        if tuck_end <= tick < tuck_end + 21:
            data = self.sim.data
            lean = float(data.xmat[self.trunk, 6] - 0.075*data.qvel[4])
            corrective = np.clip(lean*self.plan.landing_feedback, -0.30, 0.30)
            front += corrective
            rear -= corrective
        for rows, amount in ((slice(0, 2), front), (slice(2, 4), rear)):
            pose[rows, 1] += amount
            pose[rows, 2] -= 2.0 * amount
        self.anchor = np.clip(pose.ravel(), -2.0, 2.0)
        obs[-24:-12] = self.anchor
        return obs


def init_worker():
    global worker
    with np.load(TRAIN_RUN / "speed_guide.npz") as data:
        speed = SpeedGuide(data)
    worker = PhaseBarEnv(task="bar", bank=(), speed_guide=speed, hop=None)


def probe(case, lag, base):
    worker.lag = lag
    worker.hop = base.hop
    worker.plan = base
    obs, _ = worker.reset(seed=TRAIN_SEED, options={"case": case})
    while worker.layout.bar_x - worker.sim.data.qpos[0] > PROBE_GAP:
        obs, _, end, timeout, _ = worker.step(obs[-24:-12])
        if end or timeout:
            break
    data = worker.sim.data
    feet = data.geom_xpos[worker.sim.feet_ids]
    _, rotation, yaw, _ = worker._kinematics()
    return np.array([
        *data.qvel[:3], rotation[2, 0] * 4, yaw * 3,
        *((worker.layout.bar_x - feet[:, 0] - PROBE_GAP) * 4),
        *((feet[:, 2] - 0.023) * 12),
    ], dtype=np.float32)


def features(case, plan, motion=None):
    static = np.concatenate((
        state_features(case, plan.hop),
        [plan.front_lead / 5.0, plan.front_bend, plan.rear_bend, plan.landing_feedback],
    )).astype(np.float32)
    return np.concatenate((static, motion)) if motion is not None else static


def plans_for_training():
    rng = np.random.default_rng(TRAIN_SEED)
    old = make_plans()
    plans = [PhasePlan(replace(hop, trigger_m=min(hop.trigger_m, 0.527))) for hop in old[:8]]
    for i in range(24):
        hop = old[i % 14]
        earlier = float(rng.choice((0.0, 0.025, 0.045, 0.065, 0.085)))
        hop = replace(hop, trigger_m=min(0.527, hop.trigger_m + earlier))
        plans.append(PhasePlan(hop, int(rng.choice((1, 2, 3, 4, 5))),
                               float(rng.choice((0.34, 0.46, 0.58, 0.70))),
                               float(rng.choice((0.08, 0.18, 0.30))),
                               float(rng.choice((0.0, 0.30, 0.62)))))
    return plans


def make_cases(split):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, {"train": 803, "validation": 807, "test": 809}[split]]))
    heights = {
        "train": (0.049, 0.056, 0.063, 0.070, 0.078, 0.086),
        "validation": (0.053, 0.064, 0.075, 0.081),
        "test": (0.055, 0.065, 0.073, 0.082),
    }[split]
    repeats = {"train": 22, "validation": 4, "test": 12}[split]
    result = []
    for level, height in enumerate(heights):
        for index in range(repeats):
            sign = (-1, 1)[index % 2]
            kind = ("bar_start", "bar_finish")[index % 2]
            distance = float(rng.choice((0.70, 0.75, 0.80)) if sign < 0 else rng.choice((0.88, 0.93, 1.02)))
            trial = CourseTrial(kind, level, sign, float(rng.uniform(0.46, 1.11)), float(rng.uniform(0, 0.90)),
                                float(rng.uniform(-0.13, 0.13)), float(rng.uniform(-0.23, 0.23)))
            case = JointCase(f"phase-{split}-{level}-{index:02d}", 2, trial,
                             SceneGeometry(height, 0, 0, False, distance),
                             height_bias=float(rng.uniform(-0.009, 0.009)), height_noise=0.006,
                             trigger_offset=float(rng.uniform(-0.035, 0.035)))
            result.append((case, (index // 2) % 2))
    return result


def label_rollouts(item):
    case, lag, plans = item
    measurement = probe(case, lag, plans[0])
    result = []
    for plan in plans:
        worker.hop = plan.hop
        worker.plan = plan
        out = episode(worker, case, None)
        result.append([int(out["bar_landed"]), int(out["bar_contacts"] > 0), int(out["fallen"])])
    return measurement, np.array(result, dtype=np.float32)


def label(cases, plans, workers):
    dynamics, labels = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for count, (moment, outcomes) in enumerate(pool.map(
            label_rollouts, [(case, lag, plans) for case, lag in cases]
        ), start=1):
            dynamics.append(moment)
            labels.append(outcomes)
            if count % 16 == 0 or count == len(cases):
                current = np.array(labels)[:, :, 0]
                print(json.dumps({"event": "phase_training_labels", "cases": count,
                                  "rollouts": count * len(plans), "stable": int(current.sum()),
                                  "cases_with_stable_plan": int((current.max(axis=1) > 0).sum())}), flush=True)
    return np.asarray(dynamics), np.asarray(labels)


def measure_dynamics(item):
    case, lag, base = item
    return probe(case, lag, base)


def evaluate(cases, plans, best_fixed, static, moving, workers, split):
    catalog = json.loads((PREVIOUS / "catalog.json").read_text(encoding="utf-8"))
    old_plans = [Hop(**row) for row in catalog["plans"]]
    old_predictor = model_factory(12)
    old_predictor.load_state_dict(torch.load(PREVIOUS / "schedule_ranker.pt", map_location="cpu", weights_only=True))
    old_predictor.eval()
    methods = ("old_adaptive", "new_fixed", "new_static", "new_phase")
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        dynamics = list(pool.map(measure_dynamics, [(case, lag, plans[0]) for case, lag in cases]))
        requested = []
        for (case, lag), state in zip(cases, dynamics):
            a = rank_features(static, torch.from_numpy(np.array([features(case, p) for p in plans])))
            b = rank_features(moving, torch.from_numpy(np.array([features(case, p, state) for p in plans])))
            prior = old_plans[rank_predictions(old_predictor, case, old_plans)]
            requested.append((case, lag, [PhasePlan(prior), plans[best_fixed], plans[a], plans[b]]))
        for (case, lag, selected), (_, result) in zip(requested, pool.map(label_rollouts, requested)):
            rows.append({
                "case": case.to_json(), "lag": lag,
                **{name: {**dict(zip(OUTPUTS, map(int, values))), "plan": asdict(plan)}
                   for name, values, plan in zip(methods, result, selected)},
            })
    metrics = {key: {field: sum(row[key][field] for row in rows) for field in OUTPUTS} for key in methods}
    print(json.dumps({"event": split, "cases": len(rows), "metrics": metrics}), flush=True)
    return {"metrics": metrics, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be 1–16")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    plans = plans_for_training()
    cases = make_cases("train")
    dynamics, labels = label(cases, plans, args.workers)
    np.save(args.output / "outcomes.npy", labels)
    np.save(args.output / "approach_states.npy", dynamics)
    save_json(args.output / "catalog.json", {
        "training_seed": TRAIN_SEED, "cases": [{"case": c.to_json(), "lag": d} for c, d in cases],
        "plans": [asdict(plan) for plan in plans], "outcomes": list(OUTPUTS), "probe_gap_m": PROBE_GAP,
    })
    y = labels.reshape(-1, 3)
    x = np.array([features(case, plan) for case, _ in cases for plan in plans])
    z = np.array([features(case, plan, state) for (case, _), state in zip(cases, dynamics) for plan in plans])
    static = fit_arrays(x, y, args.output / "static")
    moving = fit_arrays(z, y, args.output / "approach")
    fixed = min(range(len(plans)), key=lambda i: (
        -int(labels[:, i, 0].sum()), int(labels[:, i, 2].sum()), int(labels[:, i, 1].sum())
    ))
    test = {}
    for split in ("validation", "test"):
        test[split] = evaluate(make_cases(split), plans, fixed, static, moving, args.workers, split)
    save_json(args.output / "summary.json", {
        "training_seed": TRAIN_SEED, "training_scenes": len(cases), "training_rollouts": int(labels.shape[0]*labels.shape[1]),
        "stable_labels": int(labels[:, :, 0].sum()), "fixed_index": fixed, **test,
    })


if __name__ == "__main__":
    main()
