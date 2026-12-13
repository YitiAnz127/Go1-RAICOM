"""Tune post-clearance damping while preserving the selected takeoff."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from bar_tune import Hop
from experiment import save_json
from hard_course_search import ClearanceHurdle, aggregate, decode_bar, make_panel, rank
from joint_data import TRAIN_SEED
from joint_env import SpeedGuide
from joint_experiment import episode

SOURCE = Path("runs/hard_bar_20261210")
PRIOR = Path("runs/joint_bar_20261209")
LOW = np.array([.06, .0, .0, -.04])
HIGH = np.array([.61, 1.52, .34, .15])
worker = None


class LandingHurdle(ClearanceHurdle):
    landing = None

    def _reference(self, xy, yaw, to_body):
        reference = super()._reference(xy, yaw, to_body)
        if self.landing is not None and self.cross_step is not None:
            reference[0] = min(reference[0], float(self.landing[0]))
            reference[1] *= .3
        return reference

    def _observation(self):
        obs = super()._observation()
        if self.landing is None or self.cross_step is None:
            return obs
        _, gain, damping, crouch = self.landing
        data = self.sim.data
        bend = np.clip(gain*data.xmat[self.trunk, 6] - damping*data.qvel[4], -.28, .28)
        roll = np.clip(.20*data.xmat[self.trunk, 7] + .035*data.qvel[3], -.07, .07)
        phase = np.clip((self.step_count-self.cross_step+1)/3, 0, 1)
        vertical = phase*(crouch + bend*np.array([1, 1, -1, -1]) + roll*np.array([-1, 1, -1, 1]))
        q = self.anchor.copy().reshape(4, 3)
        q[:, 1] += vertical
        q[:, 2] -= 2*vertical
        self.anchor = np.clip(q.ravel(), -2, 2)
        obs[-24:-12] = self.anchor
        return obs


def setup():
    global worker
    torch.set_num_threads(1)
    cfg = json.loads((PRIOR/"config.json").read_text())
    with np.load(PRIOR/"speed_guide.npz") as f:
        speed = SpeedGuide(f)
    selected = json.loads((SOURCE/"summary.json").read_text())["fixed_parameters"]
    plan = decode_bar(selected)
    worker = LandingHurdle(task="bar", bank=(), speed_guide=speed, hop=Hop(**cfg["hop_parameters"]))
    worker.hop, worker.plan, worker.margin_gain = plan.hop, plan, selected[-1]


def execute(payload):
    case, lag, candidates = payload
    worker.lag = lag
    scores = []
    for values in candidates:
        worker.landing = values
        r = episode(worker, case, None)
        scores.append([r["score"], int(r["fallen"]), int(r["bar_contacts"] > 0),
                       int(r["timeout"]), int(r["off_course"]), 0])
    return np.array(scores)


def batch(pool, cases, candidates):
    return np.array(list(pool.map(execute, ((case,lag,candidates) for case,lag in cases))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be in [1, 16]")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = np.random.default_rng(TRAIN_SEED)
    center = np.array([.24, .62, .11, .027])
    span = (HIGH-LOW)*.27
    train = make_panel("bar", "landing_train", 8)
    validation = make_panel("bar", "landing_validation", 7)
    test = make_panel("bar", "landing_test", 16)
    archive, history = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        baseline = batch(pool, train, [None])[:, 0]
        for iteration in range(3):
            plans = [center, *np.clip(rng.normal(center,span,(13,4)), LOW, HIGH)]
            data = batch(pool, train, plans)
            order = sorted(range(len(plans)),key=lambda i:rank(data[:, i], "bar"))
            selected = np.array([plans[i] for i in order[:4]])
            center = selected.mean(axis=0)
            span = np.maximum(.6*span+.4*selected.std(axis=0),.08*(HIGH-LOW))
            archive.extend(plans[i].copy() for i in order[:2])
            row = {"generation": iteration+1, "baseline": aggregate(baseline,"bar"),
                   "best": aggregate(data[:,order[0]],"bar")}
            history.append(row)
            print(json.dumps(row),flush=True)
        options = [None, *archive]
        validation_rows = batch(pool, validation, options)
        best = min(range(1,len(options)),key=lambda i:rank(validation_rows[:, i],"bar"))
        accepted = rank(validation_rows[:,best],"bar") < rank(validation_rows[:,0],"bar")
        data = batch(pool,test,[None,options[best]])
    metrics = {k:aggregate(data[:,i],"bar") for i,k in enumerate(("fixed","damped"))}
    validation_metrics = {k:aggregate(validation_rows[:,i],"bar") for i,k in ((0,"fixed"),(best,"damped"))}
    save_json(args.output/"summary.json", {
        "seed": TRAIN_SEED, "plan": options[best].tolist(), "accepted_on_validation": accepted,
        "parameters": ["forward_cap_mps","pitch_feedback","pitch_rate_damping","crouch"],
        "train": [{"case":case.to_json(),"delay":lag} for case,lag in train],
        "history": history, "validation":validation_metrics, "test":metrics,
        "episodes":[{"case":case.to_json(),"delay":lag,"fixed":scores[0].tolist(),"damped":scores[1].tolist()}
                    for (case,lag),scores in zip(test,data)],
    })
    print(json.dumps({"accepted_on_validation":accepted,"validation":validation_metrics,"test":metrics}),flush=True)


if __name__ == "__main__":
    main()
