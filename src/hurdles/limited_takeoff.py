"""Fit a Go1 hurdle ranker with a fixed actuator envelope and physically valid rewards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiment import save_json
from hard_course_search import BAR_LOW, BAR_HIGH
from joint_data import TRAIN_SEED
from large_course_fit import metrics, rank
from stair_preview import clone_environment
from takeoff_learning import TakeoffNet, TakeoffTrials, loss_values, make_cases
from unified_jump import load_model, predict

BASE = Path("runs/unified_jump_20261212")
CONTROLS = Path("runs/servo_selection_20261212/hurdle_selection.json")
engine = None


def initialize():
    global engine
    torch.set_num_threads(1)
    engine = TakeoffTrials()
    engine.env.go1_limits = engine.env.audit_limits = True
    engine.env.servo_profile = json.loads(CONTROLS.read_text())["config"]


def new_panel(split, n):
    partition = {"discover": 14012, "refine": 14014, "train": 14016, "val": 14018, "test": 14020}[split]
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, partition]))
    rows = []
    for i, (case, lag) in enumerate(make_cases("train", n)):
        trial = replace(
            case.trial,
            start_y=float(rng.uniform(-0.115, 0.115)),
            start_yaw=float(rng.uniform(-0.21, 0.21)),
            payload_kg=float(rng.uniform(0.02, 1.05)),
            friction=float(rng.uniform(0.47, 1.14)),
        )
        geometry = replace(case.geometry, height=(0.047, 0.056, 0.064, 0.074, 0.082, 0.091)[i % 6])
        rows.append(
            (
                replace(
                    case,
                    case_id=f"servo-jump-{split}-{i}",
                    trial=trial,
                    geometry=geometry,
                    trigger_offset=float(rng.uniform(-0.026, 0.026)),
                    height_bias=float(rng.uniform(-0.01, 0.01)),
                ),
                lag,
            )
        )
    return rows


def run_group(job):
    case, lag, plans = job
    engine.center = np.asarray(plans[0], dtype=float)
    x = engine.approach(case, lag)
    results = []
    for plan in plans:
        branch = clone_environment(engine.env)
        landed, fell, touched, timeout = engine.finish(branch, plan)
        sim = branch.sim
        violated = bool(sim.rate_excess or sim.angle_excess or sim.peak_effort > 1.00001)
        results.append(
            [
                int(landed and not violated),
                int(fell),
                int(touched),
                int(timeout),
                int(landed),
                int(violated),
            ]
        )
    return x, results


def batch(pool, cases, plans):
    if len({p[0] for p in plans}) != 1:
        raise ValueError("Only plans with the same trigger can share an initial state")
    results = list(pool.map(run_group, [(c, d, plans) for c, d in cases], chunksize=1))
    return np.asarray([r[0] for r in results], np.float32), np.asarray(
        [r[1] for r in results], np.float32
    )


def score(rows):
    return {**metrics(rows[:, :4]), "landed": int(rows[:, 4].sum()), "violations": int(rows[:, 5].sum())}


def candidates(center, rng):
    profiles = []
    for distance in (0.345, 0.377, 0.405, 0.430, 0.455):
        plans = []
        spread = np.array([0.0, 1.6, 1.4, 2.0, 0.14, 0.16, 0.084, 1.45, 0.12, 0.13, 0.18, 0.11])
        for i in range(14):
            p = (
                np.clip(center + rng.normal(size=len(center)) * spread, BAR_LOW, BAR_HIGH)
                if i
                else center.copy()
            )
            p[0] = distance
            p[1:4] = np.rint(p[1:4])
            p[7] = round(p[7])
            plans.append(p.tolist())
        profiles.append(plans)
    return profiles


def train(x, y, vx, vy, plans, out):
    x, y, vx, vy = [torch.as_tensor(v, device="cuda") for v in (x, y[:, :, :4], vx, vy[:, :, :4])]
    normalized = (np.array(plans) - BAR_LOW) / (BAR_HIGH - BAR_LOW) * 2 - 1
    net = TakeoffNet(x.shape[1], normalized).cuda()
    prior = torch.load(BASE / "takeoff_net.pt", map_location="cpu", weights_only=True)
    prior["actions"] = net.actions.cpu().clone()
    net.load_state_dict(prior)
    net.mean.copy_(x.mean(dim=0))
    net.scale.copy_(x.std(dim=0, unbiased=False).clamp_min(0.003))
    opt = torch.optim.AdamW(net.parameters(), lr=0.00065, weight_decay=0.018)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100, eta_min=0.000025)
    best = None
    history = []
    for epoch in range(101):
        if epoch:
            net.train()
            for idx in torch.randperm(len(x), device="cuda").split(48):
                loss, _ = loss_values(net, x[idx], y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.85)
                opt.step()
            scheduler.step()
        tl, _, t = predict(net, x, y)
        vl, _, v = predict(net, vx, vy)
        row = {
            "epoch": epoch,
            "train_loss": tl,
            "validation_loss": vl,
            "train_reward": t["mean_reward"],
            "validation_reward": v["mean_reward"],
            "passed": v["full"],
        }
        history.append(row)
        if epoch % 5 == 0:
            key = (*rank(v), vl)
            if best is None or key < best[0]:
                best = key, epoch
                torch.save(net.state_dict(), out / "takeoff_net.pt")
        if epoch % 25 == 0:
            print(json.dumps(row), flush=True)
    save_json(out / "history.json", history)
    return best[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=14)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(TRAIN_SEED)
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("Check the physical device before starting")
    old = json.loads((BASE / "catalog.json").read_text())["plans"]
    rng = np.random.default_rng(TRAIN_SEED)
    groups = candidates(np.asarray(old[0]), rng)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        discovery = new_panel("discover", 24)
        refinement = new_panel("refine", 36)
        shortlist = []
        for plans in groups:
            _, dev = batch(pool, discovery, plans)
            keep = sorted(range(len(plans)), key=lambda i: rank(score(dev[:, i])))[:4]
            retained = [plans[i] for i in keep]
            _, check = batch(pool, refinement, retained)
            for i, plan in enumerate(retained):
                shortlist.append((score(check[:, i]), plan))
            print(
                json.dumps(
                    {"distance": plans[0][0], "best_strict": int(check[:, :, 0].sum(axis=0).max())}
                ),
                flush=True,
            )
        shortlist.sort(key=lambda pair: rank(pair[0]))
        center = np.asarray(shortlist[0][1])
        plans = [p for _, p in shortlist if p[0] == center[0]]
        while len(plans) < 16:
            variation = rng.normal(size=len(center)) * np.array(
                [0, 1.0, 1.0, 1.0, 0.065, 0.09, 0.04, 0.9, 0.07, 0.06, 0.13, 0.09]
            )
            node = np.clip(center + variation, BAR_LOW, BAR_HIGH)
            node[1:4] = np.rint(node[1:4])
            node[7] = round(node[7])
            plans.append(node.tolist())
        training = new_panel("train", 576)
        valid = new_panel("val", 96)
        save_json(
            out / "catalog.json",
            {
                "seed": TRAIN_SEED,
                "plans": plans,
                "shortlist": shortlist,
                "servo": json.loads(CONTROLS.read_text())["config"],
                "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                "training": [(c.to_json(), lag) for c, lag in training],
                "validation": [(c.to_json(), lag) for c, lag in valid],
            },
        )
        x, y = batch(pool, training, plans)
        vx, vy = batch(pool, valid, plans)
        np.savez_compressed(out / "train_val.npz", x=x, y=y, vx=vx, vy=vy)
        print(
            json.dumps(
                {
                    "event": "collected",
                    "strict_positive": int(y[:, :, 0].sum()),
                    "rollouts": int(y.shape[0] * y.shape[1]),
                }
            ),
            flush=True,
        )
        torch.cuda.set_per_process_memory_fraction(0.065)
        epoch = train(x, y, vx, vy, plans, out)
        net = load_model(plans, out / "takeoff_net.pt", "cpu")
        previous = load_model(old, BASE / "takeoff_net.pt", "cpu")
        fixed = min(range(len(plans)), key=lambda i: rank(score(y[:, i])))

        def evaluate(cases, values=None):
            features, records = batch(pool, cases, plans) if values is None else values
            _, picks, _ = predict(net, torch.from_numpy(features), torch.from_numpy(records[:, :, :4]))
            prior_x, prior_y = batch(pool, cases, old)
            _, prior_picks, _ = predict(
                previous, torch.from_numpy(prior_x), torch.from_numpy(prior_y[:, :, :4])
            )
            index = np.arange(len(cases))
            stats = {
                "old": prior_y[index, prior_picks],
                "net": records[index, picks],
                "fixed": records[:, fixed],
            }
            return {k: score(v) for k, v in stats.items()}, [
                {
                    "case": case.to_json(),
                    "lag": lag,
                    "choice": int(picks[i]),
                    "prior": int(prior_picks[i]),
                    "outcomes": {k: data[i].astype(int).tolist() for k, data in stats.items()},
                }
                for i, (case, lag) in enumerate(cases)
            ]

        validation, _ = evaluate(valid, (vx, vy))
        selected = min(validation, key=lambda k: rank(validation[k]))
        save_json(
            out / "selection.json",
            {"model": selected, "epoch": epoch, "fixed": fixed, "validation": validation},
        )
        test, episodes = evaluate(new_panel("test", 192))
    save_json(
        out / "summary.json",
        {
            "model": selected,
            "epoch": epoch,
            "fixed": fixed,
            "validation": validation,
            "test": test,
            "episodes": episodes,
        },
    )
    print(json.dumps({"event": "complete", "model": selected, "epoch": epoch, "test": test}), flush=True)


if __name__ == "__main__":
    main()
