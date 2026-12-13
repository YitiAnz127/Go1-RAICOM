"""Fine-tune the validated Go1 takeoff ranker and replay its selected plan physically."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiment import save_json
from hard_course_search import BAR_HIGH, BAR_LOW
from joint_data import TRAIN_SEED
from large_course_fit import UTILITY, metrics, rank
from takeoff_learning import TakeoffNet, TakeoffTrials, loss_values, make_cases

BASE = Path("runs/takeoff_expanded_20261210")
engine = None


def load_model(plans, path, device):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    normalized = (np.array(plans) - BAR_LOW) / (BAR_HIGH - BAR_LOW) * 2 - 1
    model = TakeoffNet(weights["mean"].numel(), normalized)
    model.load_state_dict(weights)
    return model.to(device).eval()


def init_worker():
    global engine
    torch.set_num_threads(1)
    engine = TakeoffTrials()
    engine.env.go1_limits = True


def calibration(item):
    case, lag, plans = item
    return engine.simulate(case, lag, plans)


def replay(item):
    case, lag, actions = item
    actual = {}
    for name, plan in actions.items():
        engine.approach(case, lag)
        flags = engine.finish(engine.env, plan)
        actual[name] = {"events": list(map(int, flags)), "angle_clips": engine.env.sim.limit_clips}
    return {"case": case.to_json(), "lag": lag, "models": actual}


def collect(pool, plans, name, n):
    partition = {"train": 6211, "val": 6221, "test": 6231}[name]
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, partition]))
    cases = []
    for i, (case, lag) in enumerate(make_cases("train", n)):
        trial = replace(
            case.trial,
            friction=float(rng.uniform(0.43, 1.14)),
            payload_kg=float(rng.uniform(0.08, 1.16)),
            start_y=float(rng.uniform(-0.145, 0.145)),
            start_yaw=float(rng.uniform(-0.225, 0.225)),
        )
        geometry = replace(case.geometry, height=(0.047, 0.056, 0.064, 0.074, 0.082, 0.091)[i % 6])
        cases.append(
            (
                replace(
                    case,
                    case_id=f"cal-{name}-{i}",
                    trial=trial,
                    geometry=geometry,
                    trigger_offset=float(rng.uniform(-0.03, 0.03)),
                    height_bias=float(rng.uniform(-0.01, 0.01)),
                ),
                lag,
            )
        )
    results = list(pool.map(calibration, [(case, lag, plans) for case, lag in cases], chunksize=2))
    return (
        cases,
        np.asarray([r[0] for r in results], np.float32),
        np.asarray([r[1] for r in results], np.float32),
    )


@torch.no_grad()
def predict(net, x, y):
    net.eval()
    loss, prob = loss_values(net, x, y)
    pick = prob.argmax(dim=1).cpu().numpy()
    return float(loss), pick, metrics(y.cpu().numpy()[np.arange(len(x)), pick])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(TRAIN_SEED)
    plans = json.loads((BASE / "catalog.json").read_text())["plans"]
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("Expected physical card UUID")
    with ProcessPoolExecutor(max_workers=10, initializer=init_worker) as pool:
        train, tx, ty = collect(pool, plans, "train", 384)
        val, vx, vy = collect(pool, plans, "val", 96)
        print(json.dumps({"event": "scenes", "training": len(tx), "validation": len(vx)}), flush=True)
        with np.load(BASE / "train.npz") as previous:
            x = np.concatenate((tx, previous["x"]))
            y = np.concatenate((ty, previous["y"]))
        np.savez_compressed(out / "additional.npz", x=tx, y=ty, vx=vx, vy=vy)
        save_json(
            out / "catalog.json",
            {
                "plans": plans,
                "train": [(c.to_json(), l) for c, l in train],
                "validation": [(c.to_json(), l) for c, l in val],
                "prior": str(BASE),
            },
        )
        torch.cuda.set_per_process_memory_fraction(0.065)
        net = load_model(plans, BASE / "takeoff_net.pt", "cuda:0")
        prior = load_model(plans, BASE / "takeoff_net.pt", "cuda:0")
        x, y, vx, vy = [torch.as_tensor(a, device="cuda") for a in (x, y, vx, vy)]
        opt = torch.optim.AdamW(net.parameters(), lr=0.00022, weight_decay=0.025)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100, eta_min=1e-5)
        best = None
        history = []
        for epoch in range(101):
            if epoch:
                net.train()
                for ix in torch.randperm(len(x), device="cuda").split(96):
                    loss, _ = loss_values(net, x[ix], y[ix])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.75)
                    opt.step()
                sched.step()
            tl, _, tr = predict(net, x, y)
            vl, _, va = predict(net, vx, vy)
            row = {
                "epoch": epoch,
                "train_loss": tl,
                "val_loss": vl,
                "train_reward": tr["mean_reward"],
                "val_reward": va["mean_reward"],
                "full": va["full"],
            }
            history.append(row)
            if epoch % 5 == 0:
                score = (*rank(va), vl)
                if best is None or score < best[0]:
                    best = (score, epoch)
                    torch.save(net.state_dict(), out / "takeoff_net.pt")
            if epoch % 20 == 0:
                print(json.dumps(row), flush=True)
        save_json(out / "history.json", history)
        save_json(out / "selection.json", {"epoch": best[1], "gpu": os.environ["CUDA_VISIBLE_DEVICES"]})
        chosen = load_model(plans, out / "takeoff_net.pt", "cuda:0")
        test, xs, ys = collect(pool, plans, "test", 192)
        xs, ys = [torch.as_tensor(a, device="cuda") for a in (xs, ys)]
        actions = {}
        measures = {}
        for name, m in (("prior", prior), ("candidate", chosen)):
            _, actions[name], measures[name] = predict(m, xs, ys)
        requests = [
            (c, l, {k: plans[idx[i]] for k, idx in actions.items()}) for i, (c, l) in enumerate(test)
        ]
        episodes = list(pool.map(replay, requests, chunksize=2))
        for i, row in enumerate(episodes):
            for key in actions:
                assert row["models"][key]["events"] == ys[i, actions[key][i]].int().tolist()
    report = {
        "chosen_epoch": best[1],
        "device": os.environ["CUDA_VISIBLE_DEVICES"],
        "seed": TRAIN_SEED,
        "train_scenes": len(x),
        "train_rollouts": len(x) * len(plans),
        "test": measures,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "episodes": episodes,
    }
    save_json(out / "summary.json", report)
    print(json.dumps({"event": "complete", "epoch": best[1], "metrics": measures}), flush=True)


if __name__ == "__main__":
    main()
