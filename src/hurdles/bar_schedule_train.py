"""Train a terrain-conditioned hop schedule selector from simulated outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from bar_tune import Hop, HIGH, LOW
from course_scene import BAR_HEIGHTS, CourseTrial, SceneGeometry
from experiment import save_json
from joint_benchmark import DelayedEnv
from joint_data import JointCase, TRAIN_SEED, new_cases, training_cases
from joint_env import SpeedGuide
from joint_experiment import episode

TRAIN_RUN = Path("runs/joint_bar_20261209")
PARAM_RUNS = ("bar_landing_20261209", "bar_fall_penalty_20261209", "bar_hop_20261209")
OUTPUTS = ("stable", "collision", "fall")
worker_env = None


def make_plans():
    rng = np.random.default_rng(TRAIN_SEED)
    base = [Hop(**json.loads((Path("runs") / run / "summary.json").read_text())["parameters"]) for run in PARAM_RUNS]
    plans = list(base)
    spread = np.array([0.060, 1.2, 1.45, 1.25, 0.13, 0.15, 0.09])
    while len(plans) < 24:
        center = np.array(tuple(asdict(base[len(plans) % len(base)]).values()))
        values = np.clip(rng.normal(center, spread), LOW, HIGH)
        plan = Hop.from_data(values)
        if plan not in plans:
            plans.append(plan)
    return plans


def state_features(case, plan):
    height = case.geometry.height if case.geometry else BAR_HEIGHTS[case.trial.level]
    distance = (case.geometry.bar_x if case.geometry else
                0.75 if case.trial.kind == "bar_start" else 0.94)
    trace = np.array(tuple(asdict(plan).values()))
    return np.array([
        (height + case.height_bias - 0.043) / 0.031,
        (distance - 0.84) / 0.18,
        case.trial.start_y / 0.15,
        case.trial.start_yaw / 0.24,
        float(case.trial.kind == "bar_finish"),
        *((trace - (LOW + HIGH) / 2) / ((HIGH - LOW) / 2)),
    ], dtype=np.float32)


def setup_worker():
    global worker_env
    with np.load(TRAIN_RUN / "speed_guide.npz") as values:
        speed = SpeedGuide(values)
    worker_env = DelayedEnv(task="bar", bank=(), speed_guide=speed, hop=None)


def simulate_case(data):
    case, plans, lag = data
    worker_env.lag = lag
    outputs = []
    for plan in plans:
        worker_env.hop = plan
        record = episode(worker_env, case, None)
        outputs.append([
            int(record["bar_landed"]), int(record["bar_contacts"] > 0), int(record["fallen"]),
        ])
    return np.array(outputs, dtype=np.float32)


def sample_training_cases():
    bank = training_cases("bar")
    rng = np.random.default_rng(TRAIN_SEED)
    chosen = []
    for stage in range(3):
        for kind in ("bar_start", "bar_finish"):
            cohort = [case for case in bank if case.stage == stage and case.trial.kind == kind]
            chosen.extend(cohort[i] for i in rng.permutation(len(cohort))[:24])
    return chosen


def label_cases(cases, plans, workers, label):
    inputs = [(case, plans, i % 2) for i, case in enumerate(cases)]
    collected = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker) as pool:
        for i, result in enumerate(pool.map(simulate_case, inputs), start=1):
            collected.append(result)
            if i % 12 == 0 or i == len(cases):
                scores = np.asarray(collected)
                print(json.dumps({
                    "event": label, "scenes": i, "trajectories": i * len(plans),
                    "labeled_stable": int(scores[:, :, 0].sum()),
                    "scenes_with_a_stable_plan": int((scores[:, :, 0].max(axis=1)).sum()),
                }), flush=True)
    return np.asarray(collected)


def model_factory(shape):
    return torch.nn.Sequential(torch.nn.Linear(shape, 64), torch.nn.SiLU(),
                               torch.nn.Linear(64, 48), torch.nn.SiLU(), torch.nn.Linear(48, 3))


def fit(cases, plans, labels, output):
    x = np.array([state_features(case, plan) for case in cases for plan in plans])
    y = labels.reshape(-1, 3)
    return fit_arrays(x, y, output)


def fit_arrays(x, y, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(TRAIN_SEED)
    predictor = model_factory(x.shape[-1])
    train = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    batches = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True,
                                          generator=torch.Generator().manual_seed(TRAIN_SEED))
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=0.0012, weight_decay=0.003)
    positives = y.sum(axis=0)
    weights = np.clip((len(y) - positives) / np.maximum(positives, 1), 0.8, 9.0).astype(np.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(weights))
    trace = []
    for epoch in range(40):
        epoch_losses = []
        for features, targets in batches:
            loss = criterion(predictor(features), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        trace.append({"epoch": epoch + 1, "loss": float(np.mean(epoch_losses))})
    torch.save(predictor.state_dict(), output / "schedule_ranker.pt")
    save_json(output / "ranker_loss.json", trace)
    print(json.dumps({"event": "training_complete", "initial_loss": trace[0]["loss"],
                      "last_loss": trace[-1]["loss"]}), flush=True)
    return predictor.eval()


def rank_predictions(predictor, case, plans):
    x = torch.from_numpy(np.array([state_features(case, plan) for plan in plans]))
    return rank_features(predictor, x)


def rank_features(predictor, x):
    with torch.no_grad():
        predicted = torch.sigmoid(predictor(x)).numpy()
    return int(np.argmax(predicted[:, 0] - 0.10 * predicted[:, 1] - 0.25 * predicted[:, 2]))


def final_cases():
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, 44011]))
    cases = []
    for level, height in enumerate((0.021, 0.030, 0.042, 0.055, 0.065, 0.073)):
        for i in range(8):
            kind = ("bar_start", "bar_finish")[i % 2]
            distance = (0.73, 0.80)[i % 4 // 2] if kind == "bar_start" else (0.91, 1.01)[i % 4 // 2]
            cases.append(JointCase(
                f"schedule-test-{level}-{i}", 2,
                CourseTrial(kind, min(level // 2, 2), (-1, 1)[i % 2], float(rng.uniform(0.43, 1.13)),
                            float(rng.uniform(0, 0.99)), float(rng.uniform(-0.13, 0.13)),
                            float(rng.uniform(-0.20, 0.20))),
                SceneGeometry(height, 0.0, 0.0, False, distance),
                height_bias=float(rng.uniform(-0.009, 0.009)), height_noise=0.006,
                trigger_offset=float(rng.uniform(-0.025, 0.025)),
            ))
    return cases


def compare(cases, plans, model, fixed, workers, split):
    variants = ("previous_guide", "fixed_from_catalog", "learned_schedule")
    cases_and_plan = [
        (case, [plans[0], plans[fixed], plans[rank_predictions(model, case, plans)]], i % 2)
        for i, case in enumerate(cases)
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_worker) as pool:
        for data, result in zip(cases_and_plan, pool.map(simulate_case, cases_and_plan)):
            case, selected, lag = data
            rows.append({
                "case": case.to_json(), "lag_ticks": lag,
                **{
                    name: {**dict(zip(OUTPUTS, map(int, values))), "plan": asdict(plan)}
                    for name, values, plan in zip(variants, result, selected)
                },
            })
    metrics = {
        variant: {metric: sum(row[variant][metric] for row in rows) for metric in OUTPUTS}
        for variant in variants
    }
    print(json.dumps({"event": split, "cases": len(rows), "metrics": metrics}), flush=True)
    return {"metrics": metrics, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be in [1, 16]")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    plans = make_plans()
    cases = sample_training_cases()
    labels = label_cases(cases, plans, args.workers, "label_training")
    np.save(args.output / "outcomes.npy", labels)
    save_json(args.output / "catalog.json", {
        "training_seed": TRAIN_SEED, "cases": [case.to_json() for case in cases],
        "plans": [asdict(plan) for plan in plans], "labels": list(OUTPUTS),
    })
    model = fit(cases, plans, labels, args.output)
    fixed = min(range(len(plans)), key=lambda i: (
        -int(labels[:, i, 0].sum()), int(labels[:, i, 2].sum()), int(labels[:, i, 1].sum()),
    ))
    validation = compare(new_cases("bar", "validation"), plans, model, fixed, args.workers, "validation")
    test = compare(final_cases(), plans, model, fixed, args.workers, "fresh_test")
    save_json(args.output / "summary.json", {
        "training_seed": TRAIN_SEED, "training_cases": len(cases), "training_trajectories": labels.shape[0] * labels.shape[1],
        "label_stable_positives": int(labels[:, :, 0].sum()),
        "fixed_plan": asdict(plans[fixed]), "validation": validation, "test": test,
    })


if __name__ == "__main__":
    main()
