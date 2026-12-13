"""Collect Go1-mounted depth data, fit the four terrain heads, and export ONNX."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np

from go1_terrain import CAM_OFFSET, DepthCamera, FROZEN, scene_model, source
from go1_ground import dataset, stress
from go1_ground.terrain import CASES, make_scene
from go1_ground.train import bind_gpu

SEED = 20261209


def collect_layout(item):
    case, seed, count, challenging = item
    rng = np.random.default_rng(seed)
    if challenging and case in stress.STRESS_CASES:
        scene = stress.make_stress_scene(case, seed)
    else:
        scene = make_scene(case, seed, heldout=challenging)
    model = scene_model(scene)
    data = mujoco.MjData(model)
    camera = DepthCamera(model, data, scene, rng)
    images, labels, angles = [], [], []
    for _ in range(count):
        time = rng.uniform(0, 12)
        x = rng.uniform(-0.12, scene.goal[0] - 0.1)
        y = rng.uniform(-0.65, 0.65) + scene.start[1]
        if np.isfinite(scene.feature_x) and rng.random() < 0.62:
            x = scene.feature_x - rng.uniform(0.20, 2.15)
        if case == "pedestrian" and rng.random() < 0.78:
            px, py = scene.pedestrian_xy(time)
            x, y = px - rng.uniform(0.4, 2.6), py + rng.uniform(-0.65, 0.65)
        if case == "edge":
            x = min(x, scene.feature_x - 0.21)
        roll, pitch = rng.uniform(-0.12, 0.12, 2)
        yaw = scene.heading + rng.uniform(-0.74, 0.74)
        z = float(scene.floor_height(x, y)) + rng.uniform(0.25, 0.307)
        dataset.camera_pose(data, (x, y), z, (roll, pitch, yaw))
        data.qpos[7:] = source().spec["default_pose"]
        scene.update(model, data, time)
        mujoco.mj_forward(model, data)
        image, valid = camera.capture(time)
        if not valid.any():
            continue
        truth = scene.truth(x, y, yaw, time)
        images.append(image)
        labels.append(np.stack([truth[h] for h in dataset.HEADS]))
        angles.append((roll, pitch))
    return tuple(np.asarray(v, np.float32) for v in (images, angles, labels))


def collect(args):
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, base, n in (("train", 703100, 64), ("val", 704100, 12), ("test", 705100, 16)):
            jobs = [
                (case, base + 100 * i + j, 128, j % 2 == 1)
                for i, case in enumerate(CASES)
                for j in range(n)
            ]
            rows = list(pool.map(collect_layout, jobs))
            x, a, y = (np.concatenate(group) for group in zip(*rows))
            np.savez_compressed(
                args.output / f"{name}.npz", depth=x.astype(np.float16), angles=a, target=y
            )
            meta = {"offset": CAM_OFFSET, "frames": len(x), "layouts": len(jobs), "jobs": jobs}
            (args.output / f"{name}.json").write_text(json.dumps(meta, indent=2))
            print(json.dumps({"event": name, "frames": len(x), "layouts": len(jobs)}), flush=True)


def fit(args):
    gpu = bind_gpu(args.physical_gpu, 4096)
    import torch
    from go1_ground.surface_net import SurfaceNet
    from go1_ground.network import export_verified

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA card")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(0.07)
    args.output.mkdir(parents=True, exist_ok=False)
    net = SurfaceNet().cuda()
    state = torch.load(args.initial_weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state)

    def load(split):
        with np.load(args.data / f"{split}.npz") as part:
            return tuple(
                torch.as_tensor(part[k], dtype=torch.float32, device="cuda")
                for k in ("depth", "angles", "target")
            )

    train, valid, test = (load(k) for k in ("train", "val", "test"))

    def objective(pred, truth):
        weight = torch.cat((1 + 2.5 * (1 - truth[:, :1]), 1 + 3 * truth[:, 1:]), dim=1)
        risk = truth[:, 2:] * (truth[:, 2:] - pred[:, 2:]).relu().square()
        return (weight * (pred - truth).square()).mean() + 0.40 * risk.mean()

    @torch.no_grad()
    def score(data):
        net.eval()
        x, a, y = data
        prediction = torch.cat([net(x[i : i + 512], a[i : i + 512]) for i in range(0, len(x), 512)])
        high = y[:, 2:] >= 0.55
        return {
            "loss": float(objective(prediction, y)),
            "mae": float((prediction - y).abs().mean()),
            "missed": int((high & (prediction[:, 2:] < 0.30)).sum()),
            "high": int(high.sum()),
            "n": len(x),
        }

    before = score(test)
    start = score(valid)
    best = (start["loss"], 0)
    torch.save(net.state_dict(), args.output / "best.pt")
    opt = torch.optim.AdamW(net.residual_parameters(), lr=1.6e-4, weight_decay=0.00045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=5e-6)
    x, a, y = train
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = torch.zeros((), device="cuda")
        for index in torch.randperm(len(x), device="cuda").split(512):
            loss = objective(net(x[index], a[index]), y[index])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.residual_parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(index)
        schedule.step()
        val = score(valid)
        row = {"epoch": epoch, "train_loss": float(total / len(x)), "validation": val}
        with (args.output / "history.jsonl").open("a") as dest:
            dest.write(json.dumps(row, allow_nan=False) + "\n")
        if val["loss"] < best[0]:
            best = (val["loss"], epoch)
            torch.save(net.state_dict(), args.output / "best.pt")
        if epoch % 10 == 0 or epoch == 1:
            print(json.dumps(row), flush=True)
    net.load_state_dict(torch.load(args.output / "best.pt", weights_only=True))
    after = score(test)
    diff = export_verified(net.cpu().eval(), test[0][:256].cpu(), test[1][:256].cpu(), args.output)
    for file in ("vision.controller.json", "reference.onnx", "reference.controller.json"):
        shutil.copy2(FROZEN.parent / file, args.output / file)
    result = {
        "seed": SEED,
        "initial_weights": str(args.initial_weights),
        "gpu": gpu,
        "epochs": args.epochs,
        "best_epoch": best[1],
        "train_samples": len(x),
        "val_before": start,
        "best_loss": best[0],
        "test_before": before,
        "test_after": after,
        "onnx_error": diff,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("collect", "train"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--physical-gpu", type=int)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--initial-weights", type=Path, default=FROZEN.with_name("best.pt"))
    options = parser.parse_args()
    if options.task == "train" and (options.physical_gpu is None or not options.data):
        parser.error("train requires a physical GPU index and data")
    (collect if options.task == "collect" else fit)(options)
