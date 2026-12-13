"""Go1 competition components: sign crops, a rectified lane camera and a contact bench.

The lane exercise is kinematic. The workbench does not model Go1 arm reach.
The 72 draws combine their measured outcomes and the requested warning command.
"""

import argparse
from functools import lru_cache
from itertools import permutations, product
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from raicom_mission_grip import OBJECTS, TransferBench

SEED = 20261209
SIDE = 40
SIGN_NAMES = ("electricity", "oxidizer", "radiation", "platform_one", "platform_two", "background")
RESPONSES = ("stretch", "greet", "flash_headlamp_three_times")
SIGNS = Path(__file__).with_name("raicom_mission_signs.npz")


@lru_cache
def camera_profile(name):
    if name == "external":
        return {
            "camera": "external",
            "xyz_ground_m": [0.0, 0.0, 0.31],
            "pitch_down_rad": 0.89,
            "tan_half_fov": [0.933, 0.637],
            "source": "Hypothetical external rectified lens",
        }
    hardware = json.loads((Path(__file__).resolve().parents[2] / "go1_hardware.json").read_text(encoding="utf-8"))
    camera = hardware["cameras"]["mounts"]["chin"]
    profile = hardware["cameras"]["gazebo_plugin_only"]
    ox, oy, oz = camera["xyz_m"]
    pitch = camera["rpy_rad"][1]
    width, height = profile["resolution_px"]
    scale = float(np.tan(profile["horizontal_fov_rad"] / 2))
    return {
        "camera": camera["link"],
        "pitch_down_rad": pitch,
        "xyz_ground_m": [ox, oy, oz + hardware["simulation"]["reset_z_m"]["flat_policy"]],
        "tan_half_fov": [scale, scale * height / width],
        "source": "Unitree ROS chin mount and Gazebo pinhole approximation, image oriented forward-up",
    }


def save_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Camera:
    """Rectified pinhole model with explicit mount and camera assumptions."""

    def __init__(self, device, split, panel=0, camera="external"):
        self.device = torch.device(device)
        self.lens = camera_profile(camera)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(
            SEED + 811 * panel + ("train", "validation", "test", "mission", "stress").index(split)
        )
        self.hard = split in ("test", "stress")
        coordinates = torch.linspace(-1, 1, SIDE, device=self.device)
        self.v, self.u = torch.meshgrid(coordinates, coordinates, indexing="ij")
        if not SIGNS.is_file():
            raise FileNotFoundError(
                f"Sign training needs the separately supplied competition templates in {SIGNS.name}. "
                "They are not used by the walking viewer."
            )
        with np.load(SIGNS, allow_pickle=False) as source:
            assert source["xrefs"].tolist() == [69, 71, 72, 75, 77]
            self.icons = (
                torch.as_tensor(source["signs"], device=self.device).permute(0, 3, 1, 2).float() / 255.0
            )

    def random(self, n, low=0.0, high=1.0, shape=(1, 1)):
        return low + (high - low) * torch.rand((n, *shape), generator=self.rng, device=self.device)

    def light(self, frame):
        n = len(frame)
        gain = self.random(n, 0.58 if self.hard else 0.68, 1.12, (3, 1, 1))
        shade = 0.85 + 0.13 * torch.cos(self.u * 2 + self.random(n, -3, 3))
        noise = torch.randn(frame.shape, generator=self.rng, device=self.device) * (
            0.055 if self.hard else 0.035
        )
        level = self.random(n, -0.045, 0.09)
        frame = frame * gain * shade[:, None] + noise + level[:, None]
        blurred = F.avg_pool2d(frame, 3, stride=1, padding=1)
        return torch.where(self.random(n)[:, None] > 0.55, blurred, frame).clamp_(0, 1)

    def signs(self, target):
        n = len(target)
        angle = self.random(n, -0.22, 0.22) * (1.25 if self.hard else 1.0)
        scale = self.random(n, 0.58 if self.hard else 0.64, 0.94)
        sx = self.u - self.random(n, -0.13, 0.13)
        sy = self.v - self.random(n, -0.11, 0.11)
        scale = scale * (1 + sx * self.random(n, -0.13, 0.13))
        x = (sx * angle.cos() + sy * angle.sin()) / (scale * self.random(n, 0.80, 1.05))
        y = (sy * angle.cos() - sx * angle.sin()) / scale
        grid = torch.stack((x, y), dim=-1)
        # Sample the actual rule icons. Blank crops and strips act as distractors.
        warped = F.grid_sample(self.icons[target.clamp_max(4)] - 1.0, grid, align_corners=False) + 1.0
        background = self.random(n, 0.40, 1.0) * (1.0 - 0.8 * ((self.u + 0.45 * self.v).abs() < 0.1))
        frame = torch.where((target == 5)[:, None, None, None], background[:, None], warped)
        return self.light(frame)

    def lane(self, lateral, heading, curvature, marker, intersection):
        """Approximate a 10 cm ground stripe and a red station dot via ray-plane projection."""
        n = len(lateral)
        ox, oy, oz = self.lens["xyz_ground_m"]
        nominal_pitch = self.lens["pitch_down_rad"]
        dx, dy = self.lens["tan_half_fov"]
        tilt = 0.07 if self.hard else 0.05
        pitch = self.random(n, nominal_pitch - tilt, nominal_pitch + tilt)
        height = self.random(n, oz - 0.02, oz + 0.02)
        v = self.v * dy
        depth = height / (torch.sin(pitch) + v * torch.cos(pitch))
        forward = ox + depth * (torch.cos(pitch) - v * torch.sin(pitch))
        left = oy - depth * self.u * dx
        x = forward * heading.cos() - left * heading.sin()
        y = lateral + forward * heading.sin() + left * heading.cos()
        stripe = y - 0.5 * curvature * x.square()
        radius = self.random(n, 0.044, 0.056)
        mask = (stripe.abs() < radius) | ((x - intersection).abs() < radius)
        seam = (x - self.random(n, 0.1, 0.9)).abs() < self.random(n, 0.0, 0.009)
        brightness = torch.where(mask & ~seam, self.random(n, 0.015, 0.22), self.random(n, 0.72, 0.99))
        dot = (x - marker).square() + stripe.square() < 0.053**2
        red = torch.tensor([0.86, 0.07, 0.065], device=self.device)[None, :, None, None]
        return self.light(torch.where(dot[:, None], red, brightness[:, None].expand(-1, 3, -1, -1)))

    def samples(self, task, n):
        if task == "sign":
            target = torch.randint(0, 6, (n,), device=self.device, generator=self.rng)
            return self.signs(target), target
        lateral = self.random(n, -0.145, 0.145)
        heading = self.random(n, -0.45, 0.45)
        curvature = self.random(n, -1.7, 1.7)
        marker = torch.where(self.random(n) > 0.57, self.random(n, 0.19, 0.57), 5.0)
        crossing = torch.where(self.random(n) > 0.56, self.random(n, 0.13, 0.70), 5.0)
        image = self.lane(lateral, heading, curvature, marker, crossing)
        target = torch.cat(
            (lateral / 0.15, heading / 0.45, curvature / 1.7, (marker < 1).float(), marker / 0.6), dim=1
        )
        return image, target.squeeze(-1)


def network(outputs):
    return nn.Sequential(
        nn.Conv2d(3, 16, 5, stride=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(32, 48, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(48 * 5 * 5, 80),
        nn.SiLU(),
        nn.Linear(80, outputs),
    )


def loss(task, prediction, target):
    if task == "sign":
        return F.cross_entropy(prediction, target)
    error = (prediction - target).square()
    regression = error[:, 0] + 0.80 * error[:, 1] + 0.25 * error[:, 2]
    distance = (error[:, 4] * target[:, 3]).sum() / target[:, 3].sum().clamp_min(1)
    marker = F.binary_cross_entropy_with_logits(prediction[:, 3], target[:, 3])
    return regression.mean() + 0.22 * marker + 0.6 * distance


def evaluate(net, samples, task):
    net.eval()
    with torch.inference_mode():
        outputs = torch.cat([net(x) for x, _ in samples])
        target = torch.cat([y for _, y in samples])
        metrics = {"loss": float(loss(task, outputs, target)), "samples": len(target)}
        if task == "sign":
            labels = outputs.argmax(1)
            metrics["top1"] = float((labels == target).float().mean())
            metrics["confusion"] = (
                torch.bincount(target * 6 + labels, minlength=36).reshape(6, 6).cpu().tolist()
            )
        else:
            visible = target[:, 3] > 0.5
            metrics["lateral_mae_m"] = float((outputs[:, 0] - target[:, 0]).abs().mean() * 0.15)
            metrics["heading_mae_rad"] = float((outputs[:, 1] - target[:, 1]).abs().mean() * 0.45)
            metrics["marker_mae_m"] = float(
                (outputs[visible, 4] - target[visible, 4]).abs().mean() * 0.6
            )
            metrics["marker_recall"] = float((outputs[visible, 3] > 0).float().mean())
            metrics["marker_false_positive"] = float((outputs[~visible, 3] > 0).float().mean())
        return metrics


def train(args, task):
    net = network(6 if task == "sign" else 5).to(args.device)
    cameras = [
        Camera(args.device, split, args.panel if split == "test" else 0, args.camera)
        for split in ("train", "validation", "test")
    ]
    validation = [cameras[1].samples(task, args.batch) for _ in range(8)]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00025)
    checkpoint = args.output / f"{task}.pt"
    best = np.inf
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = torch.zeros((), device=args.device)
        for _ in range(args.batches):
            x, y = cameras[0].samples(task, args.batch)
            objective = loss(task, net(x), y)
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            total += objective.detach()
        scheduler.step()
        metrics = evaluate(net, validation, task)
        current = {
            "task": task,
            "epoch": epoch,
            "train_loss": float(total / args.batches),
            "validation": metrics,
        }
        history.append(current)
        if metrics["loss"] < best:
            torch.save(net.state_dict(), checkpoint)
            selected = epoch
            best = metrics["loss"]
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                json.dumps(
                    {
                        "event": "epoch",
                        "task": task,
                        "epoch": epoch,
                        "loss": current["train_loss"],
                        "val_loss": metrics["loss"],
                    }
                ),
                flush=True,
            )
    save_json(args.output / f"{task}_training.json", history)
    net.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    test = [cameras[2].samples(task, args.batch) for _ in range(16)]
    return net.eval(), {"selected_epoch": selected, "test": evaluate(net, test, task)}


@torch.inference_mode()
def line_following(net, camera, n, legacy=False):
    """Closed-loop Frenet bicycle approximation with curved, crossing lanes and a final dot."""
    lateral = camera.random(n, -0.092, 0.092)
    heading = camera.random(n, -0.24, 0.24)
    progress = torch.zeros_like(lateral)
    stop_remaining = torch.full_like(progress, 8.0)
    amplitude = camera.random(n, 0.45, 1.15)
    phase = camera.random(n, -3, 3)
    dt = 0.10
    station = 3.4
    active = torch.ones_like(lateral, dtype=torch.bool)
    max_error = lateral.abs().clone()
    consecutive = torch.zeros_like(active, dtype=torch.int32)
    found = torch.zeros_like(active)
    for _ in range(175):
        if not bool(active.any()):
            break
        curve = amplitude * torch.sin(progress * 2.3 + phase)
        marker = station - progress
        crossing = 1.53 - progress
        frame = camera.lane(lateral, heading, curve, marker, crossing)
        prediction = net(frame).view(n, 5, 1, 1)
        lat = prediction[:, 0] * 0.15
        yaw = prediction[:, 1] * 0.45
        curvature = prediction[:, 2] * 1.7
        # The rule diagram uses a red inspection point. Require persistent
        # chromatic support as well as the learned detection and range.
        redness = frame[:, 0] - torch.maximum(frame[:, 1], frame[:, 2])
        red_area = (redness > 0.19).sum(dim=(1, 2), keepdim=True)
        detection = prediction[:, 3] > 1.1
        if not legacy:
            detection &= red_area >= 5
        consecutive = torch.where(detection, consecutive + 1, 0)
        just_seen = (consecutive >= (2 if legacy else 3)) & ~found
        stop_remaining = torch.where(
            just_seen, (prediction[:, 4] * 0.6).clamp(0.10, 0.62), stop_remaining
        )
        found |= just_seen
        speed = torch.minimum(torch.full_like(lateral, 0.34), stop_remaining.clamp_min(0) / dt)
        turn = (speed * curvature - 5.2 * lat - 2.1 * yaw).clamp(-1.0, 1.0)
        distance = active.float() * speed * dt
        advance = distance * heading.cos() / (1 - curve * lateral).clamp(0.6, 1.4)
        progress += advance
        lateral += distance * heading.sin()
        heading += active.float() * turn * dt - curve * advance
        max_error = torch.maximum(max_error, lateral.abs())
        stop_remaining -= distance * camera.random(n, 0.977, 1.023)
        active &= (max_error < 0.21) & (stop_remaining > 0.001)
    along = station - progress
    return (
        torch.cat(
            (
                found.float(),
                (~active).float(),
                max_error,
                along,
                lateral,
                heading,
            ),
            dim=1,
        )
        .squeeze(-1)
        .cpu()
        .numpy()
    )


def draws():
    return list(
        (a, b, d, w) for a, b in permutations(OBJECTS, 2) for d, w in product(range(2), range(3))
    )


@torch.inference_mode()
def run_missions(args, sign, lane, stress=False):
    combinations = draws()
    n = len(combinations)
    camera = Camera(args.device, "stress" if stress else "mission", args.panel, args.camera)
    grip_keys = [SEED, 670, int(stress)]
    if args.panel:
        grip_keys.append(args.panel)
    grip_rng = np.random.default_rng(np.random.SeedSequence(grip_keys))
    signs = torch.tensor(
        [d + 3 for _, _, d, _ in combinations] + [w for _, _, _, w in combinations], device=args.device
    )
    vote = torch.stack([torch.softmax(sign(camera.signs(signs)), 1) for _ in range(3)]).mean(0)
    decoded = vote.argmax(1).cpu().tolist()
    traces = line_following(lane, camera, n, legacy=args.legacy)
    rows = []
    for i, (first, second, destination, warning) in enumerate(combinations):
        direction = decoded[i] - 3
        alert = decoded[i + n]
        found, stopped, max_error, longitudinal, lateral, yaw = map(float, traces[i])
        along_body = longitudinal * np.cos(yaw) - lateral * np.sin(yaw)
        across_body = -longitudinal * np.sin(yaw) - lateral * np.cos(yaw)
        detected = bool(
            found
            and stopped
            and max_error < 0.21
            and abs(along_body) <= 0.20
            and abs(across_body) <= 0.08
        )
        command = RESPONSES[alert] if detected and 0 <= alert < 3 else None
        # Keep the decoded destination in memory across the exchange and inspection.
        if direction in (0, 1):
            bench = TransferBench(
                first, second, grip_rng, scatter=0.003 if stress else 0.001, legacy=args.legacy
            )
            physical = bench.run(direction)
        else:
            physical = {"complete": False, "failure": "unreadable_destination"}
        rows.append(
            {
                "first": first,
                "second": second,
                "destination": destination + 1,
                "warning": SIGN_NAMES[warning],
                "predicted_destination": direction + 1 if direction in (0, 1) else None,
                "predicted_warning": SIGN_NAMES[alert],
                "command_requested": command,
                "marker_seen": bool(found),
                "max_cross_track_m": max_error,
                "stop_along_m": longitudinal,
                "stop_lateral_m": lateral,
                "point_covered": detected,
                "bench": physical,
                "all_components": bool(
                    physical["complete"] and direction == destination and command == RESPONSES[warning]
                ),
            }
        )
    result = {
        "draws": n,
        "destination_correct": sum(r["predicted_destination"] == r["destination"] for r in rows),
        "warning_correct": sum(r["warning"] == r["predicted_warning"] for r in rows),
        "point_covered": sum(r["point_covered"] for r in rows),
        "transfer_complete": sum(r["bench"]["complete"] for r in rows),
        "all_components": sum(r["all_components"] for r in rows),
    }
    save_json(
        args.output / ("stress_draws.json" if stress else "draws.json"),
        {"metrics": result, "draws": rows},
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batches", type=int, default=28)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--replay", type=Path, help="Re-evaluate trained sign.pt and lane.pt from this directory"
    )
    parser.add_argument(
        "--panel", type=int, default=0, help="Independent evaluation panel, default 0 is original"
    )
    parser.add_argument(
        "--legacy", action="store_true", help="Replay original 2-frame detection and fixed settling"
    )
    parser.add_argument("--camera", choices=("go1_chin", "external"), default="external")
    args = parser.parse_args()
    if min(args.epochs, args.batches, args.batch) < 1 or args.panel < 0:
        parser.error("Epochs, batches and batch size must be positive. The panel must be nonnegative.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if str(args.device).startswith("cuda"):
        torch.cuda.set_device(args.device)
    started = time.monotonic()
    if args.replay is None:
        sign, sign_metrics = train(args, "sign")
        lane, lane_metrics = train(args, "lane")
    else:
        restored = []
        for name, channels in (("sign", 6), ("lane", 5)):
            model = network(channels).to(args.device)
            model.load_state_dict(
                torch.load(args.replay / f"{name}.pt", map_location=args.device, weights_only=True)
            )
            camera = Camera(args.device, "test", args.panel, args.camera)
            metrics = evaluate(model, [camera.samples(name, args.batch) for _ in range(16)], name)
            restored.append((model.eval(), {"test": metrics}))
        (sign, sign_metrics), (lane, lane_metrics) = restored
    print(json.dumps({"event": "trained", "sign": sign_metrics, "lane": lane_metrics}), flush=True)
    summary = {
        "seed": SEED,
        "device": args.device,
        "epochs": args.epochs if args.replay is None else 0,
        "panel": args.panel,
        "legacy": args.legacy,
        "camera_profile": camera_profile(args.camera),
        "replayed_from": str(args.replay) if args.replay else None,
        "train_views_per_task": args.epochs * args.batches * args.batch if args.replay is None else 0,
        "sign": sign_metrics,
        "lane": lane_metrics,
        "labels": SIGN_NAMES,
        "nominal": run_missions(args, sign, lane),
        "stress": run_missions(args, sign, lane, stress=True),
        "limits": [
            "Synthetic perturbations of five official rule sign crops; no detector or physical camera calibration.",
            "Rectified pinhole approximation, 3.4 m curved and crossing line section, kinematic motion.",
            "Bench simulates two free solids and servo-driven fingertip contacts; station positions and shapes supplied.",
            "Command requests only. No arm reach, integrated walking, field validation, or official score.",
        ],
    }
    summary["seconds"] = round(time.monotonic() - started, 2)
    if str(args.device).startswith("cuda"):
        summary["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(args.device) / 2**20, 1)
    save_json(args.output / "summary.json", summary)
    print(
        json.dumps(
            {
                "event": "complete",
                "nominal": summary["nominal"],
                "stress": summary["stress"],
                "seconds": summary["seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
