"""Continuous Go1 simulation from chin-camera line tracking to a warning request.

Only rendering and evaluation use the true board geometry and MuJoCo pose.
The downstream detector consumes RGB frames, without an oracle crop. This
segment does not execute a gesture, operate a gripper, or cover a full run.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

import raicom_physical_lane as lane
from go1_limits import hardware, limits_for
from raicom_mission import RESPONSES, SIGN_NAMES, SIGNS, network, save_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def setup(config):
    global classifier, icons, camera_offset, rays, feedback
    lane.initialize_worker(config["chin"], config["manual_feedback"])
    feedback = lane.Feedback(**read(config["lane_parameters"])["parameters"])
    classifier = network(len(SIGN_NAMES))
    classifier.load_state_dict(torch.load(config["sign"], map_location="cpu", weights_only=True))
    classifier.eval()
    with np.load(SIGNS) as source:
        icons = source["signs"].astype(np.float32) / 255.
    camera = hardware()["cameras"]
    left = camera["mounts"]["left"]
    camera_offset = np.asarray(left["xyz_m"])
    _, pitch, yaw = left["rpy_rad"]
    # Upright, rectified image with mounting roll removed by the decoder.
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.])
    up = np.array([0., 0., 1.])
    lens = camera["gazebo_plugin_only"]
    w, h = [n // 2 for n in lens["resolution_px"]]
    f = .5 * w / math.tan(lens["horizontal_fov_rad"] / 2)
    v, u = np.mgrid[:h, :w]
    rays = (
        forward * math.cos(pitch) - up * math.sin(pitch)
        + ((u + .5 - w / 2) / f)[..., None] * right
        - ((v + .5 - h / 2) / f)[..., None] * (forward * math.sin(pitch) + up * math.cos(pitch))
    ).astype(np.float32)


def station(case):
    rng = np.random.default_rng([case.perturbation_seed, 6731])
    tangent = math.atan(case.slope(case.stop_x))
    sign_yaw = tangent + rng.uniform(-.25, .25)
    direction = np.array([math.cos(tangent), math.sin(tangent), 0.])
    center = np.array([case.stop_x, case.center(case.stop_x), rng.uniform(.20, .34)])
    center += direction * rng.uniform(-.10, .10)
    center += np.array([-direction[1], direction[0], 0.]) * rng.uniform(.49, .73)
    return dict(center_m=center.tolist(), yaw_rad=sign_yaw, side_m=rng.uniform(.136, .195),
                gain=rng.uniform(.53 if case.stress else .72, 1.12),
                noise=.047 if case.stress else .024, blur=case.stress)


def render(position, rotation, board, label, seed):
    """Intersect camera rays with a vertical board fixed beside the nominal stop."""
    rng = np.random.default_rng(seed)
    center = np.asarray(board["center_m"])
    a = board["yaw_rad"]
    right = np.array([math.cos(a), math.sin(a), 0.])
    normal = np.array([-math.sin(a), math.cos(a), 0.])
    rel = position + rotation @ camera_offset - center
    denom = rays @ (rotation.T @ normal).astype(np.float32)
    t = -float(rel @ normal) / np.maximum(.01, denom)
    x = float(rel @ right) + t * (rays @ (rotation.T @ right).astype(np.float32))
    y = -(rel[2] + t * (rays @ rotation[2].astype(np.float32)))
    side = board["side_m"]
    visible = (t > .1) & (denom > .01) & (np.maximum(abs(x), abs(y)) < side / 2)
    board_face = (abs(x) < .145) & (abs(y) < .205) & (denom > .01)
    canvas = np.where(board_face, .91, .42 + .09 * np.sin(x * 8)).astype(np.float32)
    image = np.repeat(canvas[..., None], 3, axis=-1)
    tex = icons[label]
    u = np.floor((x[visible] / side + .5) * tex.shape[1]).astype(int).clip(0, tex.shape[1] - 1)
    v = np.floor((y[visible] / side + .5) * tex.shape[0]).astype(int).clip(0, tex.shape[0] - 1)
    image[visible] = tex[v, u]
    image *= board["gain"] * rng.uniform(.91, 1.09, size=3)
    image += board["noise"] * rng.standard_normal(image.shape, dtype=np.float32)
    rgb = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).clamp(0, 1)
    if board["blur"]:
        rgb = F.avg_pool2d(rgb, 3, stride=1, padding=1)
    return rgb


def decode(image):
    # Yellow interior of the warning triangles. A red platform symbol is a negative control.
    r, g, b = F.avg_pool2d(image, 3, stride=1, padding=1)[0]
    mask = ((r - b) > .17) & ((g - b) > .13) & (g > .23)
    yi, xi = mask.nonzero(as_tuple=True)
    if len(yi) < 32:
        return dict(prediction=None, box=None, confidence=None)
    x0, x1, y0, y1 = int(xi.min()), int(xi.max()), int(yi.min()), int(yi.max())
    size = max(x1 - x0 + 1, y1 - y0 + 1)
    if not 10 <= size <= 100 or len(yi) < .08 * size**2:
        return dict(prediction=None, box=None, confidence=None)
    half = round(size * .82)
    cx, cy = (x1 + x0) // 2, (y1 + y0) // 2
    crop = image[:, :, max(0, cy - half):cy + half, max(0, cx - half):cx + half]
    patch = F.interpolate(crop, (40, 40), mode="bilinear", align_corners=False)
    probability, index = classifier(patch).softmax(dim=1)[0].max(0)
    return dict(prediction=int(index), confidence=float(probability), box=[x0, y0, x1, y1])


def decide(frames):
    for i in range(3):
        if sum(f["prediction"] == i and f["confidence"] >= .75 for f in frames) >= 4:
            return RESPONSES[i]
    return None


@torch.inference_mode()
def run(job):
    case, label = job
    board = station(case)
    report = lane.trial((case, feedback))
    sim = lane.physical_sim
    torso = sim.model.body("trunk").id
    data = sim.data
    dt = float(sim.spec["control_dt"])
    scale = float(sim.spec["control"]["action_scale"])
    assert abs(dt - .02) < 1e-9
    stop = np.array([case.stop_x, case.center(case.stop_x)])
    limits = limits_for(sim.model)
    half = np.asarray(hardware()["geometry"]["trunk_collision_box_lwh_m"][:2]) / 2
    slew = feedback.slew_fraction * dt * sim.dq_limit
    samples, controls, view = [], [], []
    motion_ok = True
    position_ok = True
    excess = 0
    torque = 0.
    # Trigger from the tracker hold, never from the ground-truth location or class.
    if report["hold_ticks"] >= 25:
        for tick in range(25):
            cmd = (0., 0., 0.)
            raw = sim.policy.action(sim.observe(cmd))
            requested = sim.default_pose + scale * np.clip(raw, -1., 1.)
            clipped = np.clip(requested, *limits.T)
            limited = np.clip(clipped, data.ctrl - slew, data.ctrl + slew)
            sim.step(command=cmd, action=(limited - sim.default_pose) / scale)
            if not np.isfinite(data.qpos).all() or np.any(data.warning.number):
                raise FloatingPointError(case.case_id)
            excess += int(sim.excess_steps + sim.position_excess)
            torque = max(torque, sim.effort_ratio)
            mujoco.mj_forward(sim.model, data)
            rotation = data.xmat[torso].reshape(3, 3)
            if sim.hard_floor or rotation[2, 2] < .65 or data.qpos[2] < .15:
                motion_ok = False
                break
            local = np.linalg.solve(rotation[:2, :2], stop - data.qpos[:2])
            position_ok &= bool(np.all(np.abs(local) <= half))
            if np.linalg.norm(data.qvel[:2]) >= .058 or abs(data.qvel[5]) >= .14:
                motion_ok = False
            if tick % 5 == 4:
                seed = case.perturbation_seed + 149 * tick
                pose = data.xpos[torso]
                samples.append(decode(render(pose, rotation, board, label, seed)))
                controls.append(decode(render(pose, rotation, board, 3 + label % 2, seed)))
                view.append(dict(position_m=pose.tolist(), rotation=rotation.tolist(),
                                 stop_error_body_m=local.tolist()))
    request = decide(samples) if motion_ok else None
    negative = decide(controls) if motion_ok else None
    correct = request == RESPONSES[label]
    held = len(view) == 5 and position_ok and motion_ok
    passed = report["passed"] and held and correct
    strict = passed and report["strict_pass"] and not excess and torque <= 1.00001
    return dict(lane=report, station=board, warning=SIGN_NAMES[label], views=view,
                frames=samples, platform_control=controls, request=request,
                false_request=negative, correct=correct, held=held, passed=bool(passed),
                strict=bool(strict), extra_angle_or_rate_ticks=excess, peak_hold_torque_ratio=torque)


def metrics(rows):
    return dict(
        n=len(rows), lane_pass=sum(r["lane"]["passed"] for r in rows),
        lane_strict=sum(r["lane"]["strict_pass"] for r in rows),
        viewed=sum(len(r["frames"]) == 5 for r in rows), held=sum(r["held"] for r in rows),
        correct_requests=sum(r["correct"] for r in rows),
        abstentions=sum(r["request"] is None for r in rows),
        wrong_requests=sum(r["request"] is not None and not r["correct"] for r in rows),
        platform_false_requests=sum(r["false_request"] is not None for r in rows),
        passed=sum(r["passed"] for r in rows), strict=sum(r["strict"] for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument("--trials", type=int, default=36, choices=range(6, 73, 6))
    p.add_argument("--panel", type=int, default=12031)
    args = p.parse_args()
    config = read("runs/active_go1.json")
    args.output.mkdir(exist_ok=False, parents=True)
    jobs = [(case, i % 3) for i, case in enumerate(lane.cases("test", args.trials, args.panel))]
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(config,)) as pool:
        rows = list(pool.map(run, jobs))
    summary = dict(
        scope="MuJoCo line to inspection request only. No arm, lamp or gesture execution.",
        assumptions="Left Go1 camera mount, rectified 464x400 pinhole, one synthetic side board. "
                    "Board size and pose sampled, not measured at a competition. "
                    "Platform signs are matched negative controls with the same poses and noise.",
        selected={k: config[k] for k in ("chin", "sign", "manual_feedback", "lane_parameters")},
        panel=args.panel, test=metrics(rows), nominal=metrics(rows[::2]), stress=metrics(rows[1::2]),
        by_sign={s: metrics([r for r in rows if r["warning"] == s]) for s in SIGN_NAMES[:3]},
    )
    save_json(args.output / "episodes.json", rows)
    save_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
