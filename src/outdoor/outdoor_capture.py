"""Distance-binned ground keyframes on the rigid simulated Go1 depth mount.

The paired reference frame is nearest the midpoint of each *same* 0.30 m
odometry interval. The selector uses gyro rate and depth availability only.
It never changes the controller. Views and timing are simulated.
"""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np

from outdoor_fit import OutdoorEnv, plant_parameters, save
from outdoor_incline import InclineControl


def select(frames):
    ids = np.asarray([f["bin"] for f in frames])
    choices, paths = [], {}
    for group in np.unique(ids):
        indices = np.flatnonzero(ids == group).tolist()
        midpoint = (group + 0.5) * 0.30
        def center(i):
            return abs(frames[i]["travel_m"] - midpoint)

        def cost(i):
            return (frames[i]["gyro_deg_s"] + 60 * (1 - frames[i]["valid_fraction"])
                    + 15 * center(i))

        # Minimise cumulative motion while bounding gaps between neighbouring
        # bins. No frame outside the current recording is used.
        nxt = {}
        for i in indices:
            if not choices:
                nxt[i] = (cost(i), [i])
                continue
            options = [(c+cost(i), seq+[i]) for j,(c,seq) in paths.items()
                       if frames[i]["travel_m"]-frames[j]["travel_m"] <= .40]
            if options:
                nxt[i] = min(options)
        if not nxt:
            raise ValueError("Insufficient frames for 40 cm maximum spacing")
        paths = nxt
        choices.append(dict(bin=int(group), reference=min(indices, key=center),
                            candidates=len(indices)))
    for item, i in zip(choices, min(paths.values())[1], strict=True):
        item["selected"] = i
    return choices


def stats(frames, indices):
    rates = [frames[i]["gyro_deg_s"] for i in indices]
    distance = [frames[i]["travel_m"] for i in indices]
    return dict(count=len(indices), mean_gyro_deg_s=float(np.mean(rates)),
                p95_gyro_deg_s=float(np.percentile(rates, 95)),
                mean_valid_fraction=float(np.mean([frames[i]["valid_fraction"] for i in indices])),
                max_spacing_m=float(max(np.diff(distance), default=0.0)))


def capture(config, profile, seed, layout, output, rgb):
    env = OutdoorEnv(layout, seed, plant_parameters(profile))
    path = Path(config["terrain_model"])
    policy = InclineControl(path, "learned", profile)
    frames, depths, validity, images = [], [], [], []
    output.mkdir(exist_ok=False, parents=True)
    with ExitStack() as stack:
        stack.callback(env.close)
        if rgb:
            from PIL import Image
            renderer = stack.enter_context(mujoco.Renderer(env.robot.model, width=512, height=300))
            option = mujoco.MjvOption()
            option.geomgroup[:] = 0
            option.geomgroup[5] = 1
        obs = env.reset()
        data = env.robot.data
        travel = 0.0
        while obs["t"] < 40.0 - 1e-7:
            action = tuple(map(float, policy.act(obs)))
            camera = env.camera.cam_id
            depths.append(obs["depth"].copy())
            validity.append(obs["valid"].copy())
            frames.append(dict(index=len(frames), t_s=float(obs["t"]), travel_m=travel,
                               bin=int(travel / 0.30), speed_m_s=obs["speed"],
                               gyro_deg_s=float(np.rad2deg(np.linalg.norm(data.qvel[3:6]))),
                               roll_deg=float(np.rad2deg(obs["roll"])),
                               pitch_deg=float(np.rad2deg(obs["pitch"])),
                               valid_fraction=float(np.mean(obs["valid"])), action=action,
                               behavior=policy.last_reason,
                               camera_world_position_m=data.cam_xpos[camera].tolist(),
                               camera_world_rotation=data.cam_xmat[camera].tolist()))
            if rgb:
                renderer.update_scene(data, camera="depth_camera", scene_option=option)
                images.append(renderer.render().copy())
            new_obs, info = env.step(action)
            travel += (new_obs["t"] - obs["t"]) * (obs["speed"] + new_obs["speed"]) / 2
            obs = new_obs
            if info["fallen"] or info["collision"] or info["reached"]:
                break
    pairs = select(frames)
    # Preserve all depth samples. A zero-depth pixel is invalid.
    np.savez_compressed(output / "depth.npz", depth_m=np.asarray(depths, np.float32),
                        valid=np.asarray(validity, bool),
                        t_s=np.asarray([f["t_s"] for f in frames], np.float64))
    if rgb:
        for i in sorted({p[k] for p in pairs for k in ("reference", "selected")}):
            frames[i]["rgb"] = f"simulated_{i:04d}.png"
            Image.fromarray(images[i]).save(output / frames[i]["rgb"])
    save(output / "frames.json", dict(frames=frames, pairs=pairs))
    return dict(seed=seed, layout=layout, rgb=rgb, depth_shape=list(np.shape(depths)),
                reached=bool(info["reached"]), fallen=bool(info["fallen"]),
                collision=bool(info["collision"]), duration_s=obs["t"], estimated_travel_m=travel,
                **{k:stats(frames, [p[k] for p in pairs]) for k in ("reference", "selected")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("runs/active_go1.json"))
    p.add_argument("--profile", type=Path)
    p.add_argument("--seed", type=int, default=8326600)
    p.add_argument("--seeds", type=int, choices=range(1, 51), default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rgb", action="store_true", help="Render synthetic RGB with MuJoCo offscreen")
    a = p.parse_args()
    config = json.loads(a.manifest.read_text())
    profile = json.loads(a.profile.read_text()) if a.profile else config["terrain_profile"]
    a.output.mkdir(exist_ok=False, parents=True)
    report = dict(profile=profile, model=config["terrain_model"],
                  controller_sha256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                                     for f in ("outdoor_fit.py","outdoor_incline.py","outdoor_capture.py")},
                  note="Simulation only. Camera on trunk, 10 Hz sparse axial depth in metres. "
                       "Optional RGB is a separate ideal render, not stereo-aligned or motion blurred. "
                       "Rate at capture is a selection proxy, not measured optical sharpness. "
                       "Travel integrates planar speed magnitude and includes sideways motion. "
                       "Terminal partial bins included. Reached is not a full terrain acceptance test.",
                  results=[])
    for seed in range(a.seed, a.seed + a.seeds):
        for layout in ("ridge_series", "uneven_tiles"):
            metrics = capture(config, profile, seed, layout, a.output / f"{layout}_{seed}", a.rgb)
            report["results"].append(metrics)
            save(a.output / "summary.json", report)
            print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
