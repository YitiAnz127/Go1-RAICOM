"""Go1 terrain disturbances and faulted observations."""
from dataclasses import asdict, replace
import mujoco
import numpy as np

from .env import WalkEnv
from .terrain import Box, make_scene


STRESS_CASES = ("threshold", "curb", "ramp", "pedestrian", "edge", "depth_loss")
DEV_SEEDS = (631001, 631019)
TEST_SEEDS = (751001, 751027, 751063)
DESCRIPTIONS = {
    "threshold": "Two separated indoor ridges of different heights; scores both physical crossings.",
    "curb": "Higher narrow outdoor curb, lateral goal offset and lower traction.",
    "ramp": "Higher outdoor ramp with lower traction and steeper true pitch.",
    "pedestrian": "Longer pedestrian dwell in a crossing bordered by two staggered posts; score clearance and resumed progress.",
    "edge": "Narrow approach with heading offset to a 40 cm physical drop; report minimum foot/trunk clearance.",
    "depth_loss": "Rough sidewalk, taller joints and a 2.5–3.3 s total camera outage; braking and post-outage walking required.",
}
# Depth-channel-only latency. The proprioception and goal channels stay at current time.
LATENCY_FRAMES = {"threshold": 1, "curb": 1, "ramp": 2, "pedestrian": 2, "edge": 1, "depth_loss": 1}


def make_stress_scene(case, seed, heldout=True):
    if case not in STRESS_CASES or not heldout:
        raise ValueError("Stress cases require held-out geometry")
    scene = make_scene(case, seed, heldout=True)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), STRESS_CASES.index(case), 94531])
    )
    u = rng.uniform
    side = float(rng.choice([-1.0, 1.0]))
    start_y = side * float(u(0.06, 0.12))
    goal_y = -side * float(u(0.10, 0.19))
    feature = float(u(1.36, 1.68))
    cfg = dict(
        start=(0.0, start_y),
        goal=(float(u(3.60, 3.95)), goal_y),
        heading=side * float(u(0.07, 0.17)),
        feature_x=feature,
        feature_end_x=feature,
    )
    if case == "threshold":
        end = feature + float(u(0.15, 0.21))
        second = end + float(u(0.34, 0.48))
        cfg.update(
            height=float(u(0.066, 0.082)),
            feature_end_x=end,
            seams=((second, second + float(u(0.11, 0.18)), float(u(0.043, 0.063))),),
            friction=float(u(0.57, 0.70)),
            half_width=1.08,
            boxes=tuple(b._replace(x=feature + 0.025, y=np.sign(b.y) * 1.08) for b in scene.boxes),
        )
    elif case == "curb":
        cfg.update(
            height=float(u(0.084, 0.103)),
            half_width=float(u(0.51, 0.64)),
            friction=float(u(0.43, 0.59)),
        )
    elif case == "ramp":
        cfg.update(
            height=float(u(0.205, 0.255)),
            feature_end_x=feature + float(u(0.87, 1.03)),
            half_width=float(u(0.53, 0.65)),
            friction=float(u(0.44, 0.61)),
        )
    elif case == "pedestrian":
        posts = (
            Box(feature - 0.27, 0.87, 0.11, 0.105, 0.0, 0.80, "hazard_crossing_post_a"),
            Box(feature + 0.32, -0.87, 0.11, 0.105, 0.0, 0.80, "hazard_crossing_post_b"),
        )
        cfg.update(
            boxes=posts,
            release_time=float(u(8.2, 10.5)),
            crossing_side=side,
            friction=float(u(0.58, 0.74)),
        )
    elif case == "edge":
        # Scene.floor_height and the XML's lower plane both specify a 0.40 m drop.
        cfg.update(height=0.40, half_width=float(u(0.48, 0.60)), friction=float(u(0.41, 0.57)))
    elif case == "depth_loss":
        onset = float(u(2.05, 2.62))
        cfg.update(
            half_width=float(u(0.55, 0.66)),
            friction=float(u(0.44, 0.60)),
            seams=tuple((a, b, min(0.024, 1.5 * h)) for a, b, h in scene.seams),
            loss_interval=(onset, onset + float(u(2.5, 3.3))),
        )
    if cfg.get("seams"):
        target_x, target_y = cfg["goal"]
        cfg["goal"] = (max(target_x, cfg["seams"][-1][1] + 0.55), target_y)
    return replace(scene, **cfg)


def disturbance(case, seed):
    r = np.random.default_rng(np.random.SeedSequence([int(seed), STRESS_CASES.index(case), 28149]))
    width = int(r.integers(4, 7))
    # Off-axis near-field mask occasionally reaches the center. At least 216/288 rays
    # remain outside this persistent patch. All controllers see the same mask and clock.
    left = int(r.choice([3, 14]))
    start = float(r.uniform(0.70, 1.20))
    return dict(
        latency_frames=LATENCY_FRAMES[case],
        patch_x0=left,
        patch_x1=left + width,
        patch_y0=3,
        patch_y1=11,
        patch_start_s=start,
        patch_end_s=start + float(r.uniform(2.3, 3.8)),
    )


def validate_physics(env):
    """Verify simulator contact flags, friction priority, and physical/analytic surface heights."""
    model, data, scene = env.robot.model, env.robot.data, env.scene
    for i in range(model.ngeom):
        name = model.geom(i).name or ""
        if name == "floor" or name.startswith(("terrain_", "hazard_", "person_")):
            if (
                model.geom_group[i] != 5
                or not model.geom_contype[i]
                or not model.geom_conaffinity[i]
            ):
                raise ValueError(f"{name} is missing ray visibility or physical contact")
            if name == "floor" or name.startswith("terrain_"):
                if (
                    model.geom_priority[i] != 1
                    or abs(model.geom_friction[i, 0] - scene.friction) > 1e-6
                ):
                    raise ValueError(f"{name} friction failed to compile")
    samples = [(0.25, 0.0), (scene.feature_x - 0.07, 0.0), (scene.feature_end_x + 0.09, 0.0)]
    if scene.case in ("threshold", "ramp", "curb"):
        samples.append(((scene.feature_x + scene.feature_end_x) / 2 + 0.005, 0.0))
    samples += [((a + b) / 2, 0.0) for a, b, _ in scene.seams]
    group = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
    geom = np.array([-1], dtype=np.int32)
    for x, y in samples:
        ray = mujoco.mj_ray(model, data, [x, y, 2.0], [0.0, 0.0, -1.0], group, True, -1, geom)
        if ray < 0.0 or abs((2.0 - ray) - scene.floor_height(x, y)) > 0.001:
            raise ValueError(f"Physical height differs from terrain truth at {(x,y)}")
    if (
        scene.case != "edge"
        and scene.goal[0] < max([scene.feature_end_x] + [b for _, b, _ in scene.seams]) + 0.40
    ):
        raise ValueError("The goal acceptance region overlaps the final feature")


class StressEnv(WalkEnv):
    """Same robot, action units and step API as WalkEnv; immutable seeded terrain and camera faults."""

    def _observe(self):
        obs = super()._observe()
        valid = obs["valid"].copy()
        depth = obs["depth"].copy()
        actual_fraction = float(valid.mean())
        t, f = obs["t"], self.fault
        if f["patch_start_s"] <= t < f["patch_end_s"]:
            area = np.s_[f["patch_y0"] : f["patch_y1"], f["patch_x0"] : f["patch_x1"]]
            valid[area] = False
            depth[area] = 0.0
        if not valid.any():
            self.buffer.clear()  # immediate camera fault signal invalidates stale frames in the receiver
            image, mask, stamp = depth, valid, t
        else:
            self.buffer.append((depth, valid, t))
            if len(self.buffer) < self.buffer.maxlen:
                image, mask, stamp = np.zeros_like(depth), np.zeros_like(valid), t
            else:
                image, mask, stamp = self.buffer[0]
        return dict(
            obs, depth=image, valid=mask, depth_source_t=stamp, raw_valid_fraction=actual_fraction
        )


def stress_checks(scene, rows):
    case = scene.case
    checks = {}
    if case == "threshold":
        a, b, _ = scene.seams[0]

        def crossed(boundary):
            return any(
                r["input_x"] < boundary <= r["x"]
                and max(abs(r["input_y"]), abs(r["y"])) < scene.half_width
                for r in rows
            )

        checks["crossed_second_threshold"] = crossed(a) and crossed(b)
    if case == "depth_loss":
        start, end = scene.loss_interval
        outage = [r for r in rows if start <= r["input_t"] < end]
        checks["no_stale_valid_depth_in_outage"] = bool(outage) and all(
            r["input_valid_fraction"] == 0.0 for r in outage
        )
    return checks
