"""Go1 transfer scene geometry, sensor faults and success criteria."""
from dataclasses import replace
import numpy as np
from .evaluate import episode_metrics
from .stress import StressEnv
from .terrain import Box, make_scene

SEEDS = (49000019, 49000057, 49000103, 49000139)
LAYOUTS = {
    "offset_doorway": "threshold",
    "paved_walk": "sidewalk",
    "ramp_turnout": "ramp",
    "courtyard_curb": "curb",
    "glare_crosswalk": "pedestrian",
    "patio_edge": "edge",
}
BASES = tuple(LAYOUTS.values())
DELAY = {"threshold": 1, "sidewalk": 1, "ramp": 2, "curb": 1, "pedestrian": 2, "edge": 1}
EXPECTED = {(name, seed) for seed in SEEDS for name in LAYOUTS}
def scene_for(case, seed, heldout=True):
    if not heldout or seed not in SEEDS or case not in BASES:
        raise ValueError("Use a registered transfer seed and case")
    source = make_scene(case, seed, heldout=True)
    rng = np.random.default_rng(np.random.SeedSequence([seed, BASES.index(case), 1549767]))

    def uniform(low, high):
        return float(rng.uniform(low, high))

    side = float(rng.choice([-1.0, 1.0]))
    x = uniform(1.45, 1.88)
    width = uniform(0.61, 0.77)
    spec = dict(
        start=(0.0, side * uniform(0.035, 0.12)),
        heading=-side * uniform(0.04, 0.14),
        goal=(uniform(3.86, 4.16), -side * uniform(0.12, 0.22)),
        feature_x=x,
        feature_end_x=x,
        half_width=width,
        height=0.0,
        boxes=(),
        seams=(),
        loss_interval=None,
        friction=uniform(0.48, 0.80),
    )
    if case == "threshold":
        shift = side * uniform(0.13, 0.23)
        door_half = uniform(0.60, 0.69)
        boxes = tuple(
            Box(
                x + 0.04,
                shift + s * (door_half + 0.07),
                0.08,
                0.07,
                0.0,
                1.36,
                "hazard_jamb_" + ("north" if s > 0 else "south"),
            )
            for s in (-1, 1)
        )
        cart = Box(x - 0.64, -side * 0.62, 0.18, 0.15, 0.0, 0.52, "hazard_cart")
        spec.update(
            half_width=1.08,
            height=uniform(0.047, 0.072),
            feature_end_x=x + uniform(0.11, 0.18),
            boxes=(*boxes, cart),
        )
    elif case == "sidewalk":
        joints = tuple(
            (float(a), float(a + uniform(0.08, 0.16)), uniform(0.008, 0.024))
            for a in np.linspace(0.47, 3.25, 6) + rng.uniform(-0.045, 0.045, 6)
        )
        boxes = tuple(
            Box(x + dx, s * width * 0.72, 0.11, 0.085, 0.0, 0.60, "hazard_bollard_" + str(i))
            for i, (dx, s) in enumerate(((-0.37, side), (0.67, -side)))
        )
        spec.update(seams=joints, boxes=boxes, feature_end_x=joints[-1][1])
    elif case == "ramp":
        end = x + uniform(0.95, 1.28)
        height = uniform(0.14, 0.22)
        box = Box(
            end + 0.34, side * width * 0.72, 0.12, 0.09, height, height + 0.46, "hazard_planter"
        )
        spec.update(height=height, feature_end_x=end, boxes=(box,))
    elif case == "curb":
        first = x - uniform(0.70, 0.82)
        spec.update(
            height=uniform(0.071, 0.106),
            seams=((first, first + uniform(0.095, 0.15), uniform(0.022, 0.038)),),
        )
    elif case == "pedestrian":
        onset = uniform(2.15, 2.55)
        spec.update(
            feature_x=x + 0.15,
            feature_end_x=x + 0.15,
            half_width=1.05,
            release_time=uniform(7.4, 9.0),
            crossing_side=side,
            loss_interval=(onset, onset + uniform(1.55, 1.95)),
            boxes=(Box(x + 0.15, 0.94, 0.11, 0.12, 0.0, 0.76, "hazard_crosswalk_post"),),
        )
    elif case == "edge":
        lip = uniform(2.40, 2.80)
        first = uniform(0.67, 0.91)
        spec.update(
            feature_x=lip,
            feature_end_x=lip,
            height=0.40,
            goal=(lip + 1.03, 0.0),
            seams=((first, first + uniform(0.12, 0.19), uniform(0.017, 0.032)),),
        )
    return replace(source, **spec)


def faults_for(case, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, BASES.index(case), 871521]))
    onset = float(rng.uniform(0.75, 1.45))
    left = int(rng.choice([3, 13]))
    return dict(
        latency_frames=DELAY[case],
        patch_start_s=onset,
        patch_end_s=onset + float(rng.uniform(2.7, 4.0)),
        patch_x0=left,
        patch_x1=left + int(rng.integers(4, 8)),
        patch_y0=4,
        patch_y1=11,
    )


def crossing_y(rows, x):
    for r in rows:
        if r["input_x"] < x <= r["x"]:
            frac = (x - r["input_x"]) / (r["x"] - r["input_x"])
            return r["input_y"] + frac * (r["y"] - r["input_y"])
    return None


class TransferEnv(StressEnv):
    def additional_checks(self, rows):
        s = self.scene
        checks = {}
        if s.case == "threshold":
            south, north = s.boxes[:2]
            ys = [crossing_y(rows, x) for x in (s.feature_x, s.feature_end_x)]
            checks["passed_between_door_jambs"] = all(
                y is not None and south.y + south.hy <= y <= north.y - north.hy for y in ys
            )
        if s.case in ("curb", "edge"):
            x0, x1, _ = s.seams[0]
            ys = [crossing_y(rows, x) for x in (x0, x1)]
            checks["crossed_approach_joint"] = all(
                y is not None and abs(y) <= s.half_width for y in ys
            )
        if s.case == "pedestrian":
            m = episode_metrics("depth_loss", s, rows, self.origin)
            checks.update(
                {
                    k: v
                    for k, v in m["checks"].items()
                    if k not in ("no_fall", "no_collision", "reached_goal")
                }
            )
            start, end = s.loss_interval
            outage = [r for r in rows if start <= r["input_t"] < end]
            checks["no_stale_valid_during_outage"] = bool(outage) and all(
                r["input_valid_fraction"] == 0.0 for r in outage
            )
        return checks
