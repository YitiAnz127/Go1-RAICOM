"""Ground collision geometry, evaluation truth and a body-mounted depth camera.

World axes are x forward, y left, z up. Terrain and people use geom group 5.
Only DepthCamera outputs are intended as exteroception for the controller.
"""

from dataclasses import dataclass
from math import cos, pi, sin, tan
from typing import NamedTuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

CASES = ("indoor", "threshold", "sidewalk", "ramp", "curb", "pedestrian", "edge", "depth_loss")
SECTOR_DEGREES = np.array([34.0, 17.0, 0.0, -17.0, -34.0])
MAX_DEPTH = 4.0
MIN_DEPTH = 0.20


class Box(NamedTuple):
    x: float
    y: float
    hx: float
    hy: float
    z0: float
    z1: float
    name: str


def _vec(values):
    return " ".join(f"{float(v):.8g}" for v in values)


def _geom(parent, name, kind, pos, size, rgba, **attrs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=kind,
        pos=_vec(pos),
        size=_vec(size),
        rgba=rgba,
        group="5",
        contype="1",
        conaffinity="1",
        friction=".85 .01 .001",
        **attrs,
    )


@dataclass
class Scene:
    case: str
    start: tuple
    goal: tuple
    heading: float
    feature_x: float
    feature_end_x: float
    half_width: float
    height: float
    boxes: tuple
    release_time: float
    crossing_side: float
    loss_interval: object
    heldout: bool
    seams: tuple
    friction: float

    @property
    def edge_x(self):
        return self.feature_x if self.case == "edge" else None

    def floor_height(self, x, y):
        """Height of the physical load-bearing surface, excluding furniture."""
        x, y = np.broadcast_arrays(x, y)
        h = np.zeros_like(x, dtype=float)
        if self.case == "threshold":
            h = np.where((x >= self.feature_x) & (x <= self.feature_end_x), self.height, h)
        elif self.case == "ramp":
            h = self.height * np.clip(
                (x - self.feature_x) / (self.feature_end_x - self.feature_x), 0.0, 1.0
            )
        elif self.case == "curb":
            h = np.where(x >= self.feature_x, self.height, h)
        elif self.case == "edge":
            h = np.where(x > self.feature_x, -self.height, h)
        for start, end, rise in self.seams:
            h = np.where((x >= start) & (x <= end), h + rise, h)
        if self.case in ("sidewalk", "ramp", "curb", "edge", "depth_loss"):
            h = np.where(np.abs(y) <= self.half_width, h, -0.40 if self.case == "edge" else -0.16)
        return float(h) if h.ndim == 0 else h

    def pedestrian_y(self, t):
        """Human approaches the crossing, pauses, then exits on the other side."""
        u = np.clip(t / 1.7, 0.0, 1.0)
        approach = 1.20 * (1 - u * u * (3 - 2 * u))
        v = np.clip((t - self.release_time) / 1.8, 0.0, 1.0)
        return self.crossing_side * float(approach - 1.55 * v * v * (3 - 2 * v))

    def pedestrian_xy(self, t):
        return (self.feature_x, self.pedestrian_y(t)) if self.case == "pedestrian" else None

    def update(self, model, data, t):
        """Update kinematic pedestrian before mj_forward or the next physics step."""
        xy = self.pedestrian_xy(t)
        if xy is not None:
            mid = int(model.body_mocapid[model.body("person_body").id])
            data.mocap_pos[mid] = (*xy, self.floor_height(*xy))

    def install(self, xml_root):
        """Add the scene before MuJoCo compilation. Accept an Element or ElementTree."""
        root = xml_root.getroot() if isinstance(xml_root, ET.ElementTree) else xml_root
        world = root.find("worldbody")
        for old in list(world.findall("geom")):
            if old.get("name") == "floor" or old.get("type") == "plane":
                world.remove(old)
        outdoor = self.case in ("sidewalk", "ramp", "curb", "edge", "depth_loss")
        base_z = (-0.40 if self.case == "edge" else -0.16) if outdoor else 0.0
        _geom(
            world,
            "floor",
            "plane",
            (0, 0, base_z),
            (0, 0, 0.05),
            ".43 .49 .45 1" if outdoor else ".70 .67 .61 1",
        )

        def slab(name, a, b, z_bottom, z_top, color=".68 .69 .66 1"):
            _geom(
                world,
                name,
                "box",
                ((a + b) / 2, 0, (z_bottom + z_top) / 2),
                ((b - a) / 2, self.half_width, (z_top - z_bottom) / 2),
                color,
            )

        if outdoor:
            right = self.feature_x if self.case == "edge" else 10.0
            slab("terrain_walkway", -5.0, right, base_z - 0.04, 0.0)
        if self.case == "threshold":
            slab(
                "terrain_threshold",
                self.feature_x,
                self.feature_end_x,
                -0.008,
                self.height,
                ".53 .35 .19 1",
            )
        elif self.case == "curb":
            slab("terrain_curb", self.feature_x, 10.0, -0.009, self.height)
        elif self.case == "ramp":
            # A tilted solid box with an exact top from (x0,0) to (x1,height).
            a, b, h = self.feature_x, self.feature_end_x, self.height
            angle = np.arctan2(h, b - a)
            thick = 0.023
            _geom(
                world,
                "terrain_ramp",
                "box",
                ((a + b) / 2 + thick * sin(angle), 0, h / 2 - thick * cos(angle)),
                (np.hypot(b - a, h) / 2, self.half_width, thick),
                ".62 .64 .60 1",
                quat=_vec([cos(angle / 2), 0, -sin(angle / 2), 0]),
            )
            slab("terrain_ramp_top", b, 10.0, -0.01, h)
        for i, (a, b, rise) in enumerate(self.seams):
            slab(f"terrain_joint_{i}", a, b, -0.003, rise, ".60 .61 .59 1")
        # Higher contact priority matters: equal priority takes max(foot, floor)
        # friction and would erase the low-friction ground randomization.
        for g in world.findall("geom"):
            if g.get("name", "").startswith("terrain_") or g.get("name") == "floor":
                g.set("priority", "1")
                g.set("solref", ".005 1")
                g.set("friction", _vec((self.friction, 0.01, 0.01)))
        for x, y, hx, hy, lo, hi, name in self.boxes:
            color = ".44 .32 .23 1" if "chair" in name else ".27 .37 .42 1"
            _geom(world, name, "box", (x, y, (lo + hi) / 2), (hx, hy, (hi - lo) / 2), color)
        if self.case == "pedestrian":
            x, y = self.pedestrian_xy(0.0)
            person = ET.SubElement(
                world, "body", name="person_body", mocap="true", pos=_vec((x, y, 0))
            )
            for side, tag in ((-0.09, "r"), (0.09, "l")):
                _geom(
                    person,
                    f"person_leg_{tag}",
                    "capsule",
                    (0, side, 0.40),
                    (0.075, 0.32),
                    ".22 .26 .34 1",
                )
            _geom(person, "person_torso", "capsule", (0, 0, 1.05), (0.19, 0.20), ".63 .33 .17 1")
            _geom(person, "person_head", "sphere", (0, 0, 1.57), (0.12,), ".69 .49 .34 1")
        if root.find(".//camera[@name='depth_camera']") is None:
            raise ValueError("Mount depth_camera on the Go1 trunk before installing the scene")

    def truth(self, x, y, yaw, t):
        """Supervision only. Robot-width swaths to 1.45 m, image-left sector first."""
        a = yaw + np.radians(SECTOR_DEGREES)[:, None, None]
        ds = np.linspace(0.12, 1.45, 41)[None, :, None]
        side = np.array([-0.15, 0, 0.15])[None, None, :]
        xx = x + ds * np.cos(a) - side * np.sin(a)
        yy = y + ds * np.sin(a) + side * np.cos(a)
        z = self.floor_height(xx, yy)
        here = self.floor_height(x, y)
        # A 6 cm threshold can fall between samples along an oblique approach;
        # make_scene uses a minimum threshold width of 8 cm.
        prev = np.concatenate((np.full_like(z[:, :1, :], here), z[:, :-1, :]), axis=1)
        fall = np.maximum(prev - z, here - z)
        urgency = np.clip((1.58 - ds) / 1.20, 0.10, 1.0)
        drop = (urgency * np.clip((fall - 0.065) / 0.07, 0, 1)).max(axis=(1, 2))
        # A single step or a distributed grade both increase requested clearance.
        rise = np.maximum(z - here, 0)
        lift = (urgency * np.clip(rise / 0.09, 0, 1)).max(axis=(1, 2))
        blocked = np.zeros_like(z, dtype=bool)
        for cx, cy, hx, hy, z0, z1, _ in self.boxes:
            if z0 < here + 0.58 and z1 > here + 0.037:
                blocked |= (np.abs(xx - cx) <= hx) & (np.abs(yy - cy) <= hy)
        obstacle = (urgency * blocked).max(axis=(1, 2))
        person = np.zeros(5)
        xy = self.pedestrian_xy(t)
        if xy is not None:
            person = (urgency * ((xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= 0.215**2)).max(
                axis=(1, 2)
            )
        free = 1 - np.maximum.reduce((obstacle, drop, person))
        return {
            k: v.astype(np.float32)
            for k, v in (("free", free), ("lift", lift), ("drop", drop), ("person", person))
        }


def make_scene(case, seed, heldout=False):
    """Seeded geometry with independent held-out variation in size and placement."""
    if case not in CASES:
        raise ValueError(f"Unknown scene {case!r}; choose one of {CASES}")
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), CASES.index(case), int(heldout)])
    )
    feature = rng.uniform(1.32, 1.75) if heldout else rng.uniform(1.08, 1.53)
    width = rng.uniform(0.58, 0.78) if heldout else rng.uniform(0.72, 1.0)
    side = float(rng.choice([-1, 1]))
    end = feature
    height = 0.0
    boxes = []

    def seat(x, y, hx, hy, lo, top, kind):
        boxes.append(Box(x, y, hx, hy, lo, top, f"hazard_{kind}_top"))
        for n, (dx, dy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            boxes.append(
                Box(
                    x + dx * (hx - 0.025),
                    y + dy * (hy - 0.025),
                    0.024,
                    0.024,
                    0.0,
                    lo,
                    f"hazard_{kind}_leg{n}",
                )
            )
        if kind == "chair":
            boxes.append(Box(x + hx - 0.024, y, 0.024, hy, top, top + 0.32, "hazard_chair_back"))

    if case == "indoor":
        width = 1.38
        seat(feature, side * rng.uniform(0.21, 0.40), 0.23, 0.24, 0.37, 0.42, "chair")
        seat(feature + 1.00, -side * rng.uniform(0.62, 0.83), 0.39, 0.35, 0.60, 0.66, "table")
        end = feature + 0.34
    elif case == "threshold":
        end = feature + rng.uniform(0.08, 0.15)
        height = rng.uniform(0.045, 0.065) if heldout else rng.uniform(0.025, 0.057)
        width = 1.20
        for s in (-1, 1):
            boxes.append(
                Box(feature + 0.025, s * 1.20, 0.06, 0.16, 0, 1.65, f"hazard_post_{int(s)}")
            )
    elif case == "ramp":
        end = feature + rng.uniform(0.85, 1.20)
        height = rng.uniform(0.12, 0.17) if heldout else rng.uniform(0.075, 0.14)
    elif case == "curb":
        height = rng.uniform(0.055, 0.075) if heldout else rng.uniform(0.030, 0.065)
    elif case == "edge":
        height = 0.40
    elif case == "sidewalk":
        # Street furniture off the centreline leaves one safe side within the curb.
        boxes.append(Box(feature, side * width * 0.64, 0.13, 0.11, 0, 0.72, "hazard_bollard"))
        end = feature + 0.13
    seams = []
    if case in ("sidewalk", "depth_loss"):
        # Raised paving joints of varied widths, all collision-bearing surfaces.
        for a in np.linspace(0.38, 3.20, 7) + rng.uniform(-0.075, 0.075, 7):
            seams.append(
                (float(a), float(a + rng.uniform(0.05, 0.16)), float(rng.uniform(0.005, 0.015)))
            )
        if case == "sidewalk":
            end = seams[-1][1]
        if case == "depth_loss":
            boxes.append(
                Box(2.62, -side * (width + 0.25), 0.09, 0.09, -0.16, 0.95, "hazard_post_verge")
            )
    friction = (
        rng.uniform(0.40, 0.95)
        if case in ("sidewalk", "curb", "ramp", "edge", "depth_loss")
        else rng.uniform(0.73, 1.0)
    )
    start = (0.0, float(rng.uniform(-0.045, 0.045)))
    goal = (float(rng.uniform(3.2, 3.6)), float(rng.uniform(-0.14, 0.14)))
    loss_start = float(rng.uniform(1.6, 2.45))
    loss_interval = (
        (loss_start, loss_start + float(rng.uniform(1.4, 2.0))) if case == "depth_loss" else None
    )
    return Scene(
        case,
        start,
        goal,
        float(rng.uniform(-0.05, 0.05)),
        float(feature),
        float(end),
        float(width),
        float(height),
        tuple(boxes),
        float(rng.uniform(6.0, 8.0)),
        side,
        loss_interval,
        bool(heldout),
        tuple(seams),
        float(friction),
    )


class DepthCamera:
    """Sparse 24 by 12 rectified pinhole grid. In metres along the optical axis."""

    width, height = 24, 12

    def __init__(self, model, data, scene, rng):
        self.model, self.data, self.scene = model, data, scene
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.cam_id = model.camera("depth_camera").id
        xx = (2 * (np.arange(self.width) + 0.5) / self.width - 1) * tan(np.radians(87.0) / 2)
        yy = (1 - 2 * (np.arange(self.height) + 0.5) / self.height) * tan(
            np.radians(model.cam_fovy[self.cam_id]) / 2
        )
        u, v = np.meshgrid(xx, yy)
        rays = np.stack((u, v, -np.ones_like(u)), axis=-1).reshape(-1, 3)
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        self.axial = -self.rays[:, 2]
        self.groups = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
        self.ids = np.empty(len(rays), dtype=np.int32)
        self.distance = np.empty(len(rays))

    def capture(self, t=None, corrupt=True):
        """Call after scene.update and mj_forward. Missing pixels have zero depth."""
        if t is None:
            t = self.data.time
        rot = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        directions = np.ascontiguousarray(self.rays @ rot.T)
        # Scalar nearest-hit queries retain thin, wide obstacles near the camera.
        # MuJoCo 3.3.7's multi-ray broad phase missed some of these intersections.
        origin = self.data.cam_xpos[self.cam_id]
        for i, direction in enumerate(directions):
            self.distance[i] = mujoco.mj_ray(
                self.model, self.data, origin, direction, self.groups, 1, -1, self.ids[i : i + 1]
            )
        depth = (self.distance * self.axial).reshape(self.height, self.width)
        valid = (depth >= MIN_DEPTH) & (depth <= MAX_DEPTH)
        if corrupt:
            rng = self.rng
            outdoor = self.scene.case in ("sidewalk", "ramp", "curb", "edge", "depth_loss")
            valid &= rng.random(depth.shape) > (0.025 if outdoor else 0.007)
            if outdoor and rng.random() < (0.20 if self.scene.heldout else 0.14):
                # A patch of missing stereo correspondence under glare.
                h = int(rng.integers(2, 8))
                w = int(rng.integers(3, 13))
                r = int(rng.integers(0, self.height - h + 1))
                c = int(rng.integers(0, self.width - w + 1))
                valid[r : r + h, c : c + w] = False
            interval = self.scene.loss_interval
            if interval is not None:
                # Local saturated stripe around the full-frame glare event.
                if interval[0] - 0.60 <= t < interval[1] + 0.55:
                    edge = 0 if self.scene.crossing_side < 0 else self.width - 7
                    valid[2:11, edge : edge + 7] = False
                if interval[0] <= t < interval[1]:
                    valid[:] = False
            depth = np.round(
                depth + rng.normal(0.0, 0.002 + 0.0015 * np.maximum(depth, 0.0) ** 2), 3
            )
            depth = np.clip(depth, MIN_DEPTH, MAX_DEPTH)
        return np.where(valid, depth, 0.0).astype(np.float32), valid

    @staticmethod
    def features(depth, valid):
        """4x6 blocks, each with valid-depth p20/4, p80/4 and valid fraction."""
        d = np.asarray(depth).reshape(4, 3, 6, 4).transpose(0, 2, 1, 3).reshape(24, 12)
        m = np.asarray(valid, dtype=bool).reshape(4, 3, 6, 4).transpose(0, 2, 1, 3).reshape(24, 12)
        # Sort once and compute quantiles without warnings for empty blocks.
        ordered = np.sort(np.where(m, d, 0.0), axis=1)
        n = m.sum(axis=1)
        values = []
        for p in (0.2, 0.8):
            idx = np.minimum(11, 12 - n + p * np.maximum(n - 1, 0))
            lo = np.floor(idx).astype(int)
            hi = np.ceil(idx).astype(int)
            row = np.arange(24)
            q = ordered[row, lo] + (idx - lo) * (ordered[row, hi] - ordered[row, lo])
            values.append(q / MAX_DEPTH)
        return np.column_stack((*values, n / 12.0)).astype(np.float32).ravel()
