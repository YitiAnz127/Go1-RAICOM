"""Contact-enabled MuJoCo excerpts of the RAICOM motion course."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from course_rules import is_top_contact
from inspection_env import VENDOR
from vendor.weeble.eval.sim import Simulator

KINDS = ("baffle", "stairs", "bar_start", "bar_finish", "dock")
RISERS = (0.032, 0.054, 0.076)
BAR_HEIGHTS = (0.024, 0.041, 0.060)
FOOT_NAMES = ("FR", "FL", "RR", "RL")
FOOT_RADIUS = 0.023


@dataclass(frozen=True)
class CourseTrial:
    kind: str
    level: int
    side: int
    friction: float
    payload_kg: float
    start_y: float
    start_yaw: float


@dataclass(frozen=True)
class SceneGeometry:
    height: float
    outer: float
    tread: float
    turn: bool
    bar_x: float = 0.0


@dataclass(frozen=True)
class Layout:
    # Waypoints in world coordinates. The last one is a stop target.
    route: tuple
    entry_x: float
    exit_axis: int
    exit_plane: float
    exit_yaw: float
    dock_half: tuple = (0.25, 0.35)
    stair_halves: tuple = ()
    riser: float = 0.0
    bar_x: float = 0.81
    bar_height: float = 0.0


def sample_course(rng, kind=None, level=None, side=None):
    kind = kind or str(rng.choice(KINDS))
    level = int(rng.choice(3, p=(0.48, 0.37, 0.15))) if level is None else level
    side = int(rng.choice((-1, 1))) if side is None else side
    payload = rng.uniform(0.0, 0.72)
    return CourseTrial(
        kind, level, side, float(rng.uniform(0.54, 1.10)), float(payload),
        float(rng.uniform(-0.11, 0.11)), float(rng.uniform(-0.19, 0.19)),
    )


def panel(split):
    seeds = {"validation": 260912, "test": 261210}
    rng = np.random.default_rng(seeds[split])
    return [
        sample_course(rng, kind, level, (-1, 1)[i % 2])
        for kind in KINDS
        for level in range(3)
        for i in range(2 if split == "validation" else 4)
    ]


def add_box(world, name, position, half_size, rgba, *, contact=True):
    return ET.SubElement(world, "geom", {
        "name": name, "type": "box",
        "pos": " ".join(map(str, position)),
        "size": " ".join(map(str, half_size)),
        "rgba": rgba, "contype": "1" if contact else "0",
        "conaffinity": "2" if contact else "0", "condim": "3",
        "priority": "1", "friction": "0.7 0.005 0.0001",
    })


def baffle_layout(world, level, side):
    half_width = (0.70, 0.65, 0.61)[level]
    slit = 0.02 + 0.015 * level
    marker = (half_width + slit) / 2.0
    panel_half = (half_width + slit) / 2.0
    inward_center = (half_width - slit) / 2.0
    for i, sign in enumerate((1, -1)):
        add_box(world, f"baffle_wall_{i}", (1.10, sign * (half_width + 0.018), 0.16),
                (1.10, 0.018, 0.16), "0.45 0.47 0.50 1")
        add_box(world, f"baffle_panel_{i}", ((0.46, 1.41)[i], -side * sign * inward_center, 0.16),
                (0.022, panel_half, 0.16), "0.60 0.62 0.65 1")
    y = side * marker
    return Layout(
        ((0.12, y), (0.80, y), (1.03, -y), (1.78, -y), (2.10, 0.0)),
        0.02, 0, 1.78, 0.0,
    )


def stair_layout(world, level, side, geometry=None):
    riser = geometry.height if geometry else RISERS[level]
    outer = geometry.outer if geometry else (0.62, 0.56, 0.51)[level]
    tread = geometry.tread if geometry else 0.13
    turn = geometry.turn if geometry else level > 0
    stair_halves = (outer, outer - tread, outer - 2 * tread)
    center_x = 1.05
    for i, half in enumerate(stair_halves, start=1):
        add_box(world, f"stair_{i}", (center_x, 0.0, riser * (i - 0.5)),
                (half, half, riser * 0.5), "0.25 0.25 0.28 1")
    if not turn:
        exit_plane = center_x + outer + 0.07
        return Layout(((center_x + outer + 0.43, 0.0),), center_x - outer,
                      0, exit_plane, 0.0, stair_halves=stair_halves, riser=riser)
    exit_plane = outer + 0.07
    return Layout(((center_x, 0.0), (center_x, side * (outer + 0.41))),
                  center_x - outer, 1, exit_plane, side * np.pi / 2,
                  stair_halves=stair_halves, riser=riser)


def bar_layout(world, kind, level, geometry=None):
    x = geometry.bar_x if geometry else 0.75 if kind == "bar_start" else 0.94
    height = geometry.height if geometry else BAR_HEIGHTS[level]
    add_box(world, "bar", (x, 0.0, height * 0.5), (0.019, 0.56, height * 0.5),
            "0.70 0.70 0.74 1")
    return Layout(((x + 0.66, 0.0),), x - 0.34, 0, x + 0.075, 0.0, bar_x=x, bar_height=height)


def dock_layout(world, level):
    half = ((0.273, 0.36), (0.25, 0.35), (0.236, 0.32))[level]
    add_box(world, "blue_zone", (1.08, 0.0, 0.0005), (*half, 0.0005),
            "0.03 0.26 0.66 1", contact=False)
    return Layout(((1.08, 0.0),), 0.0, 0, 0.0, 0.0, dock_half=half)


def make_scene(kind, level, side, geometry=None):
    xml = ET.parse(VENDOR / "assets/go1/walk.xml").getroot()
    world = xml.find("worldbody")
    trunk = world.find("body")
    for body in trunk.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                body.remove(geom)
            else:
                geom.attrib.update(contype="2", conaffinity="0", condim="3")
    # Preserve the model's explicit inertials. A small front fixture approximates
    # the collision envelope of a gripper mount in the carried trials.
    fixture = add_box(trunk, "fixture", (0.215, 0, 0.055), (0.08, 0.092, 0.041),
                      "0.22 0.26 0.30 1")
    fixture.attrib.update(contype="2", conaffinity="0", mass="0")
    asset = xml.find("asset")
    for mesh in asset.findall("mesh"):
        asset.remove(mesh)
    xml.find(".//geom[@name='floor']").set("conaffinity", "2")
    if kind == "baffle":
        layout = baffle_layout(world, level, side)
    elif kind == "stairs":
        layout = stair_layout(world, level, side, geometry)
    elif kind.startswith("bar"):
        layout = bar_layout(world, kind, level, geometry)
    else:
        layout = dock_layout(world, level)
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), layout


class ContactSimulator(Simulator):
    """Capture transient contacts at each MuJoCo substep."""

    def __init__(self, policy, model):
        super().__init__(policy, model=model)
        self.feet = {model.geom(name).id: i for i, name in enumerate(FOOT_NAMES)}
        self.feet_ids = list(self.feet)
        self.trunk_geoms = set(np.flatnonzero(model.geom_bodyid == model.body("trunk").id))
        self.surfaces = self._named_geoms("floor", "stair_")
        self.stairs = {
            geom: (int(name[-1]), float(model.geom_pos[geom, 2] + model.geom_size[geom, 2]))
            for geom, name in self.surfaces.items() if name.startswith("stair_")
        }
        self.baffles = self._named_geoms("baffle_")
        self.bars = self._named_geoms("bar")
        self.air_ticks = 0
        self.command_limits = None
        self.limit_clips = 0
        self.monitor_limits = False
        self.guard_profile = None

    def enable_go1_limits(self):
        from go1_limits import limits_for
        self.command_limits = limits_for(self.model)

    def start_limit_audit(self):
        from go1_limits import hardware
        self.enable_go1_limits()
        self.monitor_limits = True
        self.max_rate = np.asarray(hardware()["velocity_limits_rad_s"])
        self.max_effort = np.asarray(hardware()["effort_limits_nm"])
        self.peak_rate = self.peak_effort = 0.
        self.angle_excess = self.rate_excess = self.audit_steps = 0

    def audit_substep(self):
        rates = float(np.max(np.abs(self.data.qvel[6:]) / self.max_rate))
        effort = float(np.max(np.abs(self.data.actuator_force) / self.max_effort))
        self.peak_rate = max(self.peak_rate, rates)
        self.peak_effort = max(self.peak_effort, effort)
        self.rate_excess += int(rates > 1.00001)
        q = self.data.qpos[7:]
        self.angle_excess += int(np.any((q < self.command_limits[:,0]) | (q > self.command_limits[:,1])))
        self.audit_steps += 1

    def configure_servo(self, profile):
        self.guard_profile = profile
        self.model.opt.timestep = profile["dt"]
        self.model.opt.iterations = profile["iterations"]
        self.n_substeps = round(self.spec["control_dt"] / profile["dt"])
        self.motor_rate = self.model.actuator_gainprm[:,0]

    def guard_substep(self, held):
        p = self.guard_profile
        q = self.data.qpos[7:]
        velocity = self.data.qvel[6:]
        lower, upper = self.command_limits.T
        # Decrease outward torques as the joint approaches its stopping envelope.
        rate = self.max_rate * p["fraction"]
        braking = p["brake"]
        corrected = held - braking * (velocity - np.clip(velocity,-rate,rate)) / self.motor_rate
        if p["margin"] > 0.0:
            future = q + p["lead"]*velocity
            bounded = np.clip(future,lower+p["margin"],upper-p["margin"])
            corrected -= p["spring"]*(future-bounded)
        self.data.ctrl[:] = np.clip(corrected,lower,upper)

    def _named_geoms(self, *prefixes):
        return {
            i: self.model.geom(i).name for i in range(self.model.ngeom)
            if self.model.geom(i).name.startswith(prefixes)
        }

    def physics_step(self):
        if self.command_limits is not None:
            target = np.clip(self.data.ctrl, *self.command_limits.T)
            self.limit_clips += int(np.count_nonzero(np.abs(target-self.data.ctrl)>1e-7))
            self.data.ctrl[:] = target
        self.second_feet = set()
        self.top_feet = set()
        self.contact_levels = np.full(4, -1, dtype=np.int8)
        self.touched_baffles = set()
        self.touched_bars = set()
        self.hard_floor = False
        self.leg_floor = False
        self.body_stair = False
        self.airborne = False
        if self.guard_profile is not None:
            held = self.data.ctrl.copy()
        for _ in range(self.n_substeps):
            if self.guard_profile is not None:
                self.guard_substep(held)
            mujoco.mj_step(self.model, self.data)
            if getattr(self,"motion_probe",None) is not None:
                self.motion_probe.substep()
            if self.monitor_limits:
                self.audit_substep()
            grounded = False
            for contact in self.data.contact:
                if contact.efc_address < 0:
                    continue
                a, b = int(contact.geom1), int(contact.geom2)
                for geom, robot_geom, normal_sign in ((a, b, 1), (b, a, -1)):
                    if geom in self.surfaces:
                        if robot_geom in self.feet:
                            grounded = True
                            foot = self.feet[robot_geom]
                            if geom in self.stairs:
                                level, top = self.stairs[geom]
                                if is_top_contact(top, contact.pos[2], contact.frame[2] * normal_sign):
                                    self.contact_levels[foot] = max(self.contact_levels[foot], level)
                                    if level == 2:
                                        self.second_feet.add(foot)
                                    elif level == 3:
                                        self.top_feet.add(foot)
                            else:
                                self.contact_levels[foot] = max(self.contact_levels[foot], 0)
                        elif geom in self.stairs:
                            self.body_stair = True
                        elif robot_geom in self.trunk_geoms:
                            self.hard_floor = True
                        else:
                            self.leg_floor = True
                    elif geom in self.baffles:
                        self.touched_baffles.add(geom)
                    elif geom in self.bars:
                        self.touched_bars.add(geom)
            self.air_ticks = 0 if grounded else self.air_ticks + 1
            self.airborne |= self.air_ticks >= 5
