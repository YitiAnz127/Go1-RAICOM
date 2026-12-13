"""RAICOM contact bench. Prescribed fingertip paths and two unconstrained solids."""

from functools import lru_cache

import mujoco
import numpy as np


OBJECTS = ("sphere", "box", "pyramid", "cylinder")
PICKUP = np.array([0.0, 0.0])
TRANSFER_RETURN = np.array([0.32, -0.08])
TRANSFER_PICKUP = np.array([0.32, 0.08])
DESTINATIONS = (np.array([0.64, 0.17]), np.array([0.64, -0.17]))
TABLE_Z = 0.12
PAD = 0.008
EDGE = 0.067
HEIGHT = EDGE * np.sqrt(2 / 3)
APOTHEM = EDGE / np.sqrt(12)
ANGLES = np.arange(3) * 2 * np.pi / 3
NORMALS = np.column_stack([np.cos(ANGLES), np.sin(ANGLES)])
BOX_ANGLES = np.array([0.0, 0.75 * np.pi, 1.25 * np.pi])
BOX_NORMALS = np.column_stack([np.cos(BOX_ANGLES), np.sin(BOX_ANGLES)])


def vector(values):
    return " ".join(f"{v:.9g}" for v in values)


@lru_cache(maxsize=12)
def build_bench(first, second):
    assert first != second
    base = np.column_stack([-2 * APOTHEM * NORMALS, np.zeros(3)])
    vertices = np.vstack([base, [0, 0, HEIGHT]])
    parts = [
        '<mujoco model="RAICOM contact transfer bench">',
        '<option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="18" iterations="30"/>',
        '<default><geom condim="6" friction="1.3 .008 .001" solref=".008 1" solimp=".96 .995 .001"/></default>',
        f'<asset><mesh name="tetra" vertex="{vector(vertices.ravel())}"/></asset>',
        '<worldbody><geom type="plane" size="1 1 .01"/>',
    ]
    tables = [
        ("source", PICKUP, (0.108, 0.106)),
        ("exchange", np.array([0.32, 0]), (0.110, 0.165)),
        ("one", DESTINATIONS[0], (0.088, 0.088)),
        ("two", DESTINATIONS[1], (0.088, 0.088)),
    ]
    for name, position, half in tables:
        parts.append(
            f'<geom name="{name}" type="box" size="{vector([*half, TABLE_Z / 2])}" '
            f'pos="{vector([*position, TABLE_Z / 2])}"/>'
        )
    objects = {
        "pyramid": 'type="mesh" mesh="tetra"',
        "box": 'type="box" size=".024 .024 .025"',
        "cylinder": 'type="cylinder" size=".025 .025"',
        "sphere": 'type="sphere" size=".025"',
    }
    for idx, (kind, origin) in enumerate(((first, PICKUP), (second, TRANSFER_PICKUP))):
        offset = 0.0 if kind == "pyramid" else 0.025
        parts.append(
            f'<body name="part{idx}" pos="{vector([*origin, TABLE_Z + offset + .0001])}">'
            f'<freejoint/><geom name="cargo{idx}" {objects[kind]} mass=".042"/></body>'
        )
    motors = []
    for i in range(3):
        parts.append(f'<body name="finger{i}" gravcomp="1">')
        for j, axis in enumerate(np.eye(3)):
            name = f"pad_{i}_{j}"
            parts.append(f'<joint name="{name}" type="slide" axis="{vector(axis)}"/>')
            motors.append(f'<position joint="{name}" kp="6000" kv="40" forcerange="-18 18"/>')
        parts.append(
            f'<geom name="pad{i}" type="sphere" mass=".065" size="{PAD}" friction="1.7 .01 .002"/></body>'
        )
    parts.extend(["</worldbody><actuator>", *motors, "</actuator></mujoco>"])
    return mujoco.MjModel.from_xml_string("".join(parts))


class TransferBench:
    def __init__(self, first, second, rng, scatter=0.001, legacy=False):
        self.model = build_bench(first, second)
        self.data = mujoco.MjData(self.model)
        self.kinds = (first, second)
        self.legacy = legacy
        self.jitter = rng.uniform(-scatter, scatter, size=(2, 2))
        self.data.qpos[0:2] += rng.uniform(-0.004, 0.004, 2)
        self.data.qpos[7:9] += rng.uniform(-0.004, 0.004, 2)
        self.data.ctrl[:] = np.column_stack([PICKUP + NORMALS * 0.06, np.full(3, 0.40)]).ravel()
        self.data.qpos[14:] = self.data.ctrl
        mujoco.mj_step(self.model, self.data, nstep=100)
        self.pads = {self.model.geom(f"pad{i}").id for i in range(3)}
        for _ in range(0 if legacy else 6):
            if self.on_table(0, "source") and self.on_table(1, "exchange"):
                break
            mujoco.mj_step(self.model, self.data, nstep=25)

    def touches(self, index, others):
        part = self.model.geom(f"cargo{index}").id
        return {
            int(other)
            for contact in self.data.contact
            if contact.efc_address >= 0
            for target, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1))
            if target == part and other in others
        }

    def move(self, target, seconds):
        start = self.data.ctrl.copy()
        target = target.ravel()
        count = round(seconds / self.model.opt.timestep)
        for tick in range(1, count + 1):
            t = tick / count
            self.data.ctrl[:] = start + (t * t * (3 - 2 * t)) * (target - start)
            mujoco.mj_step(self.model, self.data)

    def on_table(self, index, table):
        body = self.data.body(f"part{index}")
        geom = self.model.geom(table)
        centered = np.all(np.abs(body.xpos[:2] - geom.pos[:2]) < geom.size[:2])
        at_rest = np.linalg.norm(self.data.qvel[6 * index : 6 * index + 3]) < 0.015
        return bool(self.touches(index, {geom.id}) and centered and at_rest)

    def transfer(self, index, destination, table):
        kind = self.kinds[index]
        body = self.data.body(f"part{index}")
        xy = body.xpos[:2].copy() + self.jitter[index]
        if not self.on_table(index, ("source", "exchange")[index]):
            return {"shape": kind, "lift": False, "placed": False, "failure": "invalid_start"}
        opened = np.full(3, 0.068)
        normals = NORMALS
        height = 0.021
        closed = np.full(3, 0.025 + PAD - 0.0007)
        if kind == "pyramid":
            height = 0.011
            slope = APOTHEM / HEIGHT
            closed = np.full(3, APOTHEM - height * slope + PAD * np.sqrt(1 + slope * slope) - 0.0014)
        elif kind == "box":
            normals = BOX_NORMALS
            closed = (
                np.array([0.024 + PAD, 0.024 * np.sqrt(2) + PAD, 0.024 * np.sqrt(2) + PAD]) - 0.00075
            )

        def move_to(center, z, radii, seconds):
            target = np.column_stack([center + radii[:, None] * normals, np.full(3, TABLE_Z + z)])
            self.move(target, seconds)

        move_to(xy, 0.15, opened, 0.36)
        move_to(xy, height, opened, 0.32)
        move_to(xy, height, closed, 0.27)
        pinched = len(self.touches(index, self.pads))
        move_to(xy, height + 0.12, closed, 0.41)
        lift_height = float(body.xpos[2] - TABLE_Z)
        lift = lift_height > 0.085 and len(self.touches(index, self.pads)) >= 2
        move_to(destination, height + 0.12, closed, 0.75)
        carried = body.xpos[2] - TABLE_Z > 0.085 and len(self.touches(index, self.pads)) >= 2
        move_to(destination, height + 0.001, closed, 0.41)
        move_to(destination, height + 0.001, opened, 0.27)
        move_to(destination, 0.15, opened, 0.33)
        mujoco.mj_step(self.model, self.data, nstep=400)
        placed = self.on_table(index, table) and not self.touches(index, self.pads)
        settled_xy = body.xpos[:2].copy()
        mujoco.mj_step(self.model, self.data, nstep=300)
        placed = (
            placed and self.on_table(index, table) and np.linalg.norm(body.xpos[:2] - settled_xy) < 0.005
        )
        return {
            "shape": kind,
            "finger_contacts_before_lift": pinched,
            "lift": bool(lift),
            "lift_height_m": lift_height,
            "carried": bool(carried),
            "placed": bool(placed),
            "landing_xy_m": body.xpos[:2].tolist(),
        }

    def run(self, destination):
        first = self.transfer(0, TRANSFER_RETURN, "exchange")
        if self.legacy or (first["lift"] and first.get("carried") and first["placed"]):
            second = self.transfer(1, DESTINATIONS[destination], ("one", "two")[destination])
        else:
            second = {
                "shape": self.kinds[1],
                "failure": "exchange_unconfirmed",
                "lift": False,
                "placed": False,
            }
        stable = self.on_table(0, "exchange")
        warning = bool(np.any(self.data.warning.number) or not np.isfinite(self.data.qpos).all())
        completed = (
            not warning
            and stable
            and all(row["lift"] and row.get("carried") and row["placed"] for row in (first, second))
        )
        return {
            "first": first,
            "second": second,
            "return_persisted": stable,
            "numeric_failure": warning,
            "complete": bool(completed),
        }
