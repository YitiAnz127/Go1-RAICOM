"""Go1 contact physics and depth sensing for the Robot terrain benchmarks."""

from collections import deque
from functools import lru_cache
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from inspection_env import POLICY, ROOT, VENDOR
from go1_limits import hardware, limits_for
from vendor.weeble.eval.sim import Policy, Simulator

from go1_ground import acceptance, stress, transfer_panel, transfer_validation
from go1_ground.env import WalkEnv
from go1_ground.terrain import DepthCamera, make_scene

from go1_ground.policy import DEFAULT_MODEL as FROZEN
CAM_OFFSET = (0.25228, -0.00050, 0.11610)
CAM_TILT = np.deg2rad(20)
FEET = ("FR", "FL", "RR", "RL")


@lru_cache(maxsize=1)
def source():
    return Policy.load(POLICY.with_name("go1-walk-rough-s0.json"))


def scene_model(scene, *, compact=False):
    root = ET.parse(VENDOR / "assets/go1/walk.xml").getroot()
    for world in root.findall("worldbody"):
        for floor in world.findall("geom[@name='floor']"):
            world.remove(floor)
    trunk = root.find(".//body[@name='trunk']")
    for body in trunk.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                body.remove(geom)
            else:
                geom.attrib.update(contype="2", conaffinity="0", condim="3")
    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            asset.remove(mesh)
    ET.SubElement(
        trunk,
        "camera",
        name="depth_camera",
        fovy="58",
        pos=" ".join(map(str, CAM_OFFSET)),
        xyaxes=f"0 -1 0 {np.sin(CAM_TILT)} 0 {np.cos(CAM_TILT)}",
    )
    # Conservative proxy for the nose and the forward depth mount.
    ET.SubElement(
        trunk,
        "geom",
        name="head_envelope",
        type="box",
        mass="0",
        pos=".215 0 .055",
        size=".080 .085 .067",
        contype="2",
        conaffinity="0",
    )
    scene.install(root)
    if compact:
        # Training uses many independent copies. Only trim visual textures and
        # unused arena space, never the contacts, integration or sensor timing.
        for texture in root.findall(".//texture"):
            texture.attrib.update(width="8", height="8")
        ET.SubElement(root, "size", memory="512K")
    for geom in root.findall(".//geom[@group='5']"):
        if geom.get("contype") == "1":
            geom.set("conaffinity", "2")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Go1Plant(Simulator):
    dt = 0.02

    def __init__(
        self,
        scene,
        *,
        lift_gain=1.0,
        speed_gain=1.0,
        yaw_gain=1.0,
        brace=0.0,
        low_speed_bias=0.0,
        flat=False,
        integration_ms=4,
        bend_bias=0.0,
        hip_lift=0.85,
        velocity_damping=0.0,
        rate_guard=0.0,
        brake_at=0.78,
        slew_fraction=0.0,
    ):
        self.scene = scene
        self.lift_gain = lift_gain
        self.speed_gain = speed_gain
        self.yaw_gain = yaw_gain
        self.brace = brace
        self.low_speed_bias = low_speed_bias
        self.hip_lift = hip_lift
        self.bend_bias = bend_bias
        self.velocity_damping = velocity_damping
        self.rate_guard = rate_guard
        self.brake_at = brake_at
        self.slew_fraction = slew_fraction
        super().__init__(Policy.load(POLICY) if flat else source(), model=scene_model(scene))
        model = self.model
        if integration_ms not in (1, 2, 4):
            raise ValueError("Use 1, 2 or 4 ms integration")
        if integration_ms < 4:
            model.opt.timestep = integration_ms / 1000.0
            model.opt.iterations = 10
            self.n_substeps = 20 // integration_ms
        self.base = model.body("trunk").id
        self.foot_ids = [model.geom(n).id for n in FEET]
        self.foot_contacts = np.zeros(4, dtype=bool)
        self.foot_number = dict(zip(self.foot_ids, range(4)))
        self.hazards = {
            i for i in range(model.ngeom) if model.geom(i).name.startswith(("hazard_", "person_"))
        }
        self.robot_ids = {
            i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] == self.base
        }
        self.trunk_ids = {i for i in self.robot_ids if model.geom_bodyid[i] == self.base}
        spec = hardware()
        self.command_limits = limits_for(model)
        self.speed_limits = np.array(spec["velocity_limits_rad_s"])
        self.effort_limits = np.array(spec["effort_limits_nm"])
        self.reset_metrics()

    def reset_metrics(self):
        self.saturations = self.speed_exceeded = self.physics_steps = 0
        self.position_exceeded = self.effort_at_limit = 0
        self.q_min = np.full(12, np.inf)
        self.q_max = np.full(12, -np.inf)
        self.max_effort = self.max_speed = 0.0
        self.contact_names = set()
        self.foot_contacts.fill(False)
        self.last_target = self.default_pose.copy()

    def start(self, scene):
        self.reset_metrics()
        q = np.array(self.spec["default_qpos"])
        q[:2] = scene.start[:2]
        q[3:7] = (np.cos(scene.heading / 2), 0, 0, np.sin(scene.heading / 2))
        self.reset(qpos=q)
        for _ in range(15):
            self.step(0.0, 0.0)
        self.data.time = 0.0
        scene.update(self.model, self.data, 0.0)
        mujoco.mj_forward(self.model, self.data)

    def physics_step(self):
        self.collision = self.body_hit = False
        self.energy = 0.0
        self.foot_contacts.fill(False)
        bounded = np.clip(self.data.ctrl, *self.command_limits.T)
        self.saturations += int(np.count_nonzero(np.abs(bounded - self.data.ctrl) > 1e-7))
        if self.slew_fraction:
            margin = self.slew_fraction * self.dt * self.speed_limits
            bounded = self.last_target + np.clip(bounded - self.last_target, -margin, margin)
            self.last_target = bounded.copy()
        self.data.ctrl[:] = bounded
        for _ in range(self.n_substeps):
            self.scene.update(self.model, self.data, self.data.time)
            if getattr(self, "guard_profile", None) is not None:
                self.guard_substep(bounded)
            elif self.rate_guard:
                velocity = self.data.qvel[6:]
                excess = np.maximum(np.abs(velocity) - self.brake_at * self.speed_limits, 0)
                if np.any(excess):
                    braking = (
                        self.rate_guard * np.sign(velocity) * excess / self.model.actuator_gainprm[:, 0]
                    )
                    self.data.ctrl[:] = np.clip(bounded - braking, *self.command_limits.T)
                else:
                    self.data.ctrl[:] = bounded
            mujoco.mj_step(self.model, self.data)
            if getattr(self,"motion_probe",None) is not None and not getattr(self,"warming",False):
                self.motion_probe.substep()
            self.physics_steps += 1
            # Observe actual joints at each physics substep, independently of command clipping.
            q = self.data.qpos[7:]
            np.minimum(q, self.q_min, out=self.q_min)
            np.maximum(q, self.q_max, out=self.q_max)
            self.position_exceeded += int(np.any((q < self.command_limits[:, 0]) |
                                                (q > self.command_limits[:, 1])))
            self.effort_at_limit += int(np.any(np.abs(self.data.actuator_force) >= self.effort_limits - 1e-6))
            self.energy += (
                float(np.abs(self.data.actuator_force * self.data.actuator_velocity).sum())
                * self.model.opt.timestep
            )
            self.max_effort = max(
                self.max_effort, float(np.max(np.abs(self.data.actuator_force) / self.effort_limits))
            )
            self.max_speed = max(
                self.max_speed, float(np.max(np.abs(self.data.qvel[6:]) / self.speed_limits))
            )
            self.speed_exceeded += int(np.any(np.abs(self.data.qvel[6:]) > self.speed_limits))
            for c in self.data.contact:
                if c.efc_address < 0:
                    continue
                a, b = int(c.geom1), int(c.geom2)
                if b in self.robot_ids:
                    a, b = b, a
                if a not in self.robot_ids:
                    continue
                if a in self.foot_number:
                    self.foot_contacts[self.foot_number[a]] = True
                if b in self.hazards:
                    self.collision = True
                    self.contact_names.add(self.model.geom(b).name)
                if a in self.trunk_ids:
                    self.body_hit = True

    def step(self, vx, wz, lift=0.0):
        gait = getattr(self, "curb_policy", None)
        if gait is not None and vx > .0:
            # The specialist already predicts the complete joint residual.
            # Keep the normal actuator guard and every physics substep.
            cmd = np.array([vx,0.,wz],np.float32)
            if not getattr(self, "curb_running", False):
                gait.reset(self.observation_last_action,self.last_action)
            self.curb_running = True
            return self.apply_walk(cmd,gait.step(self.observe(cmd),cmd))
        self.curb_running = False
        boost = (
            self.low_speed_bias
            * np.clip(vx / 0.08, -1.0, 1.0)
            * np.clip((0.45 - abs(vx)) / 0.30, 0.0, 1.0)
        )
        command = np.array([vx * self.speed_gain + boost, 0.0, wz * self.yaw_gain], np.float32)
        if not np.isfinite(command).all() or not np.isfinite(lift):
            raise ValueError("Nonfinite navigation command")
        command = np.clip(command, [-0.85, 0.0, -1.1], [0.85, 0.0, 1.1])
        action = self.policy.action(self.observe(command))
        if lift and abs(vx) > 0.015:
            joints = (self.default_pose + 0.5 * action).reshape(4, 3)
            current = self.data.qpos[7:].reshape(4, 3)
            advance = self.toe_forward(joints) - self.toe_forward(current)
            swing = np.clip((advance - 0.002) / 0.044, 0, 1)
            delta = np.minimum(0.68, self.lift_gain * lift / 0.16 * swing)
            action[1::3] += self.hip_lift * delta
            action[2::3] -= 2 * delta
            action[1::3] -= self.bend_bias * swing
        if self.velocity_damping:
            rates = self.data.qvel[6:] / self.speed_limits
            action -= self.velocity_damping * np.clip(rates, -1.0, 1.0)
        if self.brace and vx > 0.035:
            pitch = self.data.xmat[self.base, 6]
            pitch_rate = self.data.qvel[4]
            lean = np.clip((pitch - 0.07 * pitch_rate) * self.brace, -0.26, 0.26)
            shift = np.array([lean, lean, -lean, -lean])
            action[1::3] += 0.42 * shift
            action[2::3] -= shift
        return self.apply_walk(command,action)

    def apply_walk(self,command,action):
        super().step(command=command, action=action)
        failed = self.body_hit or self.data.xmat[self.base, 8] < 0.62 or self.data.qpos[2] < 0.15
        if np.any(self.data.warning.number) or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Go1 integration failed")
        return {"collision": self.collision, "fallen": bool(failed), "energy_j": self.energy}

    @staticmethod
    def toe_forward(q):
        return -0.213 * (np.sin(q[:, 1]) + np.sin(q[:, 1] + q[:, 2]))


class Go1Walk(WalkEnv):
    def __init__(self, case, seed, mode="test", *, suite="regular24", tuning=None):
        self.seed = seed
        self.suite = suite
        self.fault = None
        self.transfer = None
        if suite.startswith("transfer"):
            panel = transfer_panel if suite == "transfer4900" else transfer_validation._panel
            self.scene = panel.scene_for(case, seed)
            self.fault = panel.faults_for(case, seed)
            self.transfer = panel
        elif suite == "mixed8":
            self.scene = acceptance.mixed_scene(case, seed)
            self.fault = stress.disturbance(case, seed)
        elif suite in ("regular24", "dev", "val", "unseen"):
            self.scene = make_scene(case, seed, heldout=mode == "test")
        else:
            self.scene = stress.make_stress_scene(case, seed)
            self.fault = stress.disturbance(case, seed)
        if self.scene.case == "sidewalk":
            self.scene.goal = (
                max(self.scene.goal[0], self.scene.feature_end_x + 0.55),
                self.scene.goal[1],
            )
        if self.fault:
            self.buffer = deque(maxlen=self.fault["latency_frames"] + 1)
        self.robot = Go1Plant(self.scene, **(tuning or {}))
        self.body = self.robot.base
        self.feet = self.robot.foot_ids
        self.dt = 0.10

    def reset(self):
        self.t = 0.0
        self.robot.start(self.scene)
        self.camera = DepthCamera(
            self.robot.model, self.robot.data, self.scene, np.random.default_rng(self.seed + 7853)
        )
        self.origin = tuple(map(float, self.robot.data.qpos[:3]))
        if self.fault:
            self.buffer.clear()
            stress.validate_physics(self)
        return self._observe()

    def _front_x(self):
        data = self.robot.data
        rotation = data.xmat[self.body].reshape(3, 3)
        nose = data.xpos[self.body, 0] + np.abs(rotation[0]) @ np.array([0.295, 0.103, 0.122])
        return float(
            max(nose, max(data.geom_xpos[g, 0] + self.robot.model.geom_size[g, 0] for g in self.feet))
        )

    def additional_checks(self, rows):
        if self.transfer:
            checks = self.transfer.TransferEnv.additional_checks(self, rows)
        elif self.suite == "mixed8":
            checks = acceptance.MixedEnv.additional_checks(self, rows)
        else:
            checks = stress.stress_checks(self.scene, rows) if self.fault else {}
        return {key: bool(value) for key, value in checks.items()}


class Go1Stress(Go1Walk, stress.StressEnv):
    """Apply the original depth fault and latency process to the Go1 device."""
