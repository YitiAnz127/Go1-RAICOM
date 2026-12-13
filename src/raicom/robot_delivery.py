"""Run the Robot project's original grid mission against a physical Go1 base in MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from mini2_go1 import Gains, initialize, save, simulation

SCENARIOS = ("clear", "blocked", "grasp-fault", "lost-load", "missed-bin")
CELL = 0.32
SETTLE_DISTANCE = 0.103
MAX_CELL_SECONDS = 8.0


def load_original(project):
    directory = project.resolve()
    for script in ("navigation.py", "mission_demo.py"):
        if not (directory / script).is_file():
            raise FileNotFoundError(directory / script)
    sys.path.insert(0, str(directory))
    try:
        navigation = importlib.import_module("navigation")
        demo = importlib.import_module("mission_demo")
    finally:
        sys.path.pop(0)
    if not all(Path(module.__file__).resolve().parent == directory for module in (navigation, demo)):
        raise RuntimeError("The imported mission does not match the requested project")
    return navigation, demo


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Go1Room:
    """The existing simulator supplies the gripper. Each move must settle physically first."""

    def __init__(self, navigation, room, gains, seed):
        self.navigation = navigation
        self.room = room
        self.gains = gains
        self.origin = np.array(room.position)
        obstacles = tuple((*self.xy(cell), 0.5 * CELL, 0.5 * CELL) for cell in sorted(room.obstacles))
        self.sim = simulation(obstacles)
        initialize(self.sim, seed)
        self.dt = float(self.sim.spec["control_dt"])
        self.trunk = self.sim.model.body("trunk").id
        self.trace = []
        self.moves = []
        self.collision = False
        self.fallen = False
        self.parked = False
        self.mode = "idle"
        self.target = room.position

    def xy(self, cell):
        return (np.asarray(cell) - self.origin) * CELL

    def cell(self):
        return tuple(int(i) for i in np.rint(self.position / CELL + self.origin))

    @property
    def position(self):
        return self.sim.data.qpos[:2].copy()

    @property
    def yaw(self):
        rot = self.sim.data.xmat[self.trunk]
        return math.atan2(rot[3], rot[0])

    def tick(self, vx, wz):
        sim = self.sim
        rot = sim.data.xmat[self.trunk].reshape(3, 3)
        measured = float((rot.T @ sim.data.qvel[:3])[0])
        cmd, offset = self.gains.command(vx, wz, measured)
        action = sim.policy.action(sim.observe(cmd))
        action[1::3] += offset
        sim.step(command=cmd, action=np.clip(action, -1.0, 1.0))
        self.collision |= bool(sim.touched_baffles)
        self.fallen |= bool(
            sim.hard_floor or sim.data.xmat[self.trunk, 8] < 0.65 or sim.data.qpos[2] < 0.15
        )
        speed = float(np.linalg.norm(sim.data.qvel[:2]))
        self.trace.append(
            {
                "time_s": (len(self.trace) + 1) * self.dt,
                "mode": self.mode,
                "target_i": self.target[0],
                "target_j": self.target[1],
                "x": float(sim.data.qpos[0]),
                "y": float(sim.data.qpos[1]),
                "yaw": self.yaw,
                "vx_cmd": vx,
                "wz_cmd": wz,
                "speed": speed,
                "holding": self.room.held,
                "collision": self.collision,
                "fallen": self.fallen,
            }
        )
        if np.any(sim.data.warning.number) or not np.isfinite(sim.data.qvel).all():
            raise self.navigation.MissionFault("numeric_failure")
        if self.fallen or self.collision:
            raise self.navigation.MissionFault("base_fault")
        if not self.room.grid().clear(self.cell()):
            raise self.navigation.MissionFault("live_footprint_obstructed")
        return speed

    def settle(self, seconds):
        self.mode = "settle"
        quiet = 0
        start = self.position
        for _ in range(max(0, math.floor(seconds / self.dt))):
            speed = self.tick(0.0, 0.0)
            if speed > 0.052 or abs(self.sim.data.qvel[5]) > 0.13:
                quiet = 0
                start = self.position
            else:
                quiet += 1
            if quiet >= 13 and math.dist(start, self.position) < 0.018:
                self.parked = True
                return
        raise self.navigation.MissionFault("base_not_settled")

    def stop(self):
        self.room.stop()
        self.settle(1.4)

    def observe(self, timeout):
        if self.cell() != self.room.position:
            raise self.navigation.MissionFault("grid_pose_disagreement")
        if math.dist(self.position, self.xy(self.room.position)) > SETTLE_DISTANCE:
            raise self.navigation.MissionFault("staging_pose_drift")
        return self.room.observe(timeout)

    def execute(self, command, timeout):
        if command.action != "move":
            if not self.parked or self.cell() != self.room.position:
                raise self.navigation.MissionFault("motion_during_manipulation")
            self.room.execute(command, timeout)
            return
        if (
            command.goal is None
            or self.navigation.distance(self.cell(), command.goal) != 1
            or not self.room.grid().clear(command.goal)
        ):
            raise self.navigation.MissionFault("drive_interlock")
        self.parked = False
        self.target = command.goal
        goal = self.xy(command.goal)
        start_tick = len(self.trace)
        while (len(self.trace) - start_tick) * self.dt < timeout:
            dx, dy = goal - self.position
            remaining = math.hypot(dx, dy)
            if remaining < 0.040:
                self.settle(timeout - (len(self.trace) - start_tick) * self.dt)
                if self.cell() == self.target and math.dist(self.position, goal) <= SETTLE_DISTANCE:
                    break
                self.parked = False
                continue
            error = wrap(math.atan2(dy, dx) - self.yaw)
            yaw_cmd = float(np.clip(2.35 * error, -0.85, 0.85))
            speed = min(0.21, max(0.115, 1.4 * remaining)) * max(0.0, 1.0 - abs(error) / 1.14)
            self.mode = "move"
            self.tick(speed, yaw_cmd)
        error = math.dist(self.position, goal)
        if not self.parked or self.cell() != self.target or error > SETTLE_DISTANCE:
            raise self.navigation.MissionFault("move_unconfirmed")
        self.room.execute(command, timeout)
        self.moves.append(
            {
                "cell": self.target,
                "elapsed_s": (len(self.trace) - start_tick) * self.dt,
                "position_m": self.position.tolist(),
                "end_error_m": error,
            }
        )


def one(job):
    scenario, seed, project, gains, output = job
    navigation, demo = load_original(project)
    reference = demo.RoomSimulator(scenario)
    expected = navigation.run_mission(reference, reference.pickup, reference.dropoff)
    room = demo.RoomSimulator(scenario)
    sim = Go1Room(navigation, room, gains, seed)
    events = []

    def event(phase, feedback):
        events.append(
            {
                "phase": phase,
                "cell": feedback.position,
                "holding": feedback.holding,
                "block_in_bin": feedback.block_in_bin,
                "tick": len(sim.trace),
            }
        )

    observed = navigation.run_mission(
        sim, room.pickup, room.dropoff, timeout=MAX_CELL_SECONDS, report=event
    )
    name = f"{scenario}_{seed}.csv"
    with (output / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sim.trace[0]))
        writer.writeheader()
        writer.writerows(sim.trace)
    return {
        "scenario": scenario,
        "seed": seed,
        "trace": name,
        "expected": asdict(expected),
        "observed": asdict(observed),
        "contract_pass": expected == observed and sim.parked and not sim.fallen and not sim.collision,
        "parked": sim.parked,
        "fallen": sim.fallen,
        "collision": sim.collision,
        "holding": room.held,
        "placed": room.cube == room.bin_cell,
        "moves": sim.moves,
        "events": events,
        "elapsed_sim_s": len(sim.trace) * sim.dt,
        "xy_m": sim.position.tolist(),
        "peak_cell_error_m": max((r["end_error_m"] for r in sim.moves), default=0.0),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--project",
        type=Path,
        required=True,
        help="Original Robot project with mission_demo.py and navigation.py",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fit", type=Path, default=Path("runs/mini2_go1_20261212/fit.json"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[31091, 67003, 99173])
    args = p.parse_args()
    gains = Gains(**json.loads(args.fit.read_text(encoding="utf-8"))["winner"]["parameters"])
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [
        (scenario, seed, args.project, gains, args.output)
        for scenario in SCENARIOS
        for seed in args.seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, jobs))
    summary = {k: sum(r["contract_pass"] for r in rows if r["scenario"] == k) for k in SCENARIOS}
    payload = {
        "source": "Robot mission_demo.RoomSimulator and navigation.run_mission, A* grid with feedback.",
        "boundary": "Go1 base driven by MuJoCo joint targets and simulated localization. "
        "Gripper, object alignment, load retention and placement are discrete simulator signals.",
        "cell_m": CELL,
        "staging_tolerance_m": SETTLE_DISTANCE,
        "move_timeout_sim_s": MAX_CELL_SECONDS,
        "summary": summary,
        "contract_pass": sum(r["contract_pass"] for r in rows),
        "count": len(rows),
        "episodes": rows,
    }
    save(args.output / "summary.json", payload)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
