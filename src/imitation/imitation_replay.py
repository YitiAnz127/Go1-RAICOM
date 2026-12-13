"""Replay timestamped COCO-17 records using fitted Follow and MuJoCo. Never drives hardware.

Example from the Go1 root:
    python imitation_replay.py --input person.jsonl --output runs/person_replay

Required fields in each JSON line: received_s, capture_s (same monotonic clock),
track_id (persistent selected demonstrator) and keypoints (17 pixel x,y,confidence
triples). On target loss supply null keypoints. Additional optional boolean flags:
connected, emergency. The final frame expires and replay continues for 1 second.
No frame interpolation, network, SDK, camera, or GUI is used.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from imitation_follow import Follow, GestureRobot, save, write_trace


def parse(records):
    previous = -math.inf
    for idx, line in enumerate(records, 1):
        record = json.loads(line)
        arrival = float(record["received_s"])
        capture = float(record["capture_s"])
        if not math.isfinite(arrival) or arrival < previous:
            raise ValueError(f"Record {idx} has a nonfinite or out-of-order receive time")
        if not math.isfinite(capture) or capture > arrival:
            raise ValueError(f"Record {idx} has an invalid capture time")
        previous = arrival
        if any(type(record.get(key, False)) is not bool for key in ("connected", "emergency")):
            raise ValueError(f"Record {idx} has non-boolean flags")
        track = record["track_id"]
        if track is not None and type(track) not in (int, str):
            raise ValueError(f"Record {idx} has an invalid track ID")
        points = record["keypoints"]
        if points is not None:
            points = np.asarray(points, dtype=float)
            if points.shape != (17, 3):
                raise ValueError(f"Record {idx} needs 17 COCO keypoints")
            if not np.isfinite(points).all() or np.any((points[:, 2] < 0) | (points[:, 2] > 1)):
                points = None
        yield arrival, capture, points, track, record.get("connected", True), record.get(
            "emergency", False
        )


def commands(mapper, records, dt=0.02, get_yaw=None):
    """Advance the watchdog on every policy tick, even with no new observation."""
    frames = iter(parse(records))
    pending = next(frames, None)
    if pending is None:
        raise ValueError("An empty recording has no time origin")
    base = pending[0]
    k = 0
    last = None

    def apply(now, observation):
        _, ft, points, track, connected, emergency = observation
        # A loss indication cancels even a duplicated frame timestamp.
        if points is None or track is None:
            return mapper.invalidate()
        extra = dict(yaw=get_yaw()) if get_yaw else {}
        return mapper.update(now, ft, points, track, connected=connected, emergency=emergency, **extra)

    while pending is not None or base + dt * k <= last[0] + 1.0:
        t = base + dt * k
        newest = False
        while pending is not None and pending[0] <= t:
            newest = True
            last = pending
            cmd = apply(t, last)
            pending = next(frames, None)
        if not newest:
            cmd = apply(t, last)
        yield t, last[1], cmd
        k += 1


def selfcheck(model):
    from gesture_go1 import synthetic_pose

    rng = np.random.default_rng(40902)
    motion = [
        dict(
            received_s=k * 0.04 + 0.025,
            capture_s=k * 0.04,
            track_id=4,
            keypoints=synthetic_pose(k * 0.04, "stand" if k < 20 else "step", rng, True).tolist(),
        )
        for k in range(65)
    ]
    checks = {}
    for name, overrides in {
        "stream_end": None,
        "lost": dict(keypoints=None),
        "duplicate_loss": dict(keypoints=None, capture_s=motion[-1]["capture_s"]),
        "switched": dict(track_id=7),
        "estop": dict(emergency=True),
        "disconnected": dict(connected=False),
        "out_of_order": dict(capture_s=motion[-2]["capture_s"]),
    }.items():
        records = list(motion)
        fault_t = motion[-1]["received_s"] + 0.04
        if overrides is not None:
            records.append(
                {**motion[-1], "received_s": fault_t, "capture_s": fault_t - 0.025, **overrides}
            )
        trace = list(commands(Follow(model), map(json.dumps, records)))
        moving = sum(c.vx > 0 for t, _, c in trace if t < fault_t)
        deadline = motion[-1]["capture_s"] + 0.18 if overrides is None else fault_t + 0.02
        tail = [c for t, _, c in trace if t >= deadline]
        checks[name] = (
            moving > 20 and bool(tail) and all(not (c.valid or c.wz or c.vx or c.squat) for c in tail)
        )
    print(json.dumps(checks))
    if not all(checks.values()):
        raise RuntimeError("Watchdog verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Select an uncalibrated Follow .npz instead of the active policy")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fit", type=Path, default=Path("runs/mini2_go1_20261212/fit.json"))
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    from imitation_turn import load_policy, check_gate
    from mini2_go1 import simulation
    from src.resources import settings
    active = settings()["imitation"] if not args.model else None
    folder = Path(active["directory"]) if active else None
    if args.selfcheck:
        selfcheck(args.model or folder/"squat.npz")
        if folder:
            checks = check_gate(folder, record=False)
            if not all(checks.values()):
                raise RuntimeError("Turn gate failed")
            print(json.dumps(checks))
        if not args.input and not args.output:
            return
    if not args.input or not args.output:
        parser.error("Supply both --input and --output, or use --selfcheck")
    from mini2_go1 import Gains

    params = json.loads(args.fit.read_text(encoding="utf8"))["winner"]["parameters"]
    if active:
        body = simulation(())
        body.start_limit_audit()
        body.configure_servo(active["servo"])
    sim = GestureRobot(Gains(**params), 40902)
    sim.sim.start_limit_audit()
    rows = []
    mapper = load_policy(folder) if active else Follow(args.model)
    with args.input.open(encoding="utf-8-sig") as records:
        for t, ft, cmd in commands(mapper, records, sim.dt,
                                    (lambda: rows[-1]["yaw"] if rows else 0.) if active else None):
            state = sim.step(cmd)
            rows.append(dict(time=t, frame_time=ft, age=t - ft, **asdict(cmd), **state))
            if state["fallen"]:
                break
    args.output.mkdir(parents=True, exist_ok=False)
    write_trace(args.output / "commands.csv", rows)
    report = {
        "scope": "Unlabelled pose commands and simulated responses only.",
        "source": args.input.name,
        "ticks": len(rows),
        "counts": dict(Counter(r["label"] for r in rows)),
        "fallen": rows[-1]["fallen"],
        "angle_ticks": sim.sim.angle_excess,
        "rate_ticks": sim.sim.rate_excess,
        "peak_effort": float(sim.sim.peak_effort),
    }
    save(args.output / "summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
