"""Calibrate low turn rates on the frozen Follow policy and replay paired Go1 episodes.

Inference: policy = load_policy("runs/imitation_turn_20261212")
At each 50 Hz tick use policy.update(now, capture_s, coco17, track_id,
yaw=last_yaw_radians, connected=True, emergency=False). The result is a
gesture_go1.Command for GestureRobot.step. No native robot control is used.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np

from gesture_go1 import Command, GestureRobot, PROFILES, evaluate, synthetic_pose
from imitation_follow import Follow, EXTENDED, challenge, original, grade, save, summarize
from mini2_go1 import Gains


@dataclass(frozen=True)
class Calibration:
    knee: float = 0.0
    feed: float = 0.0
    feedback: float = 0.0
    squat_confirm_s: float = 0.


class TurnPolicy:
    """Bounded feedforward plus causal yaw feedback. Zero command never receives an offset."""

    def __init__(self, model, calibration):
        self.mapper = Follow(model)
        self.calibration = calibration
        self.invalidate()

    def invalidate(self):
        self.time = self.yaw = None
        self.squat_start = None
        self.rate = 0.0
        self.request = self.mapper.invalidate()
        return self.request

    def update(self, now, frame_time, keypoints, track_id=1, *, yaw, connected=True, emergency=False):
        if (
            not math.isfinite(now)
            or not math.isfinite(yaw)
            or keypoints is None
            or track_id is None
            or (self.time is not None and now < self.time)
        ):
            return self.invalidate()
        req = self.mapper.update(
            now, frame_time, keypoints, track_id, connected=connected, emergency=emergency
        )
        if req.label != "squat" or not req.valid:
            self.squat_start = None
        elif self.calibration.squat_confirm_s:
            # Require distinct capture times. A duplicate frame cannot confirm a squat.
            if self.squat_start is None:
                self.squat_start = frame_time
            if frame_time - self.squat_start < self.calibration.squat_confirm_s - 1e-9:
                req = Command("stand", True)
        if not req.valid or not req.wz or req.wz * self.request.wz <= 0:
            self.rate = 0.0
        elif self.time is not None and 0.0 < now - self.time <= 0.16:
            dt = now - self.time
            observed = math.remainder(yaw - self.yaw, 2 * math.pi) / dt
            self.rate += (1.0 - math.exp(-dt / 0.16)) * (np.clip(observed, -1.2, 1.2) - self.rate)
        self.time, self.yaw, self.request = now, yaw, req
        c = self.calibration
        speed = abs(req.wz)
        if not req.valid or not 0.30 <= speed < c.knee:
            return req
        signed_rate = self.rate * (1 if req.wz > 0 else -1)
        # Leave the original controller unmodified above the calibrated interval.
        bump = c.feed * (c.knee - speed) + c.feedback * max(0.0, speed - signed_rate)
        amount = min(0.105, c.knee - speed, bump)
        return replace(req, wz=math.copysign(float(speed + amount), req.wz))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_policy(directory):
    path = Path(directory)
    cfg = json.loads((path / "selection.json").read_text(encoding="utf8"))
    if digest(path / "squat.npz") != cfg["squat_sha256"]:
        raise ValueError("Fitted squat weights changed")
    return TurnPolicy(path / "squat.npz", Calibration(**cfg["calibration"]))


def episode(job):
    out, params, phase, profile, seed, method, coeff = job
    model = out / "squat.npz"
    dog = GestureRobot(Gains(**params), seed)
    dog.sim.start_limit_audit()
    if method == "follow":
        mapper = Follow(model)
    elif phase in ("fit", "validation"):
        mapper = TurnPolicy(model, coeff)
    else:
        mapper = load_policy(out)
    legacy = phase == "legacy"
    stream = original if legacy else challenge
    rot = dog.sim.data.xmat[dog.body].reshape(3, 3)
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    rows = []
    for t, i, stage, u, ft, p, track, squat, vx, wz in stream(profile, seed, dog.dt):
        flags = dict(connected=stage != "disconnect", emergency=stage == "emergency")
        if method == "follow":
            cmd = req = mapper.update(t, ft, p, track, **flags)
        else:
            cmd = mapper.update(t, ft, p, track, yaw=yaw, **flags)
            req = mapper.request
        if (not cmd.valid and (cmd.vx or cmd.wz or cmd.squat)) or abs(cmd.wz) > 0.56 + 1e-9:
            raise ValueError("Unsafe gesture command")
        state = dog.step(cmd)
        yaw = state["yaw"]
        rot = dog.sim.data.xmat[dog.body].reshape(3, 3)
        body_vx = float(rot[:, 0] @ dog.sim.data.qvel[:3])
        rows.append(
            dict(
                time=t,
                frame_time=ft,
                elapsed=u,
                stage_index=i,
                source=stage,
                label=cmd.label,
                valid=cmd.valid,
                vx=cmd.vx,
                wz=cmd.wz,
                squat=cmd.squat,
                target=squat,
                target_vx=vx,
                target_wz=wz,
                body_vx=body_vx,
                requested=req.wz,
                **state,
            )
        )
    metrics = (evaluate if legacy else grade)(profile, rows)
    if profile == "reach":
        errors = []
        for key in ("low", "high", "right"):
            seq = [r for r in rows if r["source"] == key and r["elapsed"] >= 0.5]
            measured = metrics[key + "_radps"]
            for field in ("requested", "wz", "target_wz"):
                metrics[key + "_" + field] = float(np.mean([r[field] for r in seq]))
            error = abs(measured - metrics[key + "_target_wz"])
            metrics[key + "_error"] = float(error)
            errors.append(error)
        metrics["response_mae"] = float(np.mean(errors))
    sim = dog.sim
    assert sim.audit_steps > 0
    within = not sim.angle_excess and not sim.rate_excess and sim.peak_effort <= 1.00001
    return dict(
        group=phase,
        profile=profile,
        seed=seed,
        method=method,
        strict=bool(metrics["passed"] and within),
        angle_ticks=sim.angle_excess,
        speed_ticks=sim.rate_excess,
        peak_effort=float(sim.peak_effort),
        peak_speed=float(sim.peak_rate),
        peak_command_radps=float(max(abs(r["wz"]) for r in rows)),
        **metrics,
    )


def performance(rows):
    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    return dict(
        n=len(rows),
        strict=sum(r["strict"] for r in rows),
        low=mean("low_error"),
        high=mean("high_error"),
        right=mean("right_error"),
        mae=mean("response_mae"),
        command=mean("turn_command_mae_radps"),
        peak_speed=max(r["peak_speed"] for r in rows),
    )


def fit(pool, out, params):
    choices = [Calibration()] + [
        Calibration(k, f, g)
        for k in (0.405, 0.43, 0.455)
        for f, g in ((0.5, 0.0), (0.8, 0.0), (0.4, 0.17), (0.65, 0.13))
    ]

    def compare(ids, seeds, phase):
        jobs = [(out, params, phase, "reach", seed, i, choices[i]) for i in ids for seed in seeds]
        results = list(pool.map(episode, jobs))
        save(out / (phase + "_episodes.json"), results)
        board = {i: performance([r for r in results if r["method"] == i]) for i in ids}

        def rank(i):
            m = board[i]
            # Reject large-turn regressions before ranking low-turn tracking.
            penalty = max(0.0, m["high"] - board[0]["high"] - 0.008)
            return -m["strict"], m["mae"] + penalty + 0.06 * m["command"], m["peak_speed"]

        return board, sorted(ids, key=rank)

    training, order = compare(list(range(len(choices))), range(83480, 83496), "fit")
    valid_ids = [0] + [i for i in order if i != 0][:4]
    validation, final = compare(valid_ids, range(84520, 84536), "validation")
    winner = final[0]
    config = dict(
        calibration=asdict(choices[winner]),
        winner=winner,
        candidates=list(map(asdict, choices)),
        training=training,
        validation=validation,
        squat_sha256=digest(out / "squat.npz"),
        fit_seeds=[83480, 83495],
        validation_seeds=[84520, 84535],
        frozen_test_seeds=[97600, 97623],
        gains=params,
    )
    save(out / "selection.json", config)
    print("Frozen", winner, config["calibration"], validation[winner], flush=True)


def check_gate(out, *, record=True):
    """Verify immediate revocation and no feedback residue during slow turns."""
    tests = {}
    for i, stage in enumerate(("left", "right")):
        for reason in (
            "lost",
            "duplicate_loss",
            "stale",
            "switch",
            "emergency",
            "disconnect",
            "nan_yaw",
            "reorder",
            "occluded",
        ):
            mapper = load_policy(out)
            rng = np.random.default_rng(85100 + i)
            count = 0
            for k in range(60):
                p = synthetic_pose(k * 0.04, "stand" if k < 22 else stage, rng, True)
                cmd = mapper.update(k * 0.04, k * 0.04, p, track_id=3, yaw=0.1)
                count += abs(cmd.wz) > 0
            if reason == "occluded":
                p[13:, 2] = 0.01
            if reason in ("lost", "duplicate_loss"):
                p = None
            t = 2.4
            ft = {"duplicate_loss": 59 * 0.04, "stale": 59 * 0.04, "reorder": 58 * 0.04}.get(reason, t)
            cmd = mapper.update(
                t + 0.18 if reason == "stale" else t,
                ft,
                p,
                track_id=4 if reason == "switch" else 3,
                yaw=math.nan if reason == "nan_yaw" else 0.1,
                emergency=reason == "emergency",
                connected=reason != "disconnect",
            )
            revoked = not (cmd.valid or cmd.wz or cmd.vx or cmd.squat)
            for k in range(66, 82):
                p = synthetic_pose(k * 0.04, stage, rng, False)
                cmd = mapper.update(k * 0.04, k * 0.04, p, track_id=3, yaw=0.1)
                revoked = revoked and not (cmd.wz or cmd.vx or cmd.squat)
            tests[f"{stage}_{reason}"] = bool(revoked and count > 15)
    if record:
        save(out / "watchdog.json", tests)
    if not all(tests.values()):
        raise ValueError(str(tests))
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    parser.add_argument("--fit", type=Path, default=Path("runs/mini2_go1_20261212/fit.json"))
    args = parser.parse_args()
    params = json.loads(args.fit.read_text(encoding="utf8"))["winner"]["parameters"]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.model, out / "squat.npz")
    panels = [
        ("legacy", PROFILES, (72013, 72028, 72039)),
        ("regression", EXTENDED, range(95000, 95016)),
        ("test", EXTENDED, range(97600, 97624)),
    ]
    report = {
        "scope": "Paired synthetic COCO-17 streams with audited Go1 MuJoCo physics. No hardware or RGB."
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fit(pool, out, params)
        report["watchdog"] = check_gate(out)
        for phase, profiles, seeds in panels:
            jobs = [
                (out, params, phase, profile, seed, method, None)
                for profile in profiles
                for seed in seeds
                for method in ("follow", "turn")
            ]
            batch = list(pool.map(episode, jobs))
            report[phase] = {}
            for method in ("follow", "turn"):
                rows = [r for r in batch if r["method"] == method]
                metrics = summarize(rows)
                report[phase][method] = metrics
                print(phase, method, metrics["strict"], "/", metrics["n"], flush=True)
            pairs = list(zip(batch[::2], batch[1::2]))
            report[phase]["changes"] = [
                dict(seed=a["seed"], profile=a["profile"], before=a["strict"], after=b["strict"])
                for a, b in pairs
                if a["strict"] != b["strict"]
            ]
            save(out / (phase + ".json"), batch)
    save(out / "summary.json", report)


if __name__ == "__main__":
    main()
