"""Replay the actual selected controllers with Go1 joint monitoring at 250 Hz."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO

from course_scene import CourseTrial
from dock_centering import DockCenter, Centering, run as run_dock
from experiment import save_json
from hard_course_search import BAR_LOW, BAR_HIGH
from joint_data import JointCase
from large_course_fit import UTILITY
from mini2_go1 import Gains
from precision_ppo import Precision
from takeoff_learning import TakeoffTrials, TakeoffNet
from unified_ppo import Down


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def initialize():
    global stairs, stair_actor, jump, jump_actor, plans, baffle, baffle_actor, dock
    torch.set_num_threads(1)
    manifest = read("runs/active_go1.json")
    stairs = Down()
    stairs.audit_limits = True
    stair_actor = PPO.load(manifest["stairs"], device="cpu")
    jump = TakeoffTrials()
    jump.env.go1_limits = jump.env.audit_limits = True
    plans = read(manifest.get("pre_guard_plans",manifest["jump_plans"]))["plans"]
    state = torch.load(manifest.get("pre_guard_jump",manifest["jump"]), map_location="cpu", weights_only=True)
    normalized = (np.asarray(plans) - BAR_LOW) / (BAR_HIGH - BAR_LOW) * 2 - 1
    jump_actor = TakeoffNet(state["mean"].numel(), normalized)
    jump_actor.load_state_dict(state)
    jump_actor.eval()
    baffle = Precision()
    baffle.audit_limits = True
    baffle_actor = PPO.load(manifest["baffle"], device="cpu")
    config = read(manifest["dock"])
    dock = DockCenter(Gains(**config["gains"]))
    dock.params = Centering(**config["selected"])
    dock.audit_limits = True


@torch.inference_mode()
def replay(job, *, verify=True):
    task, index, row = job
    if task == "stairs":
        recorded = row["final"]
        if stairs.run_approach(JointCase.from_json(recorded["case"]), recorded["delay"]):
            obs = stairs.features()
            while True:
                obs, _, done, timeout, _ = stairs.step(stair_actor.predict(obs, deterministic=True)[0])
                if done or timeout:
                    break
        score = stairs.last_info["score"]
        if verify:
            assert score == recorded["score"]
        passed = score == 30
        fallen = stairs.last_info["fallen"]
        timeout = stairs.last_info["timeout"]
        contact = False
        sim = stairs.sim
    elif task == "hurdle":
        case = JointCase.from_json(row["case"])
        x = jump.approach(case, row["lag"])
        weights = jump_actor(torch.as_tensor(x, dtype=torch.float32)[None, :]).sigmoid() @ torch.tensor(
            UTILITY[:3]
        )
        plan = plans[int(weights.argmax())]
        events = jump.finish(jump.env, plan)
        if verify:
            assert list(map(int, events)) == row["models"]["candidate"]["events"]
        _, fallen, contact, timeout = events
        passed = bool(events[0])
        sim = jump.env.sim
    elif task == "baffle":
        obs, _ = baffle.reset(options={"trial": CourseTrial(**row["trial"])})
        while True:
            obs, _, done, timeout, info = baffle.step(baffle_actor.predict(obs, deterministic=True)[0])
            if done or timeout:
                break
        if verify:
            assert info["score"] == row["results"]["final"]["score"]
        fallen, contact, timeout = info["fallen"], bool(info["baffle_contacts"]), info["timeout"]
        passed = info["score"] == 20
        sim = baffle.sim
    else:
        result = run_dock(dock, CourseTrial(**row["trial"]))
        if verify:
            assert result["score"] == row["centered"]["score"]
        fallen, contact, timeout = result["fallen"], False, result["timeout"]
        passed = result["score"] == 10
        sim = dock.sim
    assert sim.audit_steps > 0
    strict = passed and not sim.rate_excess and not sim.angle_excess and sim.peak_effort <= 1.00001
    return {
        "task": task,
        "index": index,
        "passed": bool(passed),
        "fallen": bool(fallen),
        "contact": bool(contact),
        "timeout": bool(timeout),
        "strict": bool(strict),
        "angle_ticks": sim.angle_excess,
        "speed_ticks": sim.rate_excess,
        "ticks": sim.audit_steps,
        "peak_speed_ratio": sim.peak_rate,
        "peak_effort_ratio": sim.peak_effort,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=10)
    args = parser.parse_args()
    panels = {
        "stairs": read("runs/unified_stairs_20261212/test.json")["episodes"],
        "hurdle": read("runs/unified_jump_20261212/summary.json")["episodes"],
        "baffle": [
            r
            for r in read("runs/unified_precision_20261212/test.json")["episodes"]
            if r["trial"]["kind"] == "baffle"
        ],
        "dock": read("runs/dock_centering_20261212/test.json")["records"],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for name, episodes in panels.items():
            rows = list(pool.map(replay, [(name, i, r) for i, r in enumerate(episodes)]))
            save_json(args.output / f"{name}.json", rows)
            metrics = {
                k: sum(row[k] for row in rows)
                for k in ("passed", "strict", "angle_ticks", "speed_ticks", "ticks")
            }
            metrics["n"] = len(rows)
            metrics["peak_speed_ratio"] = max(r["peak_speed_ratio"] for r in rows)
            metrics["peak_effort_ratio"] = max(r["peak_effort_ratio"] for r in rows)
            results[name] = metrics
            print(json.dumps({name: metrics}), flush=True)
    save_json(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
