"""Summarize and plot the recorded course experiment diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from course_rules import MAX_POINTS
from experiment import save_json

COLORS = {
    "terminal": "#4b698b",
    "dense": "#13856c",
    "dense_lr_low": "#bf6a23",
    "dense_vf_low": "#7756a3",
}
LABELS = {
    "terminal": "Terminal reward",
    "dense": "Shaped reward",
    "dense_lr_low": "Shaped · lower learning rate",
    "dense_vf_low": "Shaped · lower value coefficient",
}
METRICS = (
    ("score_fraction", "Training motion points", "Fraction of available points"),
    ("policy_gradient_loss", "Policy gradient loss", "Loss"),
    ("value_loss", "Value loss", "Mean squared error"),
    ("entropy_loss", "Entropy loss", "Negative policy entropy"),
    ("approx_kl_last_epoch", "Approximate KL", "Last PPO epoch"),
    ("clip_fraction", "PPO clipping fraction", "Fraction of samples"),
)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sample_scores(reward_row):
    possible = sum(
        count * MAX_POINTS["bar" if task.startswith("bar") else task]
        for task, count in reward_row["episodes_by_task"].items()
    )
    return sum(reward_row["score_by_task"].values()) / possible if possible else np.nan


def read_run(path, expected_steps):
    rewards, updates = (read_jsonl(path / name) for name in ("reward.jsonl", "ppo.jsonl"))
    if not updates or len(rewards) != len(updates) or updates[-1]["steps"] != expected_steps:
        raise ValueError(f"Incomplete experiment {path}")
    if [row["steps"] for row in rewards] != [row["steps"] for row in updates]:
        raise ValueError(f"Reward and optimizer step numbers disagree in {path}")
    for reward, update in zip(rewards, updates):
        score = sample_scores(reward)
        update["score_fraction"] = float(score) if np.isfinite(score) else None
    return rewards, updates


def averages(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def last_reward_terms(rewards):
    tasks = {kind for row in rewards for kind in row["steps_by_task"]}
    combined = {}
    for task in sorted(tasks):
        with_task = [row for row in rewards if task in row["steps_by_task"]]
        visits = sum(row["steps_by_task"][task] for row in with_task)
        fields = with_task[0]["reward_per_step"][task].keys()
        combined[task] = {
            field: float(sum(row["reward_per_step"][task][field] * row["steps_by_task"][task]
                             for row in with_task) / visits)
            for field in fields
        }
    return combined


def plot_diagnostics(data, path):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.9), sharex=True)
    handles = []
    for axis, (key, title, label) in zip(axes.flat, METRICS):
        for variant, seeds in data.items():
            steps = np.array([row["steps"] for row in seeds[0]]) / 1000
            values = np.array([[row[key] if row[key] is not None else np.nan for row in run] for run in seeds])
            axis.fill_between(steps, np.nanmin(values, axis=0), np.nanmax(values, axis=0),
                              color=COLORS[variant], alpha=0.10, linewidth=0)
            line, = axis.plot(steps, np.nanmean(values, axis=0), color=COLORS[variant],
                              lw=1.75, label=LABELS[variant])
            if key == METRICS[0][0]:
                handles.append(line)
        axis.set_title(title, loc="left", pad=8, fontweight="semibold")
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#e8eaf0", linewidth=0.7)
        axis.set_axisbelow(True)
    for axis in axes[-1]:
        axis.set_xlabel("Simulation steps (thousands)")
    fig.suptitle("Go1 course proxy · PPO reward and optimizer diagnostics",
                 x=0.07, y=0.98, ha="left", fontsize=16, fontweight="semibold")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.060, 0.935), ncol=len(handles), frameon=False)
    fig.subplots_adjust(left=0.082, right=0.98, top=0.84, bottom=0.10, hspace=0.30, wspace=0.37)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    series = {}
    diagnostic = {}
    for variant in config["variants"]:
        series[variant] = []
        diagnostic[variant] = {}
        for seed in config["seeds"]:
            rewards, updates = read_run(args.run / f"{variant}_{seed}", config["steps"])
            series[variant].append(updates)
            terms = [name for name, _, _ in METRICS] + ["explained_variance", "last_minibatch_loss", "policy_std"]
            diagnostic[variant][str(seed)] = {
                "early_updates": {key: averages(updates[:8], key) for key in terms},
                "last_updates": {key: averages(updates[-8:], key) for key in terms},
                "last_reward_per_step_by_task": last_reward_terms(rewards[-8:]),
            }
    save_json(args.run / "diagnostics.json", diagnostic)
    plot_diagnostics(series, args.run / "diagnostics.png")


if __name__ == "__main__":
    main()
