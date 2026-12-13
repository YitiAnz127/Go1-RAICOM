"""Plot actual training and validation histories for the expanded Go1 experiments."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def json_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def learning_curves(ax, rows, fields, title, ylabel):
    x=[r["epoch"] for r in rows]
    for color,(label,key) in zip(("#1b6f75","#c67636"),fields):
        ax.plot(x,[r[key] for r in rows],color=color,lw=1.5,label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title,loc="left")
    ax.legend(loc="best",frameon=False,fontsize=8)


def trace(ax,x,y,title,ylabel):
    ax.plot(x,y,color="#73989f",alpha=.36,linewidth=.9)
    window=8
    ax.plot(x[window-1:],np.convolve(y,np.ones(window)/window,mode="valid"),color="#1b6f75",lw=1.8)
    ax.set_title(title,loc="left")
    ax.set_xlabel("PPO decisions (thousands)")
    ax.set_ylabel(ylabel)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    earlier=json.loads((args.runs/"expanded_bar_20261210/full_history.json").read_text())
    takeoff=json.loads((args.runs/"takeoff_expanded_20261210/history.json").read_text())
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":11,"axes.titleweight":"semibold"})
    fig,axs=plt.subplots(3,3,figsize=(13,9.3))
    learning_curves(axs[0,0],earlier,(("Train","train_loss"),("Validation","validation_loss")),
                    "Hurdle · early approach","Composite loss")
    learning_curves(axs[0,1],takeoff,(("Train","train_loss"),("Validation","val_loss")),
                    "Hurdle · at takeoff","Composite loss")
    learning_curves(axs[0,2],takeoff,(("Train","train_reward"),("Validation","val_reward")),
                    "Takeoff plan outcomes","Mean reward per episode")
    for i,(path,label) in enumerate((("stair_skill_expanded_20261210","Whole-course PPO"),
                                     ("descent_rehearsal_20261210","Descent PPO")),start=1):
        ppo=json_lines(args.runs/path/"ppo.jsonl")
        rewards=json_lines(args.runs/path/"reward.jsonl")
        assert [r["steps"] for r in ppo]==[r["steps"] for r in rewards]
        x=np.array([r["steps"] for r in ppo])/1000
        trace(axs[i,0],x,[sum(r["reward_per_step"]["stairs"].values()) for r in rewards],
              f"{label} · reward","Mean reward per decision")
        trace(axs[i,1],x,[r["value_loss"] for r in ppo],f"{label} · critic loss","Value MSE")
        trace(axs[i,2],x,[r["approx_kl_last_epoch"] for r in ppo],f"{label} · policy update","Approximate KL")
    for ax in axs.flat:
        ax.grid(axis="y",color="#e7eaee")
        ax.set_axisbelow(True)
    fig.suptitle("Go1 · fixed-seed training diagnostics",x=.065,y=.98,ha="left",fontsize=16,fontweight="semibold")
    fig.text(.065,.938,"Hurdle models use different composite losses.  Stair trends show eight-update moving averages.",
             ha="left",fontsize=10,color="#475666")
    fig.subplots_adjust(left=.072,right=.98,bottom=.07,top=.88,wspace=.34,hspace=.60)
    fig.savefig(args.output,dpi=155,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
