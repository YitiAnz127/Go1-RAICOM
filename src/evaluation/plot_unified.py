"""Plot the measured Go1 learning histories and independent physical replays."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs"


def read(path):
    return json.loads((RUN / path).read_text(encoding="utf-8"))


def series(path):
    return [json.loads(s) for s in (RUN / path).read_text(encoding="utf-8").splitlines()]


def main():
    plt.rcParams.update({
        "font.family": "Microsoft YaHei", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#a9b4bc", "axes.unicode_minus": False,
    })
    figure, axes = plt.subplots(2, 2, figsize=(12.4, 7.6))
    figure.subplots_adjust(left=.083, right=.976, top=.84, bottom=.095, wspace=.23, hspace=.45)
    figure.text(.078, .938, "Go1 训练与独立仿真复核", fontsize=20, weight="bold", color="#143348")
    figure.text(.079, .888, "58 服务器  /  物理 GPU 6  /  固定训练种子 20261209    ·    各分项在同一测试面板内配对", color="#536a79")
    blue, amber = "#087970", "#b96228"
    jump = read("go1_guarded_jump_20261212/history.json")
    selected = read("go1_guarded_jump_20261212/selection.json")
    for column, (suffix, title) in enumerate((("loss","横杆动作选择的损失"),("reward","横杆动作选择的平均回报"))):
        ax = axes[0,column]
        for prefix,color,label in (("train",blue,"训练"),("validation",amber,"验证")):
            ax.plot([r["epoch"] for r in jump], [r[f"{prefix}_{suffix}"] for r in jump],
                    lw=1.8, color=color, label=label)
        ax.axvline(selected["epoch"], color="#718695", ls="--", lw=1.1, label=f'选中第 {selected["epoch"]} 轮')
        ax.legend(frameon=False,fontsize=9,loc="upper right" if not column else "lower right")
        ax.set_title(title, loc="left", pad=9, fontweight="bold")
        ax.set_xlabel("训练轮数")
    ax=axes[1,0]
    for path, color, label in (("unified_walk_20261212",blue,"行走"),("unified_stairs_20261212",amber,"下阶")):
        values=series(f"{path}/reward.jsonl")
        reward=np.array([sum(next(iter(r["reward_per_step"].values())).values()) for r in values])
        ticks=np.array([r["steps"] for r in values])/1000
        ax.plot(ticks,reward,lw=.8,color=color,alpha=.22)
        ax.plot(ticks[7:],np.convolve(reward,np.ones(8)/8,mode="valid"),color=color,lw=2,label=label)
    ax.set_title("PPO 每次决策回报与 8 次更新滑动均值", loc="left", pad=9, fontweight="bold")
    ax.set_xlabel("决策数（千次）")
    ax.legend(frameon=False,fontsize=9,loc="upper left")
    ax=axes[1,1]
    stairs=read("servo_selection_20261212/stairs.json")
    labels=[f'{r["final"]["case"]["geometry"]["height"]*100:.1f}' for r in stairs["cases"][:6]]
    x=np.arange(6)
    for i,(key,caption,color) in enumerate((("matched_dt","同积分步长基线",amber),("selected","新反馈",blue))):
        values=[sum(r["strict"] for r in stairs["trials"][key][j::6]) for j in range(6)]
        bars=ax.bar(x+(i-.5)*.36,values,width=.34,label=caption,color=color)
        ax.bar_label(bars,padding=1,fontsize=9)
    ax.set_ylim(0,19.5)
    ax.set_yticks([0,4,8,12,16])
    ax.set_xticks(x,labels)
    ax.set_title("三级台阶完整通过且关节合规的局数",loc="left",pad=9,fontweight="bold")
    ax.set_xlabel("单级高度（cm），每档 16 局")
    ax.legend(frameon=False,ncol=2,fontsize=9,loc="upper right")
    for ax in axes.flat:
        ax.grid(axis="y",color="#e6ecee")
        ax.set_axisbelow(True)
    figure.savefig(ROOT / "docs/GO1_TRAINING.png",dpi=160,facecolor="white")
    plt.close(figure)


if __name__=="__main__":
    main()
