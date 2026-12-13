"""Counterfactual stair rollouts for alternative bounded joint controllers."""

from dataclasses import asdict
import json

import numpy as np
import torch
from stable_baselines3 import PPO

from bar_tune import Hop
from joint_data import TRAIN_SEED
from joint_env import SpeedGuide
from stair_preview import JointActorNumpy
from stair_support_dynamics import SupportEnv, SupportGait
from hard_course_search import STAIRS


class StairTrials:
    def __init__(self):
        torch.set_num_threads(1)
        with np.load(STAIRS/"speed_guide.npz") as f:
            guide=SpeedGuide(f)
        hop=Hop(**json.loads((STAIRS/"config.json").read_text())["hop_parameters"])
        self.actor=JointActorNumpy(PPO.load(STAIRS/"weight_mix_25.zip",device="cpu").policy)
        self.env=SupportEnv(task="stairs",bank=(),speed_guide=guide,hop=hop)

    def catalog(self,count):
        rng=np.random.default_rng(TRAIN_SEED)
        plans=[None]
        defaults=[
            SupportGait(),
            SupportGait(stride=.18,shift_ticks=7,swing_ticks=11,settle_ticks=3,body_height=.255,lean=.89),
            SupportGait(stride=.175,shift_ticks=8,swing_ticks=13,settle_ticks=2,clearance=.055,lean=.95),
            SupportGait(stride=.178,shift_ticks=7,swing_ticks=16,settle_ticks=3,body_height=.245,clearance=.061),
            SupportGait(stride=.15,shift_ticks=8,swing_ticks=10,settle_ticks=3,lean=.90,swing_ik=.70),
        ]
        plans.extend(asdict(s) for s in defaults[:count-1])
        while len(plans)<count:
            cfg=SupportGait(
                stride=float(rng.uniform(.145,.225)),shift_fraction=float(rng.uniform(.50,.92)),
                shift_ticks=int(rng.integers(5,11)),swing_ticks=int(rng.integers(10,18)),settle_ticks=int(rng.integers(2,5)),
                clearance=float(rng.uniform(.035,.078)),body_height=float(rng.uniform(.236,.296)),
                lean=float(rng.uniform(.53,1.12)),damping=float(rng.uniform(.78,1.16)),
                swing_ik=float(rng.uniform(.64,1.0)),
                footprint=float(rng.uniform(.125,.185)),pitch_limit=float(rng.uniform(.30,.53)),
                handoff_blend=int(rng.integers(3,13)),
            )
            plans.append(asdict(cfg))
        return plans

    def run(self,case,delay,plan):
        self.env.lag=delay
        obs,_=self.env.reset(seed=TRAIN_SEED,options={"case":case})
        settings=SupportGait(**plan) if plan is not None else None
        while True:
            action=self.env.control(obs,self.actor,settings)
            obs,_,done,timeout,info=self.env.step(action)
            if done or timeout:
                return info

    def simulate(self,case,delay,plans):
        tr=case.trial
        features=[case.geometry.height+case.height_bias,case.geometry.tread,case.geometry.outer,
                  tr.start_y,tr.start_yaw,tr.side,delay*.02]
        labels=[]
        for plan in plans:
            info=self.run(case,delay,plan)
            if info["numeric_failure"]:
                raise ValueError("Numerical failure in stair simulation")
            labels.append([info["score"]==30,info["fallen"],False,info["timeout"]])
        return features,labels
