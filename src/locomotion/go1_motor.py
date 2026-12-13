"""Shared MuJoCo velocity-to-joint controller for Go1. No external hardware writes."""
from collections import deque
from pathlib import Path
import numpy as np
from inspection_env import VENDOR,POLICY,RESIDUAL_LIMIT,COMMAND_LIMIT
from vendor.weeble.eval.sim import Policy

from src.resources import settings
ROOT=Path(__file__).resolve().parents[2]
PREV=settings(prior=True)
GUARDS=PREV["motion"]["servo"]
COMMAND=np.array([.85,.38,1.1],np.float32)
ADJUST=np.array([.22,.17,.30],np.float32)
POSE_SCALE=np.tile([.068,.135,.155],4).astype(np.float32)
N_ACT=15
N_FEAT=48+12+3+3+3+1+15


class Actor:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as src:
            self.layers=[(src[f"w{i}"],src[f"b{i}"]) for i in range(3)]
        if any(not np.isfinite(a).all() for layer in self.layers for a in layer):
            raise ValueError("Nonfinite model parameters")

    def __call__(self,x):
        for w,b in self.layers[:-1]:
            x=np.tanh(w@x+b)
        w,b=self.layers[-1]
        return np.clip(w@x+b,-1.,1.)


class Adapt:
    """A single causal residual shared across directions, turns, starts, stops and disturbances."""
    def __init__(self,sim,kind,lag=0,checkpoint=None):
        self.sim=sim
        self.kind=kind
        self.lag=lag
        if kind=="prior":checkpoint=ROOT/PREV["motion"]["weights"]
        self.actor=Actor(checkpoint) if checkpoint else None
        self.reset()

    def reset(self):
        self.previous=np.zeros(N_ACT,np.float32)
        self.measured=np.zeros(3,np.float32)
        self.prev_cmd=np.zeros(3,np.float32)
        self.queue=deque([np.asarray(self.sim.last_action,np.float32).copy() for _ in range(self.lag)])
        self.raw=None

    def observe(self,cmd,noise=None):
        goal=np.asarray(cmd,np.float32)
        if not np.isfinite(goal).all():raise ValueError("Invalid velocity")
        self.raw=self.sim.observe(goal).copy()
        if noise is not None:
            self.raw[:33]+=noise
        measured=self.raw[[0,1,5]]
        self.measured+=.23*(measured-self.measured)
        self.goal=goal
        self.nominal=self.sim.policy.action(self.raw)
        obs=self.sim.policy.normalize(self.raw).copy()
        obs[45:48]*=1.8
        error=(self.goal-self.measured)/ADJUST
        return np.clip(np.concatenate([obs,self.nominal,self.measured/ADJUST,error,self.prev_cmd/ADJUST,
                         np.array([self.lag],np.float32),self.previous]),-5.,5.).astype(np.float32)

    def commands(self,features,correction=None):
        stopping=not np.any(self.goal)
        if self.kind=="prior":
            adjustment=self.actor(np.concatenate([self.raw,self.previous[:3]]))
            self.previous[:3]=adjustment
            ref=np.clip(self.goal+adjustment*RESIDUAL_LIMIT*(.6 if stopping else 1.),-COMMAND_LIMIT,COMMAND_LIMIT)
            x=self.raw.copy()
            x[45:48]=ref
            act=self.sim.policy.action(x)
        elif self.kind=="rough":
            ref=self.goal
            act=self.nominal
        elif self.kind=="bias":
            ref=self.goal.copy()
            ref[0]+=.075*np.clip(ref[0]/.08,-1.,1.)*np.clip((.45-abs(ref[0]))/.30,0,1)
            ref[2]*=1.12
            ref=np.clip(ref,-COMMAND,COMMAND)
            x=self.raw.copy()
            x[45:48]=ref
            act=self.sim.policy.action(x)-.08335*np.clip(x[21:33]/self.sim.max_rate,-1,1)
        elif self.kind=="residual":
            corr=self.actor(features) if correction is None else np.asarray(correction,dtype=np.float32)
            if corr.shape!=(N_ACT,) or not np.isfinite(corr).all():raise ValueError("Invalid policy output")
            corr=np.clip(corr,-1.,1.)
            gain=.64 if stopping else 1.
            u=self.previous+.72*(corr-self.previous)
            ref=np.clip(self.goal+ADJUST*gain*u[:3],-COMMAND,COMMAND)
            x=self.raw.copy()
            x[45:48]=ref
            act=self.sim.policy.action(x)+POSE_SCALE*gain*u[3:]
            self.previous=u
        else:raise ValueError(self.kind)
        self.prev_cmd=self.goal.copy()
        self.queue.append(np.clip(act,-1.,1.))
        return ref,self.queue.popleft()

    def apply(self,goal):
        self.sim.step(*self.commands(self.observe(goal)))
