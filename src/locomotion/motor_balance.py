"""Risk-aware Go1 gait fine-tuning on continuous bumpy, banked and mixed sections."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
import json
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from motor_train import export,scenarios,assess,Curriculum,bind_gpu,JointPPO,save
from motor_env import MotorEnv,trial,TYPES,MOTIONS
from go1_motor import GUARDS

Q1=Path("runs/motor_q1")


def sustained(c):
    r=np.random.default_rng(c.seed+617)
    vy=float(r.uniform(-.07,.07))
    wz=float(r.uniform(-.22,.22))
    return replace(c,motion="sustain",segments=(
        (225,(float(r.uniform(.255,.495)),vy,wz)),(60,(0.,0.,0.)),
        (138,(float(r.uniform(.20,.41)),-vy,-wz)),(60,(0.,0.,0.))))


class RobustEnv(MotorEnv):
    def reset(self,*,seed=None,options=None):
        if seed is not None:self.np_random=np.random.default_rng(seed)
        rng=self.np_random
        if not options:
            level=1 if rng.random() < (.42,.25,.20)[self.stage] else 2
            known=float(rng.random())<(.42,.54,.56)[self.stage]
            road=("rubble","mixed","mixed","cross_slope")[int(rng.integers(4))] if known else None
            c=trial(int(rng.integers(1,2**32)),level,road)
            if rng.random()<(.16,.30,.42)[self.stage]:
                c=sustained(c)
            if self.stage>0 and known and rng.random()<.7:
                c=replace(c,start_x=float(rng.uniform(1.35,9.8)))
            options=dict(case=c)
        obs,info=super().reset(options=options)
        self.slow=np.zeros(3)
        return obs,info

    def step(self,act):
        obs,r,d,t,info=super().step(act)
        x=self.sim.data
        pitch_roll_speed=float(np.linalg.norm(x.qvel[3:5]))
        up=x.xmat[self.body,8]
        velocity=x.qvel[:3]
        self.slow+=.16*(velocity-self.slow)
        excess=max(0.,pitch_roll_speed-.30)
        # Clip all shaping terms so deliberate termination cannot become favourable.
        extra={"stability":-.20*min(2.,pitch_roll_speed**2)-.33*min(1.5,excess**2),
               "slip":-.08*min(2.,float(np.linalg.norm(velocity[:2]-self.slow[:2]))**2/.0225),
               "upright":-.42*min(2.,max(0.,.988-up)/.054),
               "bob":-.11*min(2.,(velocity[2]/.18)**2),
               "risk":-31.*d-1.5*float(self.sim.hard_floor)-.25*float(self.sim.leg_floor)}
        info["reward_components"].update(extra)
        return obs,float(r+sum(extra.values())),d,t,info


def train(a):
    old=Q1/(json.loads((Q1/"selection.json").read_text())["index"]+".zip")
    card=bind_gpu(a.gpu,6000) if a.gpu>=0 else None
    root=a.output
    root.mkdir(exist_ok=False,parents=True)
    vec=SubprocVecEnv([lambda:Monitor(RobustEnv(training=True)) for _ in range(a.workers)],start_method="fork")
    try:
        if card:torch.cuda.set_per_process_memory_fraction(.04)
        prior=PPO.load(old,device="cpu")
        agent=JointPPO("MlpPolicy",vec,device="cuda" if card else "cpu",seed=a.seed,n_steps=192,
                    batch_size=384,n_epochs=6,learning_rate=lambda f:.000022+f*.000114,
                    gamma=.992,gae_lambda=.956,vf_coef=.35,ent_coef=.00025,
                    max_grad_norm=.55,clip_range=.15,target_kl=.014,policy_kwargs=prior.policy_kwargs)
        agent.policy.load_state_dict(prior.policy.state_dict())
        agent.diagnostic_file=root/"ppo.jsonl"
        agent.checkpoint_directory=root
        agent.checkpoints=tuple(a.steps*i//6 for i in range(1,6))
        save(root/"training.json",dict(steps=a.steps,seed=a.seed,source=str(old),device=str(agent.device),
             workers=a.workers,card=card,servo=GUARDS,trajectory_modes=[*MOTIONS,"sustain"]))
        agent.learn(total_timesteps=a.steps,callback=Curriculum(root,"terrain_balance",a.seed))
        agent.save(root/"final.zip")
    finally:
        vec.close()


def long_panel(seed,n):
    rng=np.random.default_rng(seed)
    return [sustained(trial(int(rng.integers(2**40,2**44)),2,k,latency=j)) for i in range(n)
            for j in (0,1) for k in ("rubble","mixed","roots","cross_slope")]


def select(a):
    candidates={f.stem:export(f) for f in sorted(a.output.glob("step_*.zip"))}
    candidates["final"]=export(a.output/"final.zip")
    old=Path(json.loads((Q1/"selection.json").read_text())["path"])
    candidates["q1"]=old
    val=assess(a,"validation",candidates,scenarios(9756601,2,2)+long_panel(9756605,12))
    def rank(m):
        return (m["n"]-m["strict"]+.5*m["terminated"]+m["angular95"]*.09+2.*m["cost"],m["angular95"])
    key=min(candidates,key=lambda k:rank(val[k]))
    save(a.output/"selection.json",dict(selected=key,path=str(candidates[key]),validation=val))
    policies=dict(rough=None,bias=None,q1=old,trained=candidates[key])
    report=dict(selected=key,tests={})
    for tag,data in (("nominal",scenarios(9756711,3,1)),("stress",scenarios(9756771,5,2)),
                     ("sustained",long_panel(9756801,20))):
        report["tests"][tag]=assess(a,tag,policies,data)
        save(a.output/"summary.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=1769472)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--gpu",type=int,default=-1)
    parser.add_argument("--seed",type=int,default=9755601)
    parser.add_argument("--assess",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    if a.steps%(6*a.workers*192) or (a.workers*192)%384:parser.error("invalid rollout size")
    torch.set_num_threads(1)
    if not a.assess:train(a)
    select(a)
