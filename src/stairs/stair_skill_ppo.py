"""Learn phase-dependent stair commands with full-clear rewards and grouped holdouts."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from bar_tune import Hop
from experiment import save_json
from joint_benchmark import DelayedEnv
from joint_data import TRAIN_SEED, training_cases
from joint_env import SpeedGuide
from joint_experiment import JointPPO, CurriculumLog
from large_course_fit import cases_for
from stair_preview import JointActorNumpy

PREVIOUS = Path("runs/joint_stairs_20261209")
ACTIONS = 10
REPEAT = 4


class StairSkill(DelayedEnv):
    def __init__(self, bank, rank=0, workers=1):
        with np.load(PREVIOUS/"speed_guide.npz") as f:
            speed=SpeedGuide(f)
        cfg=json.loads((PREVIOUS/"config.json").read_text())
        super().__init__(task="stairs",bank=bank,speed_guide=speed,hop=Hop(**cfg["hop_parameters"]),rank=rank,workers=workers)
        self.gait=JointActorNumpy(PPO.load(PREVIOUS/"weight_mix_25.zip",device="cpu").policy)
        self.skill=np.zeros(ACTIONS,np.float32)
        self.motor_space=self.action_space
        self.action_space=spaces.Box(-1.,1.,(ACTIONS,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(71,),dtype=np.float32)
        self.live=False

    def reset(self, *, seed=None, options=None):
        self.skill.fill(0)
        self.tiers=np.zeros(4)
        self.now_tiers=np.zeros(4)
        self.physics_ticks=0
        self.last_velocity=0.
        self.live=False
        self.lag=int(options["lag"]) if options and "lag" in options else 0
        obs,_=super().reset(seed=seed,options=options)
        self.live=True
        if not options:
            self.lag=int(self.np_random.integers(2))
        self.motor_observation=obs
        return self._skill_obs(),{}

    def _stair_command(self,command,xy,yaw):
        command=super()._stair_command(command,xy,yaw)
        if self.live:
            command=command.copy()
            command[0]=np.clip(command[0]*(1+.76*self.skill[0])+ .08*self.skill[1],-.45,1.15)
            command[1]=np.clip(command[1]+.14*self.skill[2],-.38,.38)
            command[2]=np.clip(command[2]+.32*self.skill[3],-.96,.96)
        return command

    def _skill_obs(self):
        m=self.motor_observation
        rotation=self.sim.data.xmat[self.trunk].reshape(3,3)
        phase=[self.layout.riser*10, self.layout.stair_halves[0], self.trial.side, self.path_index,
               self.layout.entry_x-self.sim.data.qpos[0], rotation[2,0], rotation[2,1], self.last_velocity,
               np.sin(self.step_count*.39), np.cos(self.step_count*.39)]
        return np.concatenate((m[:33],m[48:56],self.now_tiers/3,self.tiers/3,self.skill,phase,m[64:66])).astype(np.float32)

    def _motor_action(self,obs):
        base=self.gait(obs)
        target=(self.sim.default_pose+.5*base).reshape(4,3)
        actual=self.sim.data.qpos[7:].reshape(4,3)
        forward=self._toe_forward(target)-self._toe_forward(actual)
        swing=np.clip((forward-.003)/.050,0,1)
        flex=np.repeat([self.skill[4],self.skill[5]],2)*swing
        support=np.repeat([self.skill[6],self.skill[7]],2)*(1-swing)
        correction=np.zeros((4,3))
        correction[:,1]=.24*flex+.085*support
        correction[:,2]=-.49*flex-.21*support
        correction[:,1]+=np.repeat([self.skill[8], self.skill[9]],2)*.18*swing
        return np.clip(base+correction.ravel(),-2.,2.).astype(np.float32)

    def step(self,action):
        previous=self.skill.copy()
        self.skill += .70*(np.clip(action,-1,1)-self.skill)
        components={}
        rear_before=self.tiers[2:].copy()
        obs=self._observation() if np.any(self.skill != previous) else self.motor_observation
        for _ in range(REPEAT):
            motor=self._motor_action(obs)
            m,_,done,timeout,info=super().step(motor)
            self.motor_observation=m
            obs=m
            self.physics_ticks+=1
            self.now_tiers=np.maximum(self.sim.contact_levels,0)
            self.tiers=np.maximum(self.tiers,self.now_tiers)
            self.last_velocity=float(self.sim.data.qvel[0]) if not info["numeric_failure"] else 0.
            for k,v in info["reward_components"].items():
                components[k]=components.get(k,0.)+v
            if done or timeout:
                break
        components["rear_tiers"]=.85*float(np.sum(self.tiers[2:]-rear_before))
        components["skill_effort"]=-.015*float(self.skill @ self.skill)
        components["skill_change"]=-.045*float(np.mean((self.skill-previous)**2))
        components["finish_bonus"]=18.*(info["score"]==30)
        components["stall_timeout"]=-7.*float(timeout)
        info["reward_components"]=components
        info["physics_ticks"]=self.physics_ticks
        obs=np.zeros(71,np.float32) if info["numeric_failure"] else self._skill_obs()
        return obs,float(sum(components.values())),done,timeout,info

def bank_for_training():
    bank=training_cases("stairs",case_count=3072)
    rng=np.random.default_rng(np.random.SeedSequence([TRAIN_SEED,3181]))
    heights=((.030,.041,.048,.054,.058),(.041,.050,.060,.070,.077),
             (.048,.059,.069,.077,.081,.085,.091))
    return [replace(case,geometry=replace(case.geometry,height=float(rng.choice(heights[case.stage])))) for case in bank]


def evaluate(env,cases,model):
    rows=[]
    for case,lag in cases:
        obs,_=env.reset(seed=TRAIN_SEED,options={"case":case,"lag":lag})
        reward=0.
        while True:
            act=np.zeros(ACTIONS,np.float32) if model is None else model.predict(obs,deterministic=True)[0]
            obs,r,done,timeout,info=env.step(act)
            reward+=r
            if done or timeout:
                rows.append({"case":case.to_json(),"delay":lag,"reward":reward,**info})
                break
    metrics={"n":len(rows),"full":sum(r["score"]==30 for r in rows),"partial":sum(r["score"]==20 for r in rows),
             "falls":sum(r["fallen"] for r in rows),"timeout":sum(r["timeout"] for r in rows),
             "off_course":sum(r["off_course"] for r in rows),"numeric":sum(r["numeric_failure"] for r in rows),
             "reward":float(np.mean([r["reward"] for r in rows]))}
    return {"metrics":metrics,"episodes":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=147456)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not 1<=a.workers<=16 or a.steps%(128*a.workers) or a.steps<128*a.workers or a.epochs<=0:
        p.error("Invalid worker count, rollout length or number of epochs")
    torch.set_num_threads(1)
    a.output.mkdir(parents=True,exist_ok=False)
    bank=bank_for_training()
    save_json(a.output/"config.json",{"seed":TRAIN_SEED,"scenes":len(bank),"macro_steps":a.steps,
              "motor_ticks_per_action":REPEAT,"ppo_epochs":a.epochs,"workers":a.workers,"source":str(PREVIOUS)})
    save_json(a.output/"training_cases.json",[c.to_json() for c in bank])
    factories=[lambda i=i:Monitor(StairSkill(bank,i,a.workers)) for i in range(a.workers)]
    vec=SubprocVecEnv(factories,start_method="fork")
    try:
        model=JointPPO("MlpPolicy",vec,seed=TRAIN_SEED,device="cpu",n_steps=128,batch_size=128,
                       n_epochs=a.epochs,learning_rate=.00016,gamma=.985,gae_lambda=.94,clip_range=.16,
                       vf_coef=.32,ent_coef=.0015,max_grad_norm=.5,target_kl=.018,
                       policy_kwargs={"net_arch":{"pi":[96,64],"vf":[128,64]},"log_std_init":-.95})
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
        model.diagnostic_file=a.output/"ppo.jsonl"
        model.checkpoint_directory=a.output
        stride=a.workers*128
        points=sorted({max(1,int(round(a.steps/stride*f)))*stride for f in (.33,.66)})
        model.checkpoints=tuple(points)
        model.learn(total_timesteps=a.steps,callback=CurriculumLog(a.output,"stair_skill",a.steps))
        model.save(a.output/"final.zip")
    finally:
        vec.close()
    evalenv=StairSkill(())
    models={"previous":None,"final":PPO.load(a.output/"final.zip",device="cpu")}
    for point in points:
        name=f"step_{point:07d}"
        models[name]=PPO.load(a.output/f"{name}.zip",device="cpu")
    val={}
    vc=cases_for("stairs","validation",2 if a.smoke else 36)
    for name,m in models.items():
        result=evaluate(evalenv,vc,m)
        val[name]=result["metrics"]
        save_json(a.output/f"validation_{name}.json",result)
        print(json.dumps({"event":"validation","model":name,**val[name]}),flush=True)
    def rank(name):
        r=val[name]
        return -r["full"],-r["partial"],r["falls"],r["timeout"]
    selected=min(models,key=rank)
    challenger=min((k for k in models if models[k] is not None),key=rank)
    save_json(a.output/"selection.json",{"selected":selected,"challenger":challenger,"validation":val})
    result={}
    for name in ("previous",challenger):
        result[name]=evaluate(evalenv,cases_for("stairs","test",2 if a.smoke else 96),models[name])
        print(json.dumps({"event":"test","model":name,**result[name]["metrics"]}),flush=True)
    save_json(a.output/"summary.json",{"selected":selected,"challenger":challenger,"validation":val,"test":result})


if __name__=="__main__":
    main()
