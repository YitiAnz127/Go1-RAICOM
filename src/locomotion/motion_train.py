"""Train a shared 3-axis Go1 velocity residual on low-speed, mixed and disturbed commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

from unified_ppo import Walk, panel
from joint_experiment import JointPPO
from course_experiment import RewardLog
from inspection_env import sample_trial, PROFILES
from course_scene import ContactSimulator
from experiment import save_json, summarize, episode
from joint_env import SpeedGuide
from go1_ground.train import bind_gpu

PRIOR = Path("runs/unified_walk_20261212/final.zip")
SEED = 1212167


def mixed(rng, i, extreme=False):
    trial = sample_trial(rng, PROFILES[i%4],rng.uniform(.36 if extreme else .45,1.13),
                         rng.uniform(0,1.6 if extreme else 1.25))
    if i%3 == 0:
        return trial
    speed = .56 if i%3==1 else 1.
    def command():
        return tuple(map(float, rng.uniform([-.3,-.21,-.72],[.41,.21,.72])*speed))
    return replace(trial,profile="low" if speed<1 else "mixed",
                   segments=tuple((t, command() if any(v) else v) for t,v in trial.segments))


class Mixed(Walk):
    def __init__(self, audit=False):
        super().__init__()
        self.audit = audit
        if audit:
            self.sim = ContactSimulator(self.sim.policy,self.sim.model)
            self.sim.enable_go1_limits()

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        r=self.np_random
        if not options:
            i=int(r.integers(12))
            options={"trial":mixed(r,i),"kick":float(r.uniform(-26,26)) if i%2 else 0.}
        self.kick=options.get("kick",getattr(self,"test_kick",0.))
        if self.audit:
            self.sim.start_limit_audit()
            self.sim.air_ticks=0
        self.ticks=0
        return super().reset(options=options)

    def step(self,action):
        if self.kick and self.ticks in (35,36,37,38,39):
            # A 100 ms lateral impulse, world-frame direction fixed within each paired run.
            self.sim.data.qvel[1] += self.kick*self.dt / self.sim.model.body_mass.sum()
        self.ticks+=1
        obs,r,d,t,info=super().step(action)
        e=info["target"]-info["measured"]
        cost=.23*min(2.,np.linalg.norm(e[:2])/.13)+.09*min(2.,abs(e[2])/.15)
        if info["stopping"]:
            cost*=1.35
        info["reward_components"]["tracking_cost"]=-cost
        return obs,r-cost,d,t,info


def export(src,path):
    p=PPO.load(src,device="cpu").policy
    layers=(p.mlp_extractor.policy_net[0],p.mlp_extractor.policy_net[2],p.action_net)
    params={}
    for i,l in enumerate(layers):
        params[f"w{i}"]=l.weight.detach().numpy()
        params[f"b{i}"]=l.bias.detach().numpy()
    v=np.random.default_rng(10).normal(size=(64,51)).astype(np.float32)
    np.testing.assert_allclose(p.predict(v,deterministic=True)[0],
                               np.stack([SpeedGuide(params)(x) for x in v]),atol=3e-6)
    np.savez(path,**params)


def setup(paths):
    global env,actors
    torch.set_num_threads(1)
    env=Mixed(audit=True)
    actors={k:SpeedGuide(np.load(v)) for k,v in paths.items()}


def evaluate(item):
    case,kick=item
    result={}
    for key,act in actors.items():
        env.test_kick=kick
        rec=episode(env,act,case)
        s=env.sim
        rec.update(kick=kick,rate_ticks=int(s.rate_excess),angle_ticks=int(s.angle_excess),
                   effort=float(s.peak_effort),steps_audited=int(s.audit_steps))
        rec["strict"]=bool(rec["completed"] and not rec["failed"] and not s.angle_excess
                           and not s.rate_excess and s.peak_effort<=1.00001)
        result[key]=rec
    return result


def assess(args,paths,name,cases):
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(paths,)) as pool:
        pairs=list(pool.map(evaluate,cases))
    summary={}
    for key in paths:
        subset=[r[key] for r in pairs]
        summary[key]=dict(**summarize(subset),strict=sum(r["strict"] for r in subset))
    save_json(args.output/f"{name}.json",dict(metrics=summary,episodes=pairs))
    print(name,summary,flush=True)
    return summary


def jobs(n,seed,strong=False):
    r=np.random.default_rng(seed)
    return [(mixed(r,i,strong),float(r.choice([-1.,1.])*r.uniform(22,42)) if strong else
             float(r.uniform(-24,24)) if i%2 else 0.) for i in range(n)]


def run(a):
    torch.set_num_threads(1)
    root=a.output
    if not a.assess:
        gpu=bind_gpu(a.gpu,3000) if a.gpu>=0 else None
        root.mkdir(exist_ok=False,parents=True)
        vec=SubprocVecEnv([lambda:Monitor(Mixed()) for _ in range(a.workers)],start_method="fork")
        try:
            if gpu:
                torch.cuda.set_per_process_memory_fraction(.032)
            old=PPO.load(PRIOR,device="cpu")
            model=JointPPO("MlpPolicy",vec,n_steps=128,batch_size=384,n_epochs=8,learning_rate=.00019,
                           gamma=old.gamma,gae_lambda=old.gae_lambda,policy_kwargs=old.policy_kwargs,
                           ent_coef=.0004,clip_range=.16,vf_coef=.34,target_kl=.019,max_grad_norm=.5,
                           seed=SEED,device="cuda" if gpu else "cpu")
            model.policy.load_state_dict(old.policy.state_dict())
            model.diagnostic_file=root/"ppo.jsonl"
            model.checkpoint_directory=root
            model.checkpoints=tuple(a.steps*i//4 for i in (1,2,3))
            save_json(root/"config.json",dict(prior=str(PRIOR),seed=SEED,steps=a.steps,gpu=gpu,
                      workers=a.workers,epochs=8,device=str(model.device)))
            model.learn(total_timesteps=a.steps,callback=RewardLog(root,"walk",SEED))
            model.save(root/"final.zip")
        finally:
            vec.close()
    sources={"prior":PRIOR,**{p.stem:p for p in sorted(root.glob("step_*.zip"))},"final":root/"final.zip"}
    paths={k:root/(k+".npz") for k in sources}
    for k,v in sources.items():
        export(v,paths[k])
    val=assess(a,paths,"val",jobs(48,SEED+1))
    winner=min(val,key=lambda k:(-val[k]["strict"],val[k]["selection_cost"] or 1e4))
    save_json(root/"selection.json",dict(winner=winner,val=val,source=str(sources[winner])))
    chosen={"prior":paths["prior"],"selected":paths[winner]}
    res={}
    for name,cases in [("new",jobs(108,SEED+2)),("push",jobs(72,SEED+3,True)),
                       ("historical",[(c,0.) for c in panel("walk","test")])]:
        res[name]=assess(a,chosen,name,cases)
        save_json(root/"summary.json",dict(winner=winner,tests=res))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--gpu",type=int,default=-1)
    p.add_argument("--steps",type=int,default=294912)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--assess",action="store_true")
    run(p.parse_args())
