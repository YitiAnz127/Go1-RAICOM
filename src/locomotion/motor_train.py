"""Train one bounded velocity and joint correction across different Go1 surfaces."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import json
import hashlib
from dataclasses import asdict
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from course_experiment import RewardLog
from joint_experiment import JointPPO
from motor_env import MotorEnv,trial,TYPES,MOTIONS,episode,aggregate
from go1_motor import Actor,N_ACT,N_FEAT,GUARDS
from go1_ground.train import bind_gpu
from outdoor_fit import save


class Curriculum(RewardLog):
    stage=-1
    def _on_rollout_start(self):
        f=self.num_timesteps/self.model._total_timesteps
        stage=0 if f<.12 else 1 if f<.48 else 2
        if self.stage!=stage:
            self.stage=stage
            self.training_env.env_method("set_stage",stage)
            print("training level",stage,self.num_timesteps,flush=True)


def export(f):
    p=PPO.load(f,device="cpu").policy
    layers=[l for l in p.mlp_extractor.policy_net if isinstance(l,torch.nn.Linear)]+[p.action_net]
    assert len(layers)==3
    params={}
    for i,l in enumerate(layers):
        params[f"w{i}"]=l.weight.detach().cpu().numpy()
        params[f"b{i}"]=l.bias.detach().cpu().numpy()
    out=f.with_suffix(".npz")
    np.savez(out,**params)
    probe=np.random.default_rng(200).normal(size=(128,N_FEAT)).astype(np.float32)
    result=p.predict(probe,deterministic=True)[0]
    act=Actor(out)
    np.testing.assert_allclose(result,np.asarray([act(x) for x in probe]),atol=5e-6,rtol=5e-6)
    return out


def train(a):
    gpu=bind_gpu(a.gpu,5500) if a.gpu>=0 else None
    root=a.output
    root.mkdir(exist_ok=False,parents=True)
    vec=SubprocVecEnv([lambda:Monitor(MotorEnv(training=True)) for _ in range(a.workers)],start_method="fork")
    try:
        if gpu:torch.cuda.set_per_process_memory_fraction(.045)
        agent=JointPPO("MlpPolicy",vec,device="cuda" if gpu else "cpu",seed=a.seed,n_steps=192,
               batch_size=384,n_epochs=6,learning_rate=lambda f:.000045+f*.00028,
               gamma=.984,gae_lambda=.945,vf_coef=.40,ent_coef=.0007,
               max_grad_norm=.7,clip_range=.18,target_kl=.022,
               policy_kwargs=dict(net_arch=[128,96],log_std_init=-1.12))
        torch.nn.init.zeros_(agent.policy.action_net.weight)
        torch.nn.init.zeros_(agent.policy.action_net.bias)
        if a.prior:
            old=PPO.load(a.prior,device="cpu")
            agent.policy.load_state_dict(old.policy.state_dict())
        agent.diagnostic_file=root/"ppo.jsonl"
        agent.checkpoint_directory=root
        agent.checkpoints=tuple(a.steps*i//4 for i in (1,2,3))
        save(root/"training.json",dict(steps=a.steps,workers=a.workers,physics_substeps=10,
                   device=str(agent.device),seed=a.seed,levels=[.12,.48,1.],base="go1-walk-rough-s0",
                   warm_start=str(a.prior) if a.prior else None,card=gpu,servo=GUARDS,
                   states=N_FEAT,outputs=N_ACT))
        agent.learn(total_timesteps=a.steps,callback=Curriculum(root,"go1_ground",a.seed))
        agent.save(root/"final.zip")
    finally:vec.close()


def setup(policies):
    global ENVS
    torch.set_num_threads(1)
    ENVS={name:MotorEnv("residual" if path else name,path) for name,path in policies.items()}


def run(c):
    return {k:episode(sim,c) for k,sim in ENVS.items()}


def scenarios(seed,n,level):
    # Cover every surface / motion / lag combination; fresh randomness for all three folds.
    rng=np.random.default_rng(seed)
    return [trial(int(rng.integers(2**32,2**40)),level,ground,move,delay)
            for i in range(n) for ground in TYPES for move in MOTIONS for delay in (0,1)]


def assess(a,name,policies,scenes):
    out=a.output
    save(out/(name+"_cases.json"),list(map(asdict,scenes)))
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(policies,)) as pool:
        pairs=list(pool.map(run,scenes))
    groups={"overall":pairs,"all_complete":[r for r in pairs if all(x["complete"] for x in r.values())]}
    for typ,values in (("motion",MOTIONS),("surface",TYPES),("lag",(0,1))):
        for v in values:
            groups[str(v)]=[r for r in pairs if next(iter(r.values()))[typ]==v]
    metrics={k:{p:aggregate([r[p] for r in group]) for p in policies} for k,group in groups.items()}
    save(out/f"{name}.json",dict(metrics=metrics,episodes=pairs))
    print(name,[(p,r["strict"],r["falls"],round(r.get("cost",1e4),3),round(r.get("linear",1e4),3)) for p,r in metrics["overall"].items()],flush=True)
    return metrics["overall"]


def select(a):
    candidates={f.stem:export(f) for f in sorted(a.output.glob("step_*.zip"))}
    candidates["final"]=export(a.output/"final.zip")
    val=assess(a,"validation",candidates,scenarios(9754001,2,2))
    def rank(m):
        return (m.get("cost",1e4)+.14*(m["n"]-m["strict"])+.35*m["terminated"],m['angle'],m['rate'])
    key=min(val,key=lambda k:rank(val[k]))
    selection=dict(index=key,path=str(candidates[key]),validation=val,
        sha256=hashlib.sha256(candidates[key].read_bytes()).hexdigest())
    save(a.output/"selection.json",selection)
    policies=dict(prior=None,rough=None,bias=None,trained=candidates[key])
    report=dict(selected=key,tests={})
    for name,scenes in (("nominal",scenarios(9754101,3,1)),("stress",scenarios(9754201,4,2))):
        report["tests"][name]=assess(a,name,policies,scenes)
        save(a.output/"summary.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--steps",type=int,default=1179648)
    p.add_argument("--seed",type=int,default=9753101)
    p.add_argument("--gpu",type=int,default=-1)
    p.add_argument("--prior",type=Path)
    p.add_argument("--assess",action="store_true")
    a=p.parse_args()
    if a.steps%(192*a.workers*4) or (192*a.workers)%384:p.error("Invalid rollout size")
    torch.set_num_threads(1)
    if not a.assess:train(a)
    select(a)
