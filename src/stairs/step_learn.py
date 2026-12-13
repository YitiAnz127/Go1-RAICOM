"""PPO from 12 bands of actual Go1 ascent states. All promotion tests use complete starts."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from course_experiment import RewardLog
from joint_experiment import JointPPO
from step_finish import (FinishEnv, BANK, SOURCE, OLD, read, recovery_record, summarize_finish,
                         quality,limit_ok)
from step_study import save
from go1_ground.train import bind_gpu


def worker(paths):
    global env,actors
    torch.set_num_threads(1)
    env=FinishEnv(read(OLD))
    actors={k:PPO.load(p,device="cpu") for k,p in paths.items()}


@torch.no_grad()
def check(saved):
    result={}
    for k,net in actors.items():
        env.rehearsals=[saved]
        obs,_=env.reset()
        while True:
            obs,r,d,t,info=env.step(net.predict(obs,deterministic=True)[0])
            if d or t:break
        s=env.sim
        strict=info["score"]==30 and limit_ok(s)
        result[k]=dict(id=saved["case"]["case_id"],mm=round(1000*saved["case"]["geometry"]["height"]),
                       passed=info["score"]==30,strict=bool(strict),fallen=info["fallen"],
                       violations=not limit_ok(s),timeout=bool(t),body_contact=info["stairs_body_contact"],
                       tail=recovery_record(env,info["score"]==30))
    return result


def validate(a):
    paths={"previous":SOURCE,**{p.stem:p for p in sorted(a.output.glob("step_*.zip"))},
           "final":a.output/"final.zip"}
    states=read(a.bank/"validation.json")
    with ProcessPoolExecutor(a.workers,initializer=worker,initargs=(paths,)) as pool:
        pairs=list(pool.map(check,states))
    reports={k:summarize_finish([r[k] for r in pairs]) for k in paths}
    winner=max(paths,key=lambda k:quality(reports[k]))
    save(a.output/"validation.json",dict(rows=pairs,stats=reports))
    save(a.output/"selection.json",dict(selected=winner,file=str(paths[winner]),stats=reports,
                                        note="Conditional on reaching the landing. Not a full start."))
    for k,m in reports.items():print(k,m,flush=True)
    print("selected",winner,flush=True)


def train(a):
    states=read(a.bank/"train.json")
    assert len(states)>a.workers
    np.random.default_rng(a.seed).shuffle(states)
    card=bind_gpu(a.gpu,5000) if a.gpu>=0 else None
    a.output.mkdir(exist_ok=False,parents=True)
    def make(i):
        sim=FinishEnv(read(OLD))
        sim.rehearsals=states[i::a.workers]
        sim.for_learning=True
        return Monitor(sim)
    vec=SubprocVecEnv([lambda i=i:make(i) for i in range(a.workers)],start_method="fork")
    try:
        if card:
            torch.cuda.set_per_process_memory_fraction(.05)
        prior=PPO.load(SOURCE,device="cpu")
        model=JointPPO("MlpPolicy",vec,seed=a.seed,device="cuda:0" if card else "cpu",
                     n_steps=128,batch_size=256,n_epochs=8,learning_rate=lambda f:.000022+f*.000086,
                     clip_range=.16,policy_kwargs=prior.policy_kwargs,ent_coef=.00035,vf_coef=.30,
                     gae_lambda=prior.gae_lambda,gamma=prior.gamma,max_grad_norm=.50,target_kl=.018)
        model.policy.load_state_dict(prior.policy.state_dict())
        model.diagnostic_file=a.output/"ppo.jsonl"
        model.checkpoint_directory=a.output
        model.checkpoints=tuple(a.steps*i//4 for i in range(1,4))
        save(a.output/"training.json",dict(physical_gpu=card,device=str(model.device),bank=str(a.bank),
                  n_reached=len(states),steps=a.steps,seed=a.seed,workers=a.workers,prior=str(SOURCE)))
        model.learn(total_timesteps=a.steps,callback=RewardLog(a.output,"stable_exit",a.seed))
        model.save(a.output/"final.zip")
    finally:
        vec.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--seed",type=int,default=961141)
    p.add_argument("--steps",type=int,default=442368)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bank",type=Path,default=BANK)
    p.add_argument("--gpu",type=int,default=-1)
    p.add_argument("--assess",action="store_true")
    a=p.parse_args()
    if a.steps%(4*128*a.workers):p.error("use complete checkpoint intervals")
    torch.set_num_threads(1)
    if not a.assess:train(a)
    validate(a)


if __name__=="__main__":main()
