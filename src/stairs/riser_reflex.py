"""Per-leg placement residuals for the Go1 turn and stair descent.

Only relative registered terrain, foot kinematics and existing inertial / joint
observations enter the actor. Contact forces are used for reward and auditing.
"""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from joint_experiment import JointPPO
from course_experiment import RewardLog
from step_finish import FinishEnv,BANK,read,recovery_record,limit_ok,summarize_finish
from step_optimize import Meter
from riser_contact import MANIFEST,CHOICE
from outdoor_fit import save
from course_scene import FOOT_NAMES,FOOT_RADIUS

N_A=16
N_X=84


class Reflex(FinishEnv):
    def __init__(self,cfg):
        self.correction=np.zeros(8,np.float32)
        self.velocity_slices={}
        super().__init__(cfg)
        self.observation_space=spaces.Box(-np.inf,np.inf,(N_X,),np.float32)
        self.action_space=spaces.Box(-1.,1.,(N_A,),np.float32)

    def fresh(self,case,lag):
        self.correction.fill(0.)
        super().fresh(case,lag)
        self.sim.__class__=Meter
        self.sim.reset_contacts()
        self.velocity_slices=[slice(int(self.sim.model.sensor(n+"_global_linvel").adr[0]),
                                    int(self.sim.model.sensor(n+"_global_linvel").adr[0])+3)
                              for n in FOOT_NAMES]

    def reset(self,*,seed=None,options=None):
        obs,_=super().reset(seed=seed,options=options)
        self.sim.reset_contacts()
        return obs,{}

    def features(self):
        old=super().features()
        if not self.velocity_slices:return np.pad(old,(0,N_X-len(old)))
        s=self.sim
        feet=s.data.geom_xpos[s.feet_ids]
        direction=self.trial.side
        # The inferred edge and height include the same registration error as the earlier policy.
        relative=direction*(feet[:,1]-self.bias[1])
        delta=relative[:,None]-np.array(self.layout.stair_halves)[None,:]
        near=delta[np.arange(4),np.argmin(abs(delta),axis=1)]
        height=feet[:,2]-FOOT_RADIUS-self._surface_height(feet[:,:2])
        speed=np.array([s.data.sensordata[q] for q in self.velocity_slices])
        extra=np.concatenate((near*9.,height*9.,speed[:,1]*direction,speed[:,2],self.correction))
        return np.concatenate((old,np.clip(extra,-3.,3.))).astype(np.float32)

    def _actuate(self,action,xy,yaw,to_body):
        if self.active:
            q=action.copy().reshape(4,3)
            lift=.35*self.correction[:4]
            forward=.235*self.correction[4:]
            q[:,1]+=.5*lift-forward
            q[:,2]-=lift
            action=np.clip(q.ravel(),-2.,2.)
        return super()._actuate(action,xy,yaw,to_body)

    def step(self,action):
        saved=self.correction.copy()
        self.correction+=.65*(np.clip(action[8:],-1.,1.)-self.correction)
        s=self.sim
        previous=s.nonfoot_impulse
        previous_peak=s.nonfoot_peak
        obs,r,done,timeout,info=super().step(action[:8])
        if info["numeric_failure"]:raise FloatingPointError("Nonfinite trajectory")
        if self.for_learning:
            imp=max(0.,s.nonfoot_impulse-previous)
            extra={"touch":-2.2*float(previous<1e-6 and imp>1e-6),
                   "pressure":-1.05*min(4.,imp)-.006*min(380.,s.nonfoot_peak-previous_peak),
                   "foot_adjustment":-.022*float(self.correction@self.correction)
                                     -.030*float(np.sum((self.correction-saved)**2))}
            info["reward_components"].update(extra)
            r+=sum(extra.values())
        return obs,float(r),done,timeout,info


def transfer(old,agent):
    ref=old.policy.state_dict()
    new=agent.policy.state_dict()
    for k,v in new.items():
        pre=ref[k]
        if pre.shape==v.shape:
            v.copy_(pre)
        else:
            assert v.ndim==pre.ndim and all(x>=y for x,y in zip(v.shape,pre.shape))
            v.fill_(-1.55 if k=="log_std" else 0.)
            v[tuple(slice(0,m) for m in pre.shape)].copy_(pre)
    agent.policy.load_state_dict(new)
    x=np.random.default_rng(13809192).normal(0,.5,(96,N_X)).astype(np.float32)
    y=agent.predict(x,deterministic=True)[0]
    np.testing.assert_allclose(y[:,:8],old.predict(x[:,:60],deterministic=True)[0],rtol=2e-6,atol=2e-6)
    assert not y[:,8:].any()


def setup(paths):
    global models,sim,control
    torch.set_num_threads(1)
    models={k:PPO.load(f,device="cpu") for k,f in paths.items()}
    sim=Reflex(MANIFEST)
    control=FinishEnv(MANIFEST)


@torch.inference_mode()
def cached_test(entry):
    paired={}
    for k,model in models.items():
        if k=="old":
            env=control
        else:
            env=sim
        env.rehearsals=[entry]
        obs,_=env.reset()
        if k=="old":
            env.sim.__class__=Meter
            env.sim.reset_contacts()
        while True:
            obs,_,done,timeout,info=env.step(model.predict(obs,deterministic=True)[0])
            if done or timeout:break
        s=env.sim
        ok=info["score"]==30
        bounded=limit_ok(s)
        paired[k]=dict(case=entry["case"]["case_id"],mm=round(1000*entry["case"]["geometry"]["height"]),
            passed=ok,strict=bool(ok and bounded),fallen=info["fallen"],timeout=bool(timeout),
            violations=not bounded,body_contact=bool(s.nonfoot_impulse>1.e-6),impulse=s.nonfoot_impulse,
            peak=s.nonfoot_peak,tail=recovery_record(env,ok))
    return paired


def evaluate(a):
    weights={"old":MANIFEST["stairs"],**{p.stem:p for p in sorted(a.output.glob('step_*.zip'))},
             "final":a.output/"final.zip"}
    bank=read(BANK/"validation.json")
    with ProcessPoolExecutor(a.workers,initializer=setup,initargs=(weights,)) as pool:
        data=list(pool.map(cached_test,bank))
    results={}
    for k in weights:
        rows=[d[k] for d in data]
        m=summarize_finish(rows)
        m["clean_stable"]=sum(r["strict"] and r["tail"]["stable"] and not r["body_contact"] for r in rows)
        m["mean_impulse"]=float(np.mean([r["impulse"] for r in rows]))
        m["peak_p95"]=float(np.percentile([r["peak"] for r in rows],95))
        results[k]=m
        print(k,m,flush=True)
    def value(k):
        m=results[k]
        return (m["stable"]+.20*m["hard_stable"]+.32*m["clean_stable"]-.3*m["violations"]
                -.65*(m["fallen"]+m["tail_falls"])-1.8*m["mean_impulse"]-.016*m["peak_p95"])
    key=max(weights,key=value)
    save(a.output/"validation.json",dict(metrics=results,episodes=data))
    save(a.output/"selection.json",dict(selected=key,file=str(weights[key]),metrics=results))
    print("frozen",key,flush=True)


def train(a):
    states=read(BANK/"train.json")
    rng=np.random.default_rng(a.seed)
    rng.shuffle(states)
    a.output.mkdir(exist_ok=False,parents=True)
    def make(i):
        e=Reflex(MANIFEST)
        e.for_learning=True
        e.rehearsals=states[i::a.workers]
        return Monitor(e)
    vec=SubprocVecEnv([lambda i=i:make(i) for i in range(a.workers)],start_method="fork")
    try:
        old=PPO.load(MANIFEST["stairs"],device="cpu")
        net=JointPPO("MlpPolicy",vec,device="cpu",seed=a.seed,n_steps=128,n_epochs=7,batch_size=256,
               gamma=old.gamma,gae_lambda=old.gae_lambda,policy_kwargs=old.policy_kwargs,
               learning_rate=lambda f:.000017+.000072*f,clip_range=.15,ent_coef=.0002,vf_coef=.27,
               max_grad_norm=.48,target_kl=.017)
        transfer(old,net)
        net.diagnostic_file=a.output/"ppo.jsonl"
        net.checkpoint_directory=a.output
        net.checkpoints=tuple(a.steps*i//4 for i in (1,2,3))
        save(a.output/"protocol.json",dict(seed=a.seed,prior=MANIFEST["stairs"],steps=a.steps,
             workers=a.workers,train_reached=len(states),device="cpu",obs=N_X,actions=N_A))
        net.learn(total_timesteps=a.steps,callback=RewardLog(a.output,"contact_aware",a.seed))
        net.save(a.output/"final.zip")
    finally:vec.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=442368)
    p.add_argument("--seed",type=int,default=13782000)
    p.add_argument("--assess",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.steps%(a.workers*512) or a.workers%2:p.error("nonintegral checkpoint interval")
    if not a.assess:train(a)
    evaluate(a)
