"""Train for sustained progress, stance slip and postural stability on rugged rigid terrain."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace,asdict
from pathlib import Path
import math
import numpy as np
import torch
import mujoco
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from foot_feedback import FootFeedback,FOOT_FEATS
from motor_env import MotorEnv,trial,episode,aggregate
from motor_train import JointPPO,Curriculum,scenarios
from go1_motor import Actor,GUARDS
from outdoor_fit import save


def walking(seed,group=None,hard=None,lag=None):
    rng=np.random.default_rng(seed+570)
    if group is None:group=str(rng.choice(("mixed","rubble","mixed","rubble","roots","cross_slope","ripples")))
    if hard is None:hard=bool(rng.random()<.80)
    level=2 if hard else 1
    if lag is None:lag=int(rng.random()<.34)
    c=trial(seed,level,group,"travel",lag)
    u=lambda a,b:float(rng.uniform(a,b))
    v=u(.31,.54)
    active=[]
    for j in range(5):
        active.append((int(rng.integers(65,105)),(v+u(-.045,.03),0.,0.)))
        if j in (1,3) and rng.random()<.40:
            active.append((int(rng.integers(15,48)),(0.,0.,0.)))
    active.append((55,(0.,0.,0.)))
    return replace(c,orientation=u(-.175,.175),motion="terrain",
        friction=u(.36,.56) if hard else u(.56,.90),payload=u(.65,1.34) if hard else u(.15,.78),
        start_x=u(1.2,10.2),start_y=u(-.55,.55),noise=u(.25,1.),segments=tuple(active))


class MovingBody(MotorEnv):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.observation_space=spaces.Box(-5.,5.,shape=(FOOT_FEATS,),dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        if seed is not None:self.np_random=np.random.default_rng(seed)
        rng=self.np_random
        if options is None:
            i=int(rng.integers(2**33,2**37))
            if rng.random()<.19:
                c=trial(i,1 if self.stage==0 else 2)
            else:
                c=walking(i,hard=bool(rng.random() < (.48,.76,.90)[self.stage]))
            options={"case":c}
        # Reuse identical initialisation, dynamics, load and observation noise.
        super().reset(options=options)
        self.motor=FootFeedback(self.sim,"residual",self.case.latency,self.checkpoint)
        self.contact_force=np.zeros(6)
        self.twist=np.zeros(6)
        return self.observe(),{}

    def observe(self):
        if self.case.motion=="terrain" and self.t%5==0:
            v=self.commands[self.t,0]
            mat=self.sim.data.xmat[self.body].reshape(3,3)
            yaw=math.atan2(mat[1,0],mat[0,0])
            # Same heading-hold abstraction as an external local waypoint.
            self.commands[self.t:self.t+5,2]=np.where(self.commands[self.t:self.t+5,0]>0,
                      np.clip(-1.85*yaw-.15*self.sim.data.qvel[5],-.59,.59),0.)
        return super().observe()

    def step(self,act):
        obs,r,d,t,info=super().step(act)
        if self.training:
            s=self.sim
            data=s.data
            tilt=1.-float(data.xmat[self.body,8])
            spin=float(np.linalg.norm(data.qvel[3:5]))
            slip=0.
            for j,contact in enumerate(data.contact):
                if contact.efc_address<0:continue
                a,b=int(contact.geom1),int(contact.geom2)
                if a in s.feet:a,b=b,a
                if b not in s.feet:continue
                mujoco.mj_contactForce(s.model,data,j,self.contact_force)
                if self.contact_force[0]<5.:continue
                mujoco.mj_objectVelocity(s.model,data,mujoco.mjtObj.mjOBJ_GEOM,b,self.twist,0)
                speed=self.twist[3:]+np.cross(self.twist[:3],contact.pos-data.geom_xpos[b])
                n=contact.frame[:3]
                slip=max(slip,float(np.linalg.norm(speed-(speed@n)*n)))
            extra=dict(
                stance=-.29*min(2.,max(0.,slip-.06)/.47),
                attitude=-.31*min(2.,max(0.,tilt-.009)/.035),
                rotation=-.25*min(2.,max(0.,spin-.29)**2),
                smooth_z=-.095*min(2.,(data.qvel[2]/.20)**2),
                integrity=-.45*float(s.leg_floor)-40.*d,
                alive=.31*float(not d),
                progress=.39*float(np.clip(data.qvel[0]/.40,0.,1.1)) if self.case.motion=="terrain" and
                           self.commands[self.t-1,0]>0 else 0.)
            info["reward_components"].update(extra)
            r+=sum(extra.values())
        if d or t:obs=np.zeros(FOOT_FEATS,np.float32)
        return obs,float(r),d,t,info


def export(src):
    actor=PPO.load(src,device="cpu").policy
    tensors={}
    for i,layer in enumerate((actor.mlp_extractor.policy_net[0],actor.mlp_extractor.policy_net[2],actor.action_net)):
        tensors["w"+str(i)]=layer.weight.detach().numpy()
        tensors["b"+str(i)]=layer.bias.detach().numpy()
    f=src.with_suffix(".npz")
    np.savez(f,**tensors)
    x=np.random.default_rng(13092301).normal(0.,.7,(128,FOOT_FEATS)).astype(np.float32)
    ref=actor.predict(x,deterministic=True)[0]
    inference=Actor(f)
    np.testing.assert_allclose(ref,np.asarray([inference(row) for row in x]),atol=4e-6,rtol=4e-6)
    return f


def train(a):
    out=a.output
    out.mkdir(parents=True,exist_ok=False)
    env=SubprocVecEnv([lambda:Monitor(MovingBody(training=True)) for _ in range(a.workers)],start_method="fork")
    try:
        model=JointPPO("MlpPolicy",env,device="cpu",seed=13092000,n_steps=192,batch_size=384,
            n_epochs=6,learning_rate=lambda f:.000034+f*.000207,clip_range=.155,
            policy_kwargs=dict(net_arch=[160,128],log_std_init=-1.24),
            target_kl=.016,max_grad_norm=.53,ent_coef=.00032,gamma=.993,gae_lambda=.958,vf_coef=.33)
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
        model.diagnostic_file=out/"ppo.jsonl"
        model.checkpoint_directory=out
        model.checkpoints=tuple(a.steps*i//6 for i in range(1,6))
        save(out/"training.json",dict(seed=13092000,actuation=GUARDS,workers=a.workers,steps=a.steps,
             inputs=FOOT_FEATS,actions=15,terrains="synthetic fixed heightfields only",contact_force_is_reward_only=True))
        model.learn(total_timesteps=a.steps,callback=Curriculum(out,"stance",13092000))
        model.save(out/"final.zip")
    finally:env.close()


def init(paths):
    global envs
    torch.set_num_threads(1)
    envs={k:MovingBody(checkpoint=path) for k,path in paths.items()}


def paired(c):
    return {k:episode(env,c) for k,env in envs.items()}


def select(a):
    out=a.output
    paths={p.stem:export(p) for p in [*sorted(out.glob("step_*.zip")),out/"final.zip"]}
    cases=[walking(2**40+13093000+i,("mixed","rubble","roots","cross_slope")[i%4],True,(i//4)%2)
            for i in range(144)]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(paths,)) as pool:
        rows=list(pool.map(paired,cases))
    metrics={k:aggregate([r[k] for r in rows]) for k in paths}
    winner=min(metrics,key=lambda k:(-metrics[k]["strict"],metrics[k].get("cost",100)))
    save(out/"validation.json",dict(metrics=metrics,cases=list(map(asdict,cases)),rows=rows))
    save(out/"selection.json",dict(selected=winner,path=str(paths[winner]),metrics=metrics))
    print("validation",[(k,v["strict"],round(v.get("cost",999.),3)) for k,v in metrics.items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--steps",type=int,default=2184192)
    p.add_argument("--assess",action="store_true")
    a=p.parse_args()
    if a.steps%(6*a.workers*192) or (a.workers*192)%384:p.error("incompatible steps")
    torch.set_num_threads(1)
    if not a.assess:train(a)
    select(a)
