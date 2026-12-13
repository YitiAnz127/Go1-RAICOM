"""Learn a top-to-exit policy from reached states and test it from the entrance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from bar_tune import Hop
from course_experiment import RewardLog
from course_scene import SceneGeometry
from experiment import save_json
from joint_data import JointCase, TRAIN_SEED
from joint_env import SpeedGuide
from joint_experiment import JointPPO
from large_course_fit import cases_for
from stair_descent import DescentEnv, Descent
from stair_preview import JointActorNumpy
from stair_support_dynamics import SupportGait

PRIOR=Path("runs/joint_stairs_20261209")
EXPERT=Path("runs/expanded_stair_descent_20261210/summary.json")
STATE_KEY=mujoco.mjtState.mjSTATE_INTEGRATION
N_ACTIONS=8
N_OBS=60
REPEAT=3
worker=None
policies={}


def courses(split,count):
    rng=np.random.default_rng(np.random.SeedSequence([TRAIN_SEED,{"train":9313,"validation":9337,"test":9349}[split]]))
    result=[]
    base=cases_for("stairs",split,count)
    for i,(case,lag) in enumerate(base):
        tr=replace(case.trial,friction=float(rng.uniform(.49,1.14)),payload_kg=float(rng.uniform(.0,.99)),
                   start_y=float(rng.uniform(-.118,.118)),start_yaw=float(rng.uniform(-.21,.21)))
        heights=(.047,.055,.063,.072,.081,.089)
        height=heights[i%6]+{"train":0.,"validation":-.001,"test":.001}[split]
        g=SceneGeometry(height,float(rng.choice((.539,.57,.602))),float(rng.choice((.119,.132,.142))),True)
        result.append((replace(case,case_id=f"real-top-{split}-{i:04d}",trial=tr,geometry=g),lag))
    return result


class RehearsalEnv(DescentEnv):
    def __init__(self, *, bank=(), rank=0):
        cfg=json.loads((PRIOR/"config.json").read_text())
        with np.load(PRIOR/"speed_guide.npz") as f:
            guide=SpeedGuide(f)
        super().__init__(task="stairs",bank=(),speed_guide=guide,hop=Hop(**cfg["hop_parameters"]))
        ascent,descent=json.loads(EXPERT.read_text())["plan"]
        self.ascent=SupportGait(**ascent)
        self.profile=Descent(**descent) if descent else None
        self.gait=JointActorNumpy(PPO.load(PRIOR/"weight_mix_25.zip",device="cpu").policy)
        self.skill=np.zeros(N_ACTIONS,dtype=np.float32)
        self.motor_space=self.action_space
        self.action_space=spaces.Box(-1.,1.,(N_ACTIONS,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(N_OBS,),dtype=np.float32)
        self.rehearsals=bank
        self.offset=rank
        self.decisions=0
        self.active=False

    def _reference(self,xy,yaw,to_body):
        base=super()._reference(xy,yaw,to_body)
        if self.active:
            base[0]=np.clip(base[0]*(1+.75*self.skill[0])+.09*self.skill[0],-.5,1.12)
            base[1]=np.clip(base[1]+.18*self.skill[1],-.38,.38)
            base[2]=np.clip(base[2]+.43*self.skill[2],-1.18,1.18)
        return base

    def fresh(self,case,lag):
        self.active=False
        self.skill.fill(0.)
        self.decisions=0
        self.last_info=None
        self.lag=lag
        self.motor_obs,_=super().reset(seed=TRAIN_SEED,options={"case":case})

    def run_approach(self,case,lag):
        self.fresh(case,lag)
        while True:
            if self.path_index==1 and len(self.judge.top_feet)==4 and self.retired:
                self.active=True
                return True
            torque=self.control(self.motor_obs,self.gait,self.ascent)
            obs,_,done,timeout,info=super().step(torque)
            self.motor_obs=obs
            self.last_info=info
            if done or timeout:
                return False

    def snapshot(self):
        m=self.sim.model
        state=np.zeros(mujoco.mj_stateSize(m,STATE_KEY))
        mujoco.mj_getState(m,self.sim.data,state,STATE_KEY)
        return {"case":self.case.to_json(),"lag":self.lag,"state":state.tolist(),"tick":self.step_count,
                "gates":self.judge.gates,"second":sorted(self.judge.second_feet),"top":sorted(self.judge.top_feet),
                "air_ticks":self.sim.air_ticks,"previous_speed":self.previous_speed.tolist(),
                "last":self.last.tolist(),"motor_obs":self.motor_obs.tolist(),
                "last_action":self.sim.last_action.tolist(),"obs_action":self.sim.observation_last_action.tolist(),
                "pending":[a.tolist() for a in self.pending_targets],"next_command":self.next_command.tolist(),
                "next_speed":self.next_speed.tolist(),"reference":self.reference.tolist(),"anchor":self.anchor.tolist()}

    def reset(self,*,seed=None,options=None):
        # Only the training wrapper starts mid-episode. Full-course tests call run_approach.
        if not self.rehearsals:
            raise RuntimeError("Use a complete course start for evaluation")
        if seed is not None:
            self.np_random=np.random.default_rng(seed)
            self.offset=int(self.np_random.integers(len(self.rehearsals)))
        saved=self.rehearsals[self.offset%len(self.rehearsals)]
        self.offset+=1
        self.fresh(JointCase.from_json(saved["case"]),saved["lag"])
        mujoco.mj_setState(self.sim.model,self.sim.data,np.array(saved["state"]),STATE_KEY)
        mujoco.mj_forward(self.sim.model,self.sim.data)
        self.step_count=saved["tick"]
        self.path_index=1
        self.retired=True
        self.on_top=True
        self.active=True
        self.judge.gates=saved["gates"]
        self.judge.second_feet.update(saved["second"])
        self.judge.top_feet.update(saved["top"])
        self.previous_speed[:]=saved["previous_speed"]
        self.last[:]=saved["last"]
        self.sim.last_action[:]=saved["last_action"]
        self.sim.observation_last_action[:]=saved["obs_action"]
        self.sim.air_ticks=saved["air_ticks"]
        self.pending_targets.clear()
        self.pending_targets.extend(np.asarray(a,np.float32) for a in saved["pending"])
        for name in ("next_command","next_speed","reference","anchor","motor_obs"):
            setattr(self,name,np.array(saved[name],dtype=np.float32))
        return self.features(),{}

    def features(self):
        xy,rot,yaw,to_body=self._kinematics()
        feet=self.sim.data.geom_xpos[self.sim.feet_ids]
        local=(feet-self.sim.data.qpos[:3]) @ rot
        side=self.trial.side
        err=(self.layout.exit_yaw-yaw+np.pi)%(2*np.pi)-np.pi
        floor=self._surface_height(feet[:,:2])
        drop=floor-self._surface_height(feet[:,:2]+to_body.T@np.array([.115,0]))
        obs=np.concatenate((rot[2],self.sim.data.qvel[:6],local.ravel(),floor*6,drop*8,
                            self.sim.data.qpos[7:]-self.sim.default_pose,self.skill,
                            [np.sin(err),np.cos(err),xy[0]-1.05,self.layout.exit_plane-side*xy[1],
                             self.layout.riser*8,side,(self.max_steps-self.step_count)/780.],
                            self.sim.contact_levels/3))
        if obs.size!=N_OBS:
            raise ValueError(f"Unexpected descent feature count {obs.size}")
        return obs.astype(np.float32)

    def step(self,action):
        old=self.skill.copy()
        self.skill+=.68*(np.clip(action,-1,1)-self.skill)
        before=self.sim.data.qpos[:2].copy()
        orientation0=self._kinematics()[2]
        if np.any(old!=self.skill):
            self.motor_obs=self._observation()
        total={}
        for _ in range(REPEAT):
            nominal=self.control(self.motor_obs,self.gait,self.ascent)
            joints=nominal.copy().reshape(4,3)
            feet=self.sim.data.geom_xpos[self.sim.feet_ids,:2]
            floor=self._surface_height(feet)
            diff=np.clip((floor[2:].mean()-floor[:2].mean())/max(self.layout.riser,.01),0,2)
            correction=np.r_[np.repeat(self.skill[3],2),np.repeat(self.skill[4],2)]*(.10+.17*diff)
            joints[:,1]+=.45*correction+np.r_[np.repeat(self.skill[5],2),np.repeat(self.skill[6],2)]*.21
            joints[:,2]-=correction
            joints[:,0]+=self.skill[7]*np.array([-1,1,-1,1])*.17
            self.motor_obs,_,done,timeout,info=super().step(joints.ravel())
            for k,v in info["reward_components"].items():
                total[k]=total.get(k,0.)+v
            self.last_info=info
            if done or timeout:
                break
        total["downhill_progress"]=14*self.trial.side*(self.sim.data.qpos[1]-before[1])
        angle=self._kinematics()[2]
        total["align"]=1.2*(np.cos(self.layout.exit_yaw-angle)-np.cos(self.layout.exit_yaw-orientation0))
        total["descent_action"]=-.010*float(self.skill@self.skill)-.022*float(np.mean((self.skill-old)**2))
        total["whole_course_bonus"]=25.*(info["score"]==30)
        total["failed_descent"]=-8.*(info["fallen"] or timeout or info["off_course"])
        info["reward_components"]=total
        self.decisions+=1
        return self.features() if not info["numeric_failure"] else np.zeros(N_OBS,np.float32),float(sum(total.values())),done,timeout,info


def init_collect():
    global worker
    torch.set_num_threads(1)
    worker=RehearsalEnv()


def collect(item):
    case,lag=item
    return worker.snapshot() if worker.run_approach(case,lag) else None


def init_eval(root,checkpoints):
    init_collect()
    for key in checkpoints:
        if key!="fixed":
            policies[key]=PPO.load(root/f"{key}.zip",device="cpu")


def evaluate_item(item):
    case,lag,checkpoints=item
    # To preserve full-course scoring every candidate runs from the entrance.
    results={}
    for name in checkpoints:
        reached=worker.run_approach(case,lag)
        if reached:
            obs=worker.features()
            while True:
                act=np.zeros(N_ACTIONS,np.float32) if name=="fixed" else policies[name].predict(obs,deterministic=True)[0]
                obs,_,done,timeout,_=worker.step(act)
                if done or timeout:
                    break
        info=worker.last_info
        results[name]={k:info[k] for k in ("score","fallen","timeout","off_course","numeric_failure","stairs_top_feet")}
        results[name].update({"reached":reached,"decisions":worker.decisions,"ticks":worker.step_count})
    return {"case":case.to_json(),"lag":lag,"results":results}


def evaluate(root,checkpoints,cases,workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=init_eval,initargs=(root,checkpoints)) as pool:
        rows=list(pool.map(evaluate_item,[(c,d,checkpoints) for c,d in cases],chunksize=1))
    metrics={}
    for name in checkpoints:
        trials=[r["results"][name] for r in rows]
        metrics[name]={"n":len(rows),"full":sum(r["score"]==30 for r in trials),"partial":sum(r["score"]==20 for r in trials),
                       "falls":sum(r["fallen"] for r in trials),"reached":sum(r["reached"] for r in trials),
                       "timeouts":sum(r["timeout"] for r in trials),"off_course":sum(r["off_course"] for r in trials)}
    return {"metrics":metrics,"episodes":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--scenes",type=int,default=576)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--steps",type=int,default=98304)
    p.add_argument("--epochs",type=int,default=12)
    a=p.parse_args()
    stride=a.workers*128
    if not 1<=a.workers<=16 or a.steps%stride or a.steps<stride or a.scenes<2*a.workers:
        p.error("Invalid rollout budget")
    torch.set_num_threads(1)
    a.output.mkdir(parents=True,exist_ok=False)
    cases=courses("train",a.scenes)
    save_json(a.output/"config.json",{"seed":TRAIN_SEED,"scenes":len(cases),"ppo_decisions":a.steps,"epochs":a.epochs,
                                      "parameters":json.loads(EXPERT.read_text())["plan"]})
    snapshots=[]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init_collect) as pool:
        for i,s in enumerate(pool.map(collect,cases,chunksize=2),start=1):
            if s is not None:
                snapshots.append(s)
            if i%96==0:
                print(json.dumps({"event":"top_starts","attempted":i,"accepted":len(snapshots)}),flush=True)
    if len(snapshots)<2*a.workers:
        raise RuntimeError("Insufficient valid reached states")
    save_json(a.output/"reached_states.json",snapshots)
    factories=[lambda i=i:Monitor(RehearsalEnv(bank=snapshots[i::a.workers],rank=i)) for i in range(a.workers)]
    vec=SubprocVecEnv(factories,start_method="fork")
    try:
        model=JointPPO("MlpPolicy",vec,device="cpu",seed=TRAIN_SEED,n_steps=128,batch_size=128,n_epochs=a.epochs,
                       learning_rate=.00019,gamma=.978,gae_lambda=.94,clip_range=.18,target_kl=.020,vf_coef=.35,
                       ent_coef=.001,max_grad_norm=.6,policy_kwargs={"net_arch":[96,64],"log_std_init":-1.0})
        torch.nn.init.zeros_(model.policy.action_net.weight)
        torch.nn.init.zeros_(model.policy.action_net.bias)
        model.diagnostic_file=a.output/"ppo.jsonl"
        model.checkpoint_directory=a.output
        points=sorted({int(round(a.steps/stride*f))*stride for f in (.375,.70)}-{0})
        model.checkpoints=tuple(points)
        model.learn(total_timesteps=a.steps,callback=RewardLog(a.output,"descent",TRAIN_SEED))
        model.save(a.output/"final.zip")
    finally:
        vec.close()
    choices=["fixed","final",*[f"step_{s:07d}" for s in points]]
    val=evaluate(a.output,choices,courses("validation",36),a.workers)
    save_json(a.output/"validation.json",val)
    def rank(name):
        m=val["metrics"][name]
        return -m["full"],-m["partial"],m["falls"],m["off_course"]
    best=min(choices,key=rank)
    trained=min(choices[1:],key=rank)
    save_json(a.output/"selection.json",{"chosen":best,"trained":trained})
    print(json.dumps({"event":"validation","winner":best,"metrics":val["metrics"]}),flush=True)
    test=evaluate(a.output,["fixed",trained],courses("test",96),a.workers)
    save_json(a.output/"summary.json",{"seed":TRAIN_SEED,"training_states":len(snapshots),"selected":best,
                                      "trained":trained,"validation":val["metrics"],"test":test})
    print(json.dumps({"event":"complete","test":test["metrics"]}),flush=True)


if __name__=="__main__":
    main()
