"""Fit a regularized outcome model from measurements at the common takeoff event."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment import save_json
from hard_course_search import BAR_LOW, BAR_HIGH
from joint_data import TRAIN_SEED
from large_course_fit import EVENTS, UTILITY, metrics, rank
from large_hurdle import HurdleTrials
from stair_preview import clone_environment

engine=None


class TakeoffTrials(HurdleTrials):
    def catalog(self,count):
        candidates=super().catalog(count)
        for values in candidates:
            values[0]=float(self.center[0])
        return candidates

    def approach(self,case,delay):
        env=self.env
        self.configure(env,self.center)
        env.lag=delay
        obs,_=env.reset(seed=TRAIN_SEED,options={"case":case})
        history=[]
        while env.hop_start is None:
            # These signals are available before the choice is made.
            data=env.sim.data
            history.append(np.concatenate((data.qvel[:6].copy(),data.qpos[7:].copy())))
            obs,_,done,timeout,_=env.step(obs[-24:-12])
            if done or timeout:
                raise RuntimeError("Shared approach ended before takeoff")
        data=env.sim.data
        xy,rotation,yaw,_=env._kinematics()
        feet=data.geom_xpos[env.sim.feet_ids]
        obs_x=np.concatenate((
            [case.geometry.height+case.height_bias, env.layout.bar_x-xy[0], xy[1],yaw,delay*.02],
            rotation[2],data.qvel[:6],(feet-data.qpos[:3]).ravel(),data.qpos[7:],data.qvel[6:],
            env.sim.observation_last_action, np.maximum(env.sim.contact_levels, -1),
            history[-3] if len(history)>=3 else history[0],
            [env.step_count*.02],
        ))
        return obs_x

    def finish(self,env,values):
        if env.hop_start is None:
            raise ValueError("An approach must precede the takeoff decision")
        self.configure(env,values)
        obs=env._observation()
        while True:
            obs,_,done,timeout,info=env.step(obs[-24:-12])
            if done or timeout:
                return [info["bar_landed"],info["fallen"],bool(info["bar_contacts"]),timeout]

    def simulate(self,case,delay,plans):
        feature=self.approach(case,delay)
        outcomes=[]
        for values in plans:
            outcomes.append(self.finish(clone_environment(self.env),values))
        return feature,outcomes


def initialize():
    global engine
    torch.set_num_threads(1)
    engine=TakeoffTrials()


def labels(item):
    return engine.simulate(*item)


def make_cases(split,count):
    # Separate this study's validation and test geometries from the early-decision study.
    from course_scene import CourseTrial, SceneGeometry
    from joint_data import JointCase
    part={"train":4461,"validation":4471,"test":4493}[split]
    rng=np.random.default_rng(np.random.SeedSequence([TRAIN_SEED,part]))
    cases=[]
    for i in range(count):
        level=i%6
        r=i//6
        kind=("bar_start","bar_finish")[(r//2+level)%2]
        base=(.050,.057,.065,.073,.081,.090)[level]
        h=base+{"train":0.,"validation":.001,"test":-.001}[split]
        distance=float(rng.choice((.71,.75,.80) if kind=="bar_start" else (.89,.95,1.01)))
        tr=CourseTrial(kind,level,(-1,1)[r%2],float(rng.uniform(.46,1.17)),float(rng.uniform(0,1.05)),
                       float(rng.uniform(-.135,.135)),float(rng.uniform(-.23,.23)))
        cases.append((JointCase(f"takeoff-{split}-{i}",2,tr,SceneGeometry(h,0.,0.,False,distance),
                                height_bias=float(rng.uniform(-.009,.009)),height_noise=.006,
                                trigger_offset=float(rng.uniform(-.026,.026))), (r//2)%2))
    return cases


def collect(pool,cases,plans,out,split):
    xs,ys=[],[]
    for x,y in pool.map(labels,((c,d,plans) for c,d in cases),chunksize=2):
        xs.append(x)
        ys.append(y)
        if len(xs)%256==0:
            print(json.dumps({"event":"rollouts","split":split,"scenes":len(xs)}),flush=True)
    x,y=np.asarray(xs,np.float32),np.asarray(ys,np.float32)
    if not np.isfinite(x).all() or not np.isin(y,[0.,1.]).all():
        raise ValueError("Invalid rollout data")
    np.savez_compressed(out/f"{split}.npz",x=x,y=y)
    return x,y


class TakeoffNet(nn.Module):
    def __init__(self,dim,actions):
        super().__init__()
        self.register_buffer("mean",torch.zeros(dim))
        self.register_buffer("scale",torch.ones(dim))
        self.register_buffer("actions",torch.as_tensor(actions,dtype=torch.float32))
        self.state_net=nn.Sequential(nn.Linear(dim,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.16),
                                     nn.Linear(96,48),nn.SiLU())
        self.act_net=nn.Sequential(nn.Linear(actions.shape[1],48),nn.SiLU(),nn.Linear(48,48))
        self.event_net=nn.Sequential(nn.Linear(144,64),nn.SiLU(),nn.Dropout(.10),nn.Linear(64,3))

    def forward(self,x):
        s=self.state_net(((x-self.mean)/self.scale).clamp(-6,6))[:,None,:]
        a=self.act_net(self.actions)[None,:,:]
        return self.event_net(torch.cat((s.expand(-1,a.shape[1],-1),a.expand(s.shape[0],-1,-1),s*a),dim=-1))


def loss_values(model,x,y):
    logits=model(x)
    prob=logits.sigmoid()
    utility=y @ x.new_tensor(UTILITY)
    prediction=prob @ x.new_tensor(UTILITY[:3])
    event=F.binary_cross_entropy_with_logits(logits,y[:,:,:3])
    reward=F.smooth_l1_loss(prediction,utility,beta=.45)
    ranking=-(F.softmax(utility/.36,dim=1)*F.log_softmax(prediction/.36,dim=1)).sum(dim=1).mean()
    return event+.65*reward+.28*ranking,prediction


def fit(splits,plans,out,epochs):
    xt,yt=map(torch.from_numpy,splits["train"]); xv,yv=map(torch.from_numpy,splits["validation"])
    torch.manual_seed(TRAIN_SEED)
    rng=np.random.default_rng(TRAIN_SEED)
    acts=(np.asarray(plans)-BAR_LOW)/(BAR_HIGH-BAR_LOW)*2.-1.
    net=TakeoffNet(xt.shape[1],acts)
    net.mean.copy_(xt.mean(dim=0)); net.scale.copy_(xt.std(dim=0,unbiased=False).clamp_min(.003))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.012)
    best=None
    history=[]
    for epoch in range(1,epochs+1):
        net.train()
        order=rng.permutation(len(xt))
        rate=.00015+.00085*.5*(1+np.cos(np.pi*(epoch-1)/epochs))
        for group in optimizer.param_groups:
            group["lr"]=rate
        for i in range(0,len(order),48):
            ix=order[i:i+48]
            loss,_=loss_values(net,xt[ix],yt[ix])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            tl,tp=loss_values(net,xt,yt)
            vl,vp=loss_values(net,xv,yv)
            train=metrics(yt[torch.arange(len(xt)),tp.argmax(dim=1)].numpy())
            valid=metrics(yv[torch.arange(len(xv)),vp.argmax(dim=1)].numpy())
        history.append({"epoch":epoch,"lr":rate,"train_loss":float(tl),"val_loss":float(vl),
                        "train_reward":train["mean_reward"],"val_reward":valid["mean_reward"],
                        "val_full":valid["full"]})
        if epoch%5==0:
            score=(*rank(valid),float(vl))
            if best is None or score<best[0]:
                best=(score,epoch,valid)
                torch.save(net.state_dict(),out/"takeoff_net.pt")
        if epoch==40:
            (out/"epoch40_best.pt").write_bytes((out/"takeoff_net.pt").read_bytes())
            save_json(out/"epoch40_selection.json",{"epoch":best[1],"validation":best[2]})
        if epoch%40==0:
            save_json(out/"history.json",history)
            print(json.dumps({"event":"fit",**history[-1]}),flush=True)
    save_json(out/"history.json",history)
    return net,best[1],best[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=14)
    parser.add_argument("--scenes",type=int,default=1536)
    parser.add_argument("--plans",type=int,default=24)
    parser.add_argument("--epochs",type=int,default=160)
    args=parser.parse_args()
    if not 1<=args.workers<=16 or args.epochs<40 or args.plans<2 or args.scenes<48:
        parser.error("Invalid training budget")
    args.output.mkdir(parents=True,exist_ok=False)
    initialize()
    plans=engine.catalog(args.plans)
    cases={k:make_cases(k,n) for k,n in (("train",args.scenes),("validation",192),("test",240))}
    save_json(args.output/"catalog.json",{"seed":TRAIN_SEED,"events":list(EVENTS),"utility":UTILITY.tolist(),
              "plans":plans,"epochs":args.epochs,
              "cases":{s:[{"case":c.to_json(),"lag":d} for c,d in rows] for s,rows in cases.items()}})
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        data={s:collect(pool,cases[s],plans,args.output,s) for s in ("train","validation")}
        net,selected_epoch,valid=fit(data,plans,args.output,args.epochs)
        yt=data["train"][1];yv=data["validation"][1]
        fixed=min(range(len(plans)),key=lambda i:rank(metrics(yt[:,i])))
        validation={"prior":metrics(yv[:,0]),"fixed":metrics(yv[:,fixed]),"net":valid}
        chosen=min(validation,key=lambda k:rank(validation[k]))
        save_json(args.output/"selection.json",{"chosen":chosen,"validation":validation,
                  "epoch":selected_epoch,"fixed_index":fixed})
        x,y=collect(pool,cases["test"],plans,args.output,"test")
    picks={"prior":np.zeros(len(y),int),"fixed":np.full(len(y),fixed,int)}
    for key,file in (("epoch40","epoch40_best.pt"),("net","takeoff_net.pt")):
        net.load_state_dict(torch.load(args.output/file,map_location="cpu",weights_only=True))
        with torch.no_grad():
            values=net.eval()(torch.from_numpy(x)).sigmoid() @ torch.tensor(UTILITY[:3])
        picks[key]=values.argmax(dim=1).numpy()
    result={}
    for name,indices in picks.items():
        rows=y[np.arange(len(y)),indices]
        result[name]={**metrics(rows),"by_level":[metrics(rows[i::6]) for i in range(6)]}
    save_json(args.output/"summary.json",{"chosen":chosen,"epoch":selected_epoch,"validation":validation,
              "test":result,"test_picks":{k:v.tolist() for k,v in picks.items()},"fixed_index":fixed})
    print(json.dumps({"event":"complete","chosen":chosen,"epoch":selected_epoch,
                      "success":{k:m["full"] for k,m in result.items()}}),flush=True)


if __name__=="__main__":
    main()
