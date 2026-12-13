"""Expand actions on training folds, optimise joint-limit clears with a fall penalty."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
import limited_takeoff as sim
from jump_transfer import PLANS, PREV, panel
from experiment import save_json
from hard_course_search import BAR_LOW, BAR_HIGH
from takeoff_learning import loss_values
from joint_data import JointCase
from unified_jump import load_model,predict

SOURCE=Path("runs/jump_1212b")


def generate(n, shifted=False):
    # Fresh continuous bar positions and independent delays for both test folds.
    rng=np.random.default_rng(67211+int(shifted))
    for i,(c,lag) in enumerate(panel("train",n)):
        tr=replace(c.trial,start_y=float(rng.uniform(-.115,.115)),
                   start_yaw=float(rng.uniform(-.21,.21)),
                   friction=float(rng.uniform(.39 if shifted else .47,1.14)),
                   payload_kg=float(rng.uniform(.02,1.32 if shifted else 1.05)))
        geom=replace(c.geometry,height=float(.045+(i%6+rng.random())*.008),
                     bar_x=float(rng.uniform(.705,.81) if tr.kind=="bar_start" else rng.uniform(.885,1.02)))
        scale=1.4 if shifted else 1.
        yield replace(c,trial=tr,geometry=geom,case_id=f"library-{int(shifted)}-{i}",
                      trigger_offset=float(scale*rng.uniform(-.026,.026)),
                      height_bias=float(scale*rng.uniform(-.01,.01))),int(rng.integers(2))


def proposals():
    rng=np.random.default_rng(67214)
    for j in range(48):
        p=np.array(PLANS[[0,9,12,13,14,5][j%6]])
        p+=rng.normal(size=12)*[0.,.72,.58,.65,.036,.032,.016,.72,.06,.024,.072,.044]
        p=np.clip(p,BAR_LOW,BAR_HIGH)
        p[[1,2,3,7]]=p[[1,2,3,7]].round()
        yield p.tolist()


def pairs(path):
    return [(JointCase.from_json(r["case"]),r["lag"]) for r in json.loads(path.read_text())]


def label(out,workers):
    out.mkdir(exist_ok=False,parents=True)
    train=pairs(SOURCE/"train.json")
    valid=pairs(SOURCE/"val.json")
    p=list(proposals())
    with ProcessPoolExecutor(workers,initializer=sim.initialize) as pool:
        x,y=sim.batch(pool,train[:72],p)
        # Do not rank just on average reward. Cover different failures with each addition.
        weight=np.ones(len(y))
        indices=[]
        for i in range(8):
            scores=weight@(y[:,:,0]-.95*y[:,:,1]-.18*y[:,:,5])
            scores[indices]=-np.inf
            idx=int(np.argmax(scores))
            indices.append(idx)
            weight=.40+.60*(1-y[:,indices,0].max(1))
        new=[p[i] for i in indices]
        plans=PLANS+new
        save_json(out/"catalog.json",dict(plans=plans,indices=indices,proposals=p,
                  screen=[sim.score(y[:,i]) for i in range(len(p))]))
        print("selected actions",indices,flush=True)
        for part,scenes in (("train",train[72:]),("val",valid)):
            parts=[]
            for i in range(0,len(scenes),120):
                feats,actions=sim.batch(pool,scenes[i:i+120],[PLANS[0],*new])
                parts.append((feats,actions))
                print(part,i+len(feats),flush=True)
            xx,yy=map(np.concatenate,zip(*parts))
            with np.load(SOURCE/f"{part}.npz") as old:
                first=72 if part=="train" else 0
                np.testing.assert_array_equal(xx,old["x"][first:])
                np.testing.assert_array_equal(yy[:,0],old["y"][first:,0])
                joint=np.concatenate((old["y"][first:],yy[:,1:]),axis=1)
            np.savez_compressed(out/f"{part}.npz",x=xx,y=joint)
    return plans


def train(out,p):
    torch.manual_seed(67212)
    model=load_model(PLANS,SOURCE/"takeoff_net.pt","cpu")
    model.actions=torch.as_tensor((np.asarray(p)-BAR_LOW)/(BAR_HIGH-BAR_LOW)*2-1,dtype=torch.float32)
    with np.load(out/"train.npz") as tr,np.load(out/"val.npz") as val:
        x,y,vx,vy=map(torch.from_numpy,(tr["x"],tr["y"][:,:,:4],val["x"],val["y"][:,:,:4]))
    opt=torch.optim.AdamW(model.parameters(),lr=.00052,weight_decay=.018)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,90,eta_min=.000015)
    best=None
    history=[]
    for epoch in range(1,91):
        model.train()
        for ix in torch.randperm(len(x)).split(72):
            logits=model(x[ix])
            loss,_=loss_values(model,x[ix],y[ix])
            danger=torch.nn.functional.binary_cross_entropy_with_logits(logits[:,:,1],y[ix,:,1],
                              pos_weight=torch.tensor(2.))
            opt.zero_grad(set_to_none=True)
            (loss+.19*danger).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
            opt.step()
        sched.step()
        if epoch%3==0:
            loss,_,r=predict(model,vx,vy)
            row=dict(epoch=epoch,loss=loss,**r)
            history.append(row)
            key=(r["full"]-1.6*r["fall"],-loss)
            if not best or key>best:
                best=key
                torch.save(model.state_dict(),out/"takeoff_net.pt")
                chosen=row
    save_json(out/"history.json",history)
    save_json(out/"selection.json",chosen)
    print("frozen",chosen,flush=True)


def setup(p,out):
    global models,plans
    plans=p
    sim.initialize()
    sim.engine.center=np.array(p[0])
    models=[load_model(lib,path/"takeoff_net.pt","cpu") for lib,path in ((PLANS,PREV),(p,out))]


@torch.no_grad()
def check(job):
    c,d=job
    rows=[]
    chosen=[]
    for model in models:
        x=torch.tensor(sim.engine.approach(c,d),dtype=torch.float32)[None]
        idx=int((model(x).sigmoid()@torch.tensor([1.,-.5,-.14])).argmax())
        chosen.append(idx)
        env=sim.engine.env
        ok,fall,touch,timeout=sim.engine.finish(env,plans[idx])
        bad=bool(env.sim.rate_excess or env.sim.angle_excess or env.sim.peak_effort>1.00001)
        rows.append(list(map(int,[ok and not bad,fall,touch,timeout,ok,bad])))
    return dict(case=c.to_json(),lag=d,prior=chosen[0],choice=chosen[1],
                outcomes=dict(prior=rows[0],net=rows[1]))


def evaluate(out,p,workers):
    summary={}
    with ProcessPoolExecutor(workers,initializer=setup,initargs=(p,out)) as pool:
        for name,group in (("test",generate(360)),("shift",generate(192,True)),
                           ("historical",[(JointCase.from_json(r["case"]),r["lag"])
                                         for r in json.loads((PREV/"summary.json").read_text())["episodes"]])):
            rows=list(pool.map(check,group))
            a,b=[np.array([r["outcomes"][k] for r in rows],np.float32) for k in ("prior","net")]
            report=dict(baseline=sim.score(a),candidate=sim.score(b),
                        gained=int((b[:,0]>a[:,0]).sum()),lost=int((b[:,0]<a[:,0]).sum()))
            save_json(out/f"{name}.json",dict(model="net",metrics=report,episodes=rows))
            summary[name]=report
            save_json(out/"summary.json",summary)
            print(name,report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    torch.set_num_threads(1)
    plans=label(args.output,args.workers)
    train(args.output,plans)
    evaluate(args.output,plans,args.workers)
