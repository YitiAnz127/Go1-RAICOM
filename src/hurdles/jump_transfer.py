"""Relearn the guarded takeoff scorer on continuous terrain; never fit on release or test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from experiment import save_json
from joint_data import JointCase
from limited_takeoff import batch, initialize, score
from takeoff_learning import make_cases, loss_values
from unified_jump import load_model, predict

PREV = Path("runs/go1_guarded_jump_20261212")
PLANS = json.loads((PREV/"catalog.json").read_text())["plans"]


def panel(part, n):
    rng = np.random.default_rng({"train": 41320, "val": 41321, "test": 41322,
                                 "shift": 41323}[part])
    hard = part == "shift"
    for i,(case, _) in enumerate(make_cases("train", n)):
        start = case.trial.kind == "bar_start"
        t = replace(case.trial, friction=float(rng.uniform(.39 if hard else .47, 1.14)),
                    payload_kg=float(rng.uniform(.02, 1.32 if hard else 1.05)),
                    start_y=float(rng.uniform(-.115,.115)), start_yaw=float(rng.uniform(-.21,.21)))
        g = replace(case.geometry, height=float(.045 + (i%6+rng.random())*.008),
                    bar_x=float(rng.uniform(.705,.81) if start else rng.uniform(.885,1.02)))
        mult = 1.40 if hard else 1.
        yield replace(case, trial=t, geometry=g, case_id=f"new-{part}-{i:04d}",
                      trigger_offset=float(mult*rng.uniform(-.026,.026)),
                      height_bias=float(mult*rng.uniform(-.01,.01))),int(rng.integers(2))


def collect(out, workers):
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"catalog.json",dict(plans=PLANS,prior=str(PREV),splits=[1152,192,288,144]))
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for part,n in (("train",1152),("val",192)):
            cases=list(panel(part,n))
            save_json(out/f"{part}.json",[dict(case=c.to_json(),lag=d) for c,d in cases])
            pairs=[]
            for i in range(0,n,96):
                pairs.append(batch(pool,cases[i:i+96],PLANS))
                print(part,i+96,flush=True)
            x,y=map(np.concatenate,zip(*pairs))
            assert np.isfinite(x).all() and np.isfinite(y).all()
            np.savez_compressed(out/f"{part}.npz",x=x,y=y)


def fit(out, device):
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.035)
    torch.manual_seed(41324)
    with np.load(PREV/"train_val.npz") as old,np.load(out/"train.npz") as new,np.load(out/"val.npz") as val:
        x,y,vx,vy=[torch.as_tensor(v,device=device) for v in (
            np.concatenate([old["x"],new["x"]]),np.concatenate([old["y"],new["y"]])[:,:,:4],
            val["x"],val["y"][:,:,:4])]
    net=load_model(PLANS,PREV/"takeoff_net.pt",device)
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,120,eta_min=.00002)
    hist=[]
    best=None
    for epoch in range(121):
        if epoch:
            net.train()
            for ix in torch.randperm(len(x),device=device).split(96):
                noise=torch.randn_like(x[ix])*net.scale*.022
                loss,_=loss_values(net,x[ix]+noise,y[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),.85)
                opt.step()
            sched.step()
        if epoch%3==0:
            loss,_,r=predict(net,vx,vy)
            row=dict(epoch=epoch,validation_loss=loss,**r)
            hist.append(row)
            key=(r["full"]-.8*r["fall"],-r["fall"],-loss)
            if best is None or key>best:
                best=key
                choice=row
                torch.save(net.state_dict(),out/"takeoff_net.pt")
            if epoch%30==0: print(row,flush=True)
    save_json(out/"history.json",hist)
    save_json(out/"selection.json",dict(choice=choice,prior=hist[0],seed=41324,n=len(x),device=device))
    print("frozen",choice,flush=True)


def compare(out,workers):
    models=[load_model(PLANS,path/"takeoff_net.pt","cpu") for path in (PREV,out)]
    result={}
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for part,n in (("test",288),("shift",144),("historical",192)):
            if part=="historical":
                hist=json.loads((PREV/"summary.json").read_text())["episodes"]
                cases=[(JointCase.from_json(r["case"]),r["lag"]) for r in hist]
            else:
                cases=list(panel(part,n))
            x,y=batch(pool,cases,PLANS)
            picks=[predict(net,torch.from_numpy(x),torch.from_numpy(y[:,:,:4]))[1] for net in models]
            rows=[y[np.arange(n),ix] for ix in picks]
            stats=dict(baseline=score(rows[0]),candidate=score(rows[1]),
                       gained=int((rows[1][:,0]>rows[0][:,0]).sum()),
                       lost=int((rows[1][:,0]<rows[0][:,0]).sum()))
            if part=="historical":
                stats["prior_identical"]=sum(r["outcomes"]["net"]==row.tolist() for r,row in zip(hist,rows[0]))
            episodes=[dict(case=c.to_json(),lag=d,choice=int(picks[1][i]),outcomes={
                "net":rows[1][i].astype(int).tolist(),"prior":rows[0][i].astype(int).tolist()})
                for i,(c,d) in enumerate(cases)]
            save_json(out/f"{part}.json",dict(model="net",metrics=stats,episodes=episodes))
            result[part]=stats
            save_json(out/"summary.json",result)
            print(part,stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("collect","fit","test","all"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode in ("all","collect"): collect(a.output,a.workers)
    if a.mode in ("all","fit"): fit(a.output,a.device)
    if a.mode in ("all","test"): compare(a.output,a.workers)
