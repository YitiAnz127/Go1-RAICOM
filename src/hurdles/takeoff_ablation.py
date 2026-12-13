"""Compare training dataset and epoch budgets on identical takeoff data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from experiment import save_json
from hard_course_search import BAR_LOW, BAR_HIGH
from large_course_fit import UTILITY, metrics
from takeoff_learning import TakeoffNet, fit


def evaluate(net, features, actions, weights):
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.eval()
    with torch.no_grad():
        scores=net(torch.from_numpy(features)).sigmoid() @ torch.tensor(UTILITY[:3])
    indices=scores.argmax(dim=1).numpy()
    return metrics(actions[np.arange(len(features)),indices])


def one(spec):
    run,out,count=spec
    torch.set_num_threads(1)
    folder=out/f"scenes_{count}"
    folder.mkdir()
    plans=json.loads((run/"catalog.json").read_text())["plans"]
    splits={}
    for split in ("train","validation","test"):
        with np.load(run/f"{split}.npz") as f:
            splits[split]=(f["x"][:count],f["y"][:count]) if split=="train" else (f["x"],f["y"])
    if count == 1536:
        src=run
        selection=json.loads((src/"selection.json").read_text())
        epoch=selection["epoch"]
        actions=(np.asarray(plans)-BAR_LOW)/(BAR_HIGH-BAR_LOW)*2-1
        model=TakeoffNet(splits["train"][0].shape[1],actions)
    else:
        src=folder
        model,epoch,_=fit(splits,plans,src,160)
    val=splits["validation"]
    test=splits["test"]
    results={}
    old=json.loads((src/"epoch40_selection.json").read_text())["epoch"]
    for cap,name,pick in ((40,"epoch40_best.pt",old),(160,"takeoff_net.pt",epoch)):
        weights=src/name
        results[str(cap)]={"epoch":pick,"validation":evaluate(model,*val,weights),
                           "test":evaluate(model,*test,weights)}
    return count,results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        matched=dict(pool.map(one,[(args.run,args.output,n) for n in (132,576,1536)]))
    save_json(args.output/"summary.json",matched)
    print(json.dumps(matched),flush=True)


if __name__=="__main__":
    main()
