"""Closed-loop replay of the selected takeoff network, executing one plan per scene."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from experiment import save_json
from hard_course_search import BAR_LOW, BAR_HIGH, make_panel
from joint_data import JointCase
from large_course_fit import UTILITY, metrics
from takeoff_learning import TakeoffNet, TakeoffTrials

controller=None
network=None
plans=()


def load(run):
    global controller,network,plans
    torch.set_num_threads(1)
    controller=TakeoffTrials()
    catalog=json.loads((run/"catalog.json").read_text())
    plans=catalog["plans"]
    params=torch.load(run/"takeoff_net.pt",map_location="cpu",weights_only=True)
    normalized=(np.array(plans)-BAR_LOW)/(BAR_HIGH-BAR_LOW)*2.-1.
    network=TakeoffNet(params["mean"].numel(),normalized)
    network.load_state_dict(params)
    network.eval()


def replay(item):
    case,lag=item
    feature=controller.approach(case,lag)
    with torch.no_grad():
        scores=network(torch.from_numpy(feature.astype(np.float32))[None,:]).sigmoid() @ torch.tensor(UTILITY[:3])
        selected=int(scores[0].argmax())
    closed=controller.finish(controller.env,plans[selected])
    controller.approach(case,lag)
    previous=controller.finish(controller.env,plans[0])
    return {"id":case.case_id,"level":case.trial.level,"choice":selected,
            "previous":list(map(int,previous)),"network":list(map(int,closed))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    run=args.run
    expected=json.loads((run/"summary.json").read_text())
    catalog=json.loads((run/"catalog.json").read_text())
    items=[(JointCase.from_json(r["case"]),r["lag"]) for r in catalog["cases"]["test"]]
    test_y=np.load(run/"test.npz")["y"]
    with ProcessPoolExecutor(max_workers=8,initializer=load,initargs=(run,)) as pool:
        test=list(pool.map(replay,items,chunksize=3))
        legacy=list(pool.map(replay,make_panel("bar","test",12),chunksize=2))
    for i,row in enumerate(test):
        assert row["choice"]==expected["test_picks"]["net"][i]
        np.testing.assert_array_equal(row["network"],test_y[i,row["choice"]])
        np.testing.assert_array_equal(row["previous"],test_y[i,0])
    result={}
    for split,rows in (("test",test),("previous_round",legacy)):
        base=np.asarray([r["previous"] for r in rows])
        new=np.asarray([r["network"] for r in rows])
        result[split]={"previous":metrics(base),"network":metrics(new),
                       "wins":int(np.sum(new[:,0]>base[:,0])),"losses":int(np.sum(new[:,0]<base[:,0])),
                       "episodes":rows}
        print(json.dumps({"split":split,**{k:v for k,v in result[split].items() if k!="episodes"}}),flush=True)
    save_json(run/"direct_replay.json",result)


if __name__=="__main__":
    main()
