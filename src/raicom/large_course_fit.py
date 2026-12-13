"""Scene-grouped, outcome-supervised learning from counterfactual Go1 rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from course_scene import CourseTrial, SceneGeometry
from experiment import save_json
from joint_data import JointCase, TRAIN_SEED

EVENTS = ("full", "fall", "touch", "timeout")
UTILITY = np.array([1.0, -0.50, -0.14, -0.06], dtype=np.float32)
MODEL_INPUT = None


def cases_for(task, split, count):
    part = {"train": 1901, "validation": 1933, "test": 1979}[split]
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, part, int(task == "stairs")]))
    heights = ((.045, .055, .064, .073, .082, .091) if task == "bar"
               else (.045, .055, .065, .073, .081, .089))
    cases = []
    for i in range(count):
        level = i % len(heights)
        repeat = i // len(heights)
        height = heights[level] + {"train": 0., "validation": .001, "test": -.001}[split]
        side = 1 if repeat % 2 else -1
        if task == "bar":
            kind = ("bar_start", "bar_finish")[(repeat // 2 + level) % 2]
            gx = float(rng.choice((.72, .78, .82) if kind == "bar_start" else (.89, .95, 1.00)))
            geometry = SceneGeometry(height, 0., 0., False, gx)
        else:
            kind = "stairs"
            geometry = SceneGeometry(height, float(rng.choice((.53, .57, .61))),
                                     float(rng.choice((.118, .133, .144))), True)
        trial = CourseTrial(kind, level, side, float(rng.uniform(.47, 1.15)),
                            float(rng.uniform(0, 1.05)), float(rng.uniform(-.12, .12)),
                            float(rng.uniform(-.21, .21)))
        case = JointCase(f"large-{task}-{split}-{i:04d}", 2, trial, geometry,
                         height_bias=float(rng.uniform(-.008, .008)), height_noise=.005,
                         trigger_offset=float(rng.uniform(-.025, .025)) if task == "bar" else 0.)
        cases.append((case, (repeat // 2) % 2))
    return cases


def init_worker(task):
    global MODEL_INPUT
    torch.set_num_threads(1)
    if task == "bar":
        from large_hurdle import HurdleTrials
        MODEL_INPUT = HurdleTrials()
    else:
        from large_stairs import StairTrials
        MODEL_INPUT = StairTrials()


def simulate(item):
    case, lag, plans = item
    return MODEL_INPUT.simulate(case, lag, plans)


def dataset(pool, cases, plans, output, split):
    features, labels = [], []
    for x, y in pool.map(simulate, ((case, lag, plans) for case, lag in cases), chunksize=1):
        features.append(x)
        labels.append(y)
        if len(features) % 64 == 0:
            print(json.dumps({"event": "collect", "split": split, "cases": len(features),
                              "rollouts": len(features)*len(plans)}), flush=True)
    x, y = np.asarray(features, np.float32), np.asarray(labels, np.float32)
    if not np.isfinite(x).all() or not np.isin(y, [0,1]).all():
        raise ValueError("Nonfinite features or invalid outcome")
    np.savez_compressed(output / f"{split}_outcomes.npz", x=x, y=y)
    return x, y


class PlanNetwork(nn.Module):
    def __init__(self, dimension, n_plans):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("scale", torch.ones(dimension))
        self.encoder = nn.Sequential(nn.Linear(dimension,128), nn.LayerNorm(128), nn.SiLU(),
                                     nn.Linear(128,96), nn.SiLU())
        self.events = nn.Linear(96, n_plans*len(EVENTS))
        self.utility = nn.Linear(96, n_plans)

    def forward(self, x):
        state = self.encoder(torch.clamp((x-self.mean)/self.scale, -6., 6.))
        return self.events(state).reshape(x.shape[0], -1, len(EVENTS)), self.utility(state)


def losses(model, x, y):
    logits, predicted_reward = model(x)
    reward = y @ y.new_tensor(UTILITY)
    event = F.binary_cross_entropy_with_logits(logits, y)
    value = F.smooth_l1_loss(predicted_reward, reward, beta=.55)
    rank_loss = -(F.softmax(reward/.28, dim=1)*F.log_softmax(predicted_reward/.28,dim=1)).sum(dim=1).mean()
    return event + .75*value + .24*rank_loss, event, value


def decisions(model, x):
    logits, value = model(x)
    return (0.5*value + 0.5*(logits.sigmoid() @ x.new_tensor(UTILITY))).argmax(dim=1).cpu().numpy()


def metrics(rows):
    return {**dict(zip(EVENTS,map(int,np.sum(rows,axis=0)))), "cases":len(rows),
            "pass_rate":float(np.mean(rows[:,0])), "mean_reward":float(np.mean(rows @ UTILITY))}


def rank(result):
    return (-result["full"], result["fall"], result["touch"], result["timeout"])


def fit(xt, yt, xv, yv, output, label, epochs):
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    model = PlanNetwork(xt.shape[1], yt.shape[1])
    x, y = torch.from_numpy(xt), torch.from_numpy(yt)
    vx, vy = torch.from_numpy(xv), torch.from_numpy(yv)
    model.mean.copy_(x.mean(dim=0))
    model.scale.copy_(x.std(dim=0,unbiased=False).clamp_min(.002))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.005)
    best, trace = None, []
    for epoch in range(1,epochs+1):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0,len(order),32):
            ix = order[start:start+32]
            loss, _, _ = losses(model,x[ix],y[ix])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            lt = losses(model,x,y)
            lv = losses(model,vx,vy)
            train_reward = metrics(yt[np.arange(len(x)),decisions(model,x)])
            selected = decisions(model,vx)
            valid = metrics(yv[np.arange(len(vx)),selected])
            row = {"epoch":epoch, "train_loss":float(lt[0]), "validation_loss":float(lv[0]),
                   "train_reward":train_reward["mean_reward"], "validation_reward":valid["mean_reward"],
                   "validation_full":valid["full"], "event_bce":float(lv[1]), "value_loss":float(lv[2])}
        trace.append(row)
        # Evaluate the same eight candidate epochs per 40-epoch block.
        if epoch % 5 == 0:
            score = (*rank(valid),row["validation_loss"])
            if best is None or score<best[0]:
                best = (score, epoch, valid)
                torch.save(model.state_dict(),output/f"{label}.pt")
        if epoch == 40 and epochs>40:
            (output/"full_40.pt").write_bytes((output/f"{label}.pt").read_bytes())
            save_json(output/"full_40_choice.json", {"epoch":best[1],"validation":best[2]})
    save_json(output/f"{label}_history.json",trace)
    return {"epoch":best[1],"validation":best[2]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=("bar","stairs"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scenes",type=int,default=576)
    parser.add_argument("--plans",type=int,default=32)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--epochs",type=int,default=160)
    parser.add_argument("--prescreen",type=int,default=0)
    args=parser.parse_args()
    if args.scenes < 144 or args.plans<4 or args.epochs < 45 or not 1<=args.workers<=16:
        parser.error("Require at least 144 scenes, four plans, 45 epochs and 1–16 workers")
    torch.set_num_threads(1)
    output=args.output
    output.mkdir(parents=True,exist_ok=False)
    init_worker(args.task)
    plans=MODEL_INPUT.catalog(max(args.plans,args.prescreen))
    splits={name:cases_for(args.task,name,count) for name,count in (
        ("train",args.scenes),("validation",96),("test",144))}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(args.task,)) as pool:
        if args.prescreen>args.plans:
            # A disjoint discovery sample ranks candidate mechanics before training the selector.
            from hard_course_search import make_panel
            development=make_panel(args.task,"coarse",4)
            work=[(c,d,plans[i:i+1]) for c,d in development for i in range(len(plans))]
            subsets=list(pool.map(simulate,work,chunksize=1))
            records=np.array([y[0] for _,y in subsets]).reshape(len(development),len(plans),len(EVENTS))
            ranked=sorted(range(1,len(plans)),key=lambda i:rank(metrics(records[:,i])))
            indexes=[0,*ranked[:args.plans-1]]
            save_json(output/"discovery.json",{"all_plans":plans,"retained_indexes":indexes,
                      "metrics":[metrics(records[:,i]) for i in range(len(plans))]})
            plans=[plans[i] for i in indexes]
            print(json.dumps({"event":"discovery","previous":metrics(records[:,0]),
                              "best_candidate":metrics(records[:,ranked[0]])}),flush=True)
        save_json(output/"catalog.json",{"task":args.task,"training_seed":TRAIN_SEED,"events":list(EVENTS),
                  "reward_weights":UTILITY.tolist(),"epochs":args.epochs,"plans":plans,
                  "cases":{s:[{"case":c.to_json(),"lag":l} for c,l in cases] for s,cases in splits.items()}})
        xt,yt=dataset(pool,splits["train"],plans,output,"train")
        xv,yv=dataset(pool,splits["validation"],plans,output,"validation")
        choices={"small40":fit(xt[:132],yt[:132],xv,yv,output,"small40",40)}
        choices["full"]=fit(xt,yt,xv,yv,output,"full",args.epochs)
        choices["full_40"]=json.loads((output/"full_40_choice.json").read_text())
        fixed=min(range(len(plans)),key=lambda i:rank(metrics(yt[:,i])))
        choices["fixed"]={"index":fixed,"validation":metrics(yv[:,fixed])}
        choices["prior"]={"index":0,"validation":metrics(yv[:,0])}
        chosen=min(("prior","fixed","full_40","full","small40"),key=lambda n:rank(choices[n]["validation"]))
        save_json(output/"selection.json",{"chosen":chosen,"candidates":choices})
        print(json.dumps({"event":"selected_before_test","chosen":chosen,"candidates":choices}),flush=True)
        xs,ys=dataset(pool,splits["test"],plans,output,"test")
    test={}
    decisions_by_model={}
    for name,definition in choices.items():
        if name in ("prior","fixed"):
            picks=np.full(len(xs),definition["index"],dtype=int)
        else:
            model=PlanNetwork(xs.shape[1],len(plans))
            model.load_state_dict(torch.load(output/f"{name}.pt",map_location="cpu",weights_only=True))
            with torch.no_grad():
                picks=decisions(model.eval(),torch.from_numpy(xs))
        results=ys[np.arange(len(xs)),picks]
        decisions_by_model[name]=picks.tolist()
        test[name]=metrics(results)
        levels=np.array([case.trial.level for case,_ in splits["test"]])
        test[name]["by_level"]=[metrics(results[levels==i]) for i in range(6)]
    save_json(output/"summary.json",{"chosen":chosen,"validation":choices,"test":test,"test_picks":decisions_by_model,
              "available_success_test":int((ys[:,:,0].max(axis=1)>0).sum()),
              "train_size":len(xt)*len(plans),"validation_size":len(xv)*len(plans),"test_size":len(xs)*len(plans)})
    print(json.dumps({"event":"complete","chosen":chosen,"test":{k:v["full"] for k,v in test.items()}}),flush=True)


if __name__=="__main__":
    main()
