"""Make a small, simulation-only inference bundle; do not change the active manifest here."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

RUNS=Path("runs")
ROOT=RUNS/"go1_selected_b"
BASE=RUNS/"go1_prior_b/active_go1.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")


def build(pose):
    c=read(BASE)
    if sha(BASE)!=sha(RUNS/"active_go1.json"):
        raise ValueError("The baseline changed during testing")
    guard=read(RUNS/"guard_1212b/summary.json")
    assert guard["winner"]=="final"
    for v in guard["tests"].values():
        assert v["selected"]["strict"]==v["selected"]["episodes"]
        assert v["selected"]["selection_cost"]<v["prior"]["selection_cost"]
    for name in ["library","route"]:
        report=read(RUNS/f"{name}_1212b/summary.json")
        passed,fallen=("full","fall") if name=="library" else ("strict","fallen")
        for part in report.values():
            a,b=part["baseline"],part["candidate"]
            assert b[passed]>a[passed] and b[fallen]<=a[fallen] and b["violations"]<=a["violations"]
    road=read(RUNS/"incline_1212b/summary.json")
    for part in road["results"].values():
        a,b=part["baseline"],part["selected"]
        assert b["passed_within_rate"]>=a["passed_within_rate"] and b["falls"]<=a["falls"] and not b["collisions"]
    selected=RUNS/pose
    review=read(selected/"summary.json")
    assert all(review["watchdog"].values())
    assert review["legacy"]["strict"]==27 and not review["test"]["violations"]
    assert review["test"]["strict"]>=390 and review["test"]["by_profile"]["still"]["strict"]==40
    ROOT.mkdir(exist_ok=False)
    for src,name in [(RUNS/"motion_1212b/final.npz","motion.npz"),
                     (RUNS/"motion_1212b/final.zip","walk.zip"),
                     (RUNS/"library_1212b/takeoff_net.pt","jump.pt"),
                     (selected/"squat.npz","squat.npz"),(selected/"selection.json","selection.json"),
                     (RUNS/"incline_1212b/profile.json","terrain.json"),(BASE,"previous.json")]:
        shutil.copyfile(src,ROOT/name)
    c.update(revision="go1-1212-b",walk=str(ROOT/"walk.zip"),
             jump=str(ROOT/"jump.pt"),jump_plans=str(ROOT/"catalog.json"),
             motion=dict(weights=str(ROOT/"motion.npz"),servo=guard["servo"]),
             imitation=dict(directory=str(ROOT),turn_feedback=True,servo=review["servo"]),
             terrain_profile=read(ROOT/"terrain.json"),terrain_selection=str(ROOT/"terrain.json"),
             terrain_controller="outdoor_incline.InclineControl",stair_route=str(ROOT/"stairs.json"))
    save(ROOT/"catalog.json",dict(plans=read(RUNS/"library_1212b/catalog.json")["plans"]))
    rows=read(RUNS/"library_1212b/historical.json")["episodes"]
    old=c["takeoff"]["test"]
    assert [r["case"] for r in rows]==[r["case"] for r in read(old)["episodes"]]
    save(ROOT/"outcomes.json",dict(scenes=old,model="net",outcomes=[r["outcomes"]["net"] for r in rows]))
    c["takeoff"]=dict(catalog=c["jump_plans"],weights=c["jump"],fixed_index=None,test=str(ROOT/"outcomes.json"))
    stairs=read(RUNS/"route_1212b/selection.json")
    stairs["checks"]=[{k:r[k] for k in ("passed","strict","fallen","angle_ticks","speed_ticks","ticks")}
                      for r in read(RUNS/"route_1212b/historical.json")["candidate"]]
    save(ROOT/"stairs.json",stairs)
    save(ROOT/"candidate.json",c)
    save(ROOT/"hashes.json",{f.name:sha(f) for f in ROOT.iterdir() if f.is_file()})
    print("Candidate built",c["revision"])


def confirm():
    for f,digest in read(ROOT/"hashes.json").items():
        if sha(ROOT/f)!=digest:raise ValueError(f)
    replay=read(RUNS/"replay_1212b/summary.json")
    assert {k:v["within_limits"] for k,v in replay.items()}==dict(stairs=78,hurdle=160,baffle=45,dock=47)
    save(ROOT/"replay.json",replay)
    dest=RUNS/"go1_runtime_b.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for f in ROOT.iterdir():
            if f.is_file():z.write(f)
    print(dest,sha(dest),dest.stat().st_size)


def activate():
    for f,digest in read(ROOT/"hashes.json").items():
        if sha(ROOT/f)!=digest:raise ValueError(f)
    active=RUNS/"active_go1.json"
    assert sha(active)==sha(ROOT/"previous.json")
    assert sum(r["cases"] for r in read(ROOT/"replay.json").values())==384
    staged=RUNS/"active_go1.pending"
    with staged.open("xb") as f:f.write((ROOT/"candidate.json").read_bytes())
    staged.replace(active)
    print(sha(active))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("build","confirm","activate"))
    p.add_argument("--pose",default="confirm_1212c")
    a=p.parse_args()
    if a.action=="build":build(a.pose)
    elif a.action=="confirm":confirm()
    else:activate()
