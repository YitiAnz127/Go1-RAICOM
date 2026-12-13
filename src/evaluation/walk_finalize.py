"""Complete one frozen simulation round. Never starts training or schedules anything."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

RUN=Path('runs')
ROOT=RUN/'go1_walk_1213'
CONTROL=RUN/'go1_selected_b/candidate.json'
CURRENT=RUN/'active_go1.json'
BASELINE="381de3c37f8e3e2f2ee010f7e976c54276b01224e7e703fd2fb10edd31311f36"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf8")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def require(condition,why):
    if not condition:raise RuntimeError(why)


def start():
    require(digest(CONTROL)==digest(CURRENT)==BASELINE,"The active policy changed")
    ROOT.mkdir(exist_ok=False)
    cfg=read(CONTROL)
    report=read(RUN/"precision_q1/summary.json")
    b=report["baffle"]
    require(not b["reference_mismatch"],"Original baffle outcomes differ")
    require(all(b[k][-1]["strict"]>b[k][0]["strict"] and b[k][-1]["contact"]<=b[k][0]["contact"]
                and b[k][-1]["fallen"]<=b[k][0]["fallen"] for k in ("test","shift","previous")),
            "Insufficient precision-walk evidence")
    settings=read(RUN/"precision_q1/baffle/selection.json")["plan"]
    require(settings["speed"]==settings["smoothing"]==settings["slew"]==1.,"Unexpected actuator mapping")
    cfg["motion_profiles"]["baffle"]=settings["servo"]
    old=read(Path(cfg["servo_results"])/"baffle.json")
    observations=read(RUN/"precision_q1/baffle/previous.json")
    require(observations["cases"]==old["cases"],"Mismatched baffle scenes")
    keys=old["trials"]["selected"][0].keys()
    rows=[{k:v for k,v in dict(r,task="baffle",index=i).items() if k in keys}
          for i,r in enumerate(observations["trials"][-1])]
    save(ROOT/"baffle.json",rows)
    cfg["revision"]="go1-walk-1213"
    cfg["walking_checks"]=dict(baffle=str(ROOT/"baffle.json"))
    save(ROOT/"candidate.json",cfg)
    print("Prepared baffle. Keeping existing docking, terrain and motor policies.")


def stairs():
    cfg=read(ROOT/"candidate.json")
    gate=read(RUN/"step_accept_q1/gate.json")
    print("Stair acceptance",gate)
    if not gate["promote"]:return
    path=RUN/"step_accept_q1"
    choice=read(path/"frozen.json")
    model=Path(choice["file"])
    require(digest(model)==choice["sha256"],"Invalid stair policy")
    if model!=Path(cfg["stairs"]):
        new=ROOT/"stairs.zip"
        shutil.copyfile(model,new)
        cfg["stairs"]=str(new)
    previous=read(path/"historical.json")
    checks=[{k:r[k] for k in ("passed","strict","fallen","speed_ticks","angle_ticks","ticks")} for r in previous["candidate"]]
    save(ROOT/"stairs.json",dict(controller="forecast",approach=choice["approach"],policy=cfg["stairs"],checks=checks))
    cfg["stair_route"]=str(ROOT/"stairs.json")
    save(ROOT/"candidate.json",cfg)


def verify():
    cfg=read(ROOT/"candidate.json")
    before=read(CONTROL)
    extended=cfg["stair_route"]!=before["stair_route"]
    require(extended==read(RUN/"step_accept_q1/gate.json")["promote"],"Wrong stair version")
    report=read(RUN/"go1_selected_b/replay.json")
    changes=["baffle"]+["stairs"]*int(extended)
    for task in changes:
        row=read(RUN/f"walk_check_{task}_q1/summary.json")[task]
        require(row["cases"]==report[task]["cases"] and row["within_limits"]>=report[task]["within_limits"],
                "Release replay differs")
        report[task]=row
    save(ROOT/"replay.json",dict(verified_now=changes,inherited_from=str(CONTROL),scores=report))
    print("Changed",changes,"reference",report)
    save(ROOT/"hashes.json",{f.name:digest(f) for f in ROOT.iterdir() if f.is_file() and f.name!="hashes.json"})
    dest=RUN/"go1_walk_1213.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name in [*read(ROOT/"hashes.json"),"hashes.json"]:
            z.write(ROOT/name)
    print("runtime",digest(dest),dest.stat().st_size)


def activate():
    require(digest(CURRENT)==digest(CONTROL)==BASELINE,"Baseline changed")
    for name,h in read(ROOT/"hashes.json").items():
        require(digest(ROOT/name)==h,f"Bad checksum for {name}")
    cfg=read(ROOT/"candidate.json")
    for k in ("walk","baffle","stairs","dock","jump","terrain_model","stair_route"):
        require(Path(cfg[k]).is_file(),"Runtime asset missing: "+k)
    require("baffle" in read(ROOT/"replay.json")["verified_now"],"No replay")
    pending=RUN/"walk-q1.pending"
    with pending.open("xb") as f:f.write((ROOT/"candidate.json").read_bytes())
    pending.replace(CURRENT)
    print(cfg["revision"],digest(CURRENT))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","stairs","verify","activate"))
    args=parser.parse_args()
    dict(start=start,stairs=stairs,verify=verify,activate=activate)[args.action]()
