"""Package and verify the Go1 stair experiment without changing the active controller.

The frozen stair gate covers the standard and historical panels. The wider
terrain panel regressed, so this experiment is retained only for replay.
"""
import argparse
import shutil
import zipfile
from pathlib import Path
from walk_gate_dec13 import load,fingerprint,stair_decision,field_decision,motor_decision
from outdoor_fit import save

RUN=Path("runs")
BASIS=RUN/"go1_walk_1213/candidate.json"
ACTIVE=RUN/"active_go1.json"
OUT=RUN/"go1_walk_1213_pm"


def require(ok,message):
    if not ok:raise ValueError(message)


def verify():
    protocol=load(RUN/"walk_dec13_pm/protocol.json")
    require(fingerprint(BASIS)==protocol["active_sha"]==fingerprint(ACTIVE),"Reference changed")
    require(fingerprint(Path(__file__).resolve().parents[1] / "evaluation/walk_gate_dec13.py")==protocol["scoring_sha"],"Gate changed")
    stairs=load(RUN/"stair_test_dec13/summary.json")
    if "test" in stairs:
        gate=stair_decision(stairs["test"]["before"],stairs["test"]["after"],
                            stairs["historical"]["before"],stairs["historical"]["after"])
        selection=load(RUN/"riser_reflex_dec13/selection.json")
        reference=load(RUN/"stair_test_dec13/frozen.json")
        require(stairs["prior_differences"]==0,"Stair replay mismatch")
        if selection["selected"]=="old":
            require(reference["diagnostic_only"] and stairs["diagnostic_gate"]==gate and not stairs["gate"]["promote"],
                    "A runner-up cannot be activated")
        else:
            require(stairs["gate"]==gate and selection["file"]==reference["weights"],"Selection mismatch")
    motor=load(RUN/"motor_audit_dec13/summary.json")
    require(motor_decision(motor["scores"])==motor["gate"],"Gait decision changed")
    field=load(RUN/"field_dec13/summary.json")
    require(field_decision(field)==field["gate"],"Field decision changed")
    require(not field["gate"]["promote"] and not motor["gate"]["promote"],
            "Extra active policy would require separate deployment validation")
    return stairs


def build():
    summary=verify()
    gate=summary["gate"]
    print("stair gate:",gate)
    if not gate["promote"]:return
    OUT.mkdir(exist_ok=False)
    cfg=load(BASIS)
    final=load(RUN/"stair_test_dec13/frozen.json")
    f=Path(final["weights"])
    require(fingerprint(f)==final["sha256"],"Stair SHA mismatch")
    require(final["approach"]==load(cfg["stair_route"])["approach"],"Unexpected ascent change")
    old=load(RUN/"stair_test_dec13/historical.json")["after"]
    require(len(old)==96,"Wrong historical panel")
    checks=[{k:r[k] for k in ("passed","strict","fallen","speed_ticks","angle_ticks","ticks")} for r in old]
    shutil.copyfile(f,OUT/"stairs.zip")
    save(OUT/"stairs.json",dict(controller="reflex",approach=final["approach"],
         policy=str(OUT/"stairs.zip"),checks=checks,inputs=84,outputs=16))
    cfg.update(revision="go1-walk-1213-pm",stairs=str(OUT/"stairs.zip"),stair_route=str(OUT/"stairs.json"))
    save(OUT/"candidate.json",cfg)


def package():
    report=verify()
    require(report["gate"]["promote"],"No stair promotion")
    actual=load(RUN/"walk_replay_pm/summary.json")["stairs"]
    candidate=report["historical"]["after"]
    require(actual["cases"]==96 and actual["passed"]==candidate["passed"] and
            actual["within_limits"]==candidate["strict"],"Stair reload mismatch")
    scores=load(BASIS.parent/"replay.json")["scores"]
    scores["stairs"]=actual
    save(OUT/"replay.json",dict(verified_now=["stairs"],inherited_from=str(BASIS),
                                   scores=scores,gate=report["gate"]))
    files=["candidate.json","stairs.zip","stairs.json","replay.json"]
    save(OUT/"hashes.json",{name:fingerprint(OUT/name) for name in files})
    dest=RUN/"go1_walk_1213_pm.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name in [*files,"hashes.json"]:z.write(OUT/name)
    print("Package:",dest.stat().st_size,fingerprint(dest),fingerprint(OUT/"candidate.json"))


def audit():
    report = verify()
    checks = load(OUT / "hashes.json")
    require(set(checks) == {"candidate.json", "stairs.zip", "stairs.json", "replay.json"},
            "Unexpected package contents")
    names = [*checks, "hashes.json"]
    with zipfile.ZipFile(OUT.with_suffix(".zip")) as z:
        require(sorted(z.namelist()) == sorted((OUT / name).as_posix() for name in names),
                "Unexpected archive members")
        for name in names:
            path = OUT / name
            require(z.read(path.as_posix()) == path.read_bytes(), name)
            if name in checks:
                require(fingerprint(path) == checks[name], name)
    cfg, basis = load(OUT / "candidate.json"), load(BASIS)
    require(cfg.keys() == basis.keys() and
            {k for k in cfg if basis[k] != cfg[k]} == {"stairs", "stair_route", "revision"},
            "Changes outside stair scope")
    route = load(OUT / "stairs.json")
    require(Path(cfg["stair_route"]) == OUT / "stairs.json" and
            Path(cfg["stairs"]) == OUT / "stairs.zip" and route["policy"] == cfg["stairs"] and
            route["controller"] == "reflex", "Mismatched controller")
    require(checks["stairs.zip"] == load(RUN / "stair_test_dec13/frozen.json")["sha256"],
            "Packaged model differs from evaluated model")
    replay = load(OUT / "replay.json")
    require(replay["gate"] == report["gate"] and replay["verified_now"] == ["stairs"] and
            replay["scores"]["stairs"] == load(RUN / "walk_replay_pm/summary.json")["stairs"],
            "Replay mismatch")
    print("Archive verified. Retained for replay only. Active:", basis["revision"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=["verify","build","package","audit"])
    a=p.parse_args()
    {"verify":verify,"build":build,"package":package,"audit":audit}[a.job]()
