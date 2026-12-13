"""Recreate the first 90 mm test case as display-only 50 Hz traces on the training host."""
import argparse
from pathlib import Path
import numpy as np
from passage_stairs import START,MANIFEST,Link,load
from passage_clock import setup,run,MAX
from walk_gate_dec13 import fingerprint
from outdoor_fit import save

DATA=Path("runs/passage_equal_dec13")


def export(folder):
    folder.mkdir(exist_ok=False,parents=True)
    setups=load(DATA/"test_protocol.json")
    idx=next(i for i,c in enumerate(setups["inputs"]) if c["stairs"]["case"]["geometry"]["height"]==.09)
    entry=setups["inputs"][idx]
    cases=load(DATA/"summary.json")
    frozen=load(DATA/"frozen.json")
    assert frozen["max_steps"]==MAX
    selection=load(DATA/"selection.json")["profile"]
    assert selection==setups["approaches"][1]
    setup()
    frames={}
    results={}
    for k,mode in enumerate(setups["approaches"]):
        row=load(DATA/f"test_{k}.json")["episodes"][idx]
        seq=[]
        result=run((entry,Link(**mode)),recording=seq)
        for key in ("baffle","aligned","stable","passed","contacts","fall","limits","substeps","total_s"):
            if row[key]!=result[key]:raise RuntimeError(("reference mismatch",key,row[key],result[key]))
        assert len(seq)*10==row["substeps"]
        frames[f"q{k}"]=np.array(seq,np.float32)
        results[str(k)]=result
        print(k,result["case_id"],result["stable"],len(seq),result["total_s"],flush=True)
    file=folder/"paired_poses.npz"
    np.savez_compressed(file,**frames)
    pack=dict(revision=MANIFEST["revision"],source_sha=fingerprint(DATA/"test_protocol.json"),timing=frozen,
       selected=selection,episode=entry,source_index=idx,offset=START,dt=.02,poses_sha=fingerprint(file),
       results=results,metrics=cases,scope="First 9cm test case; recorded poses from simulated dynamics, not live tracking.")
    save(folder/"passage.json",pack)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    export(p.parse_args().output)
