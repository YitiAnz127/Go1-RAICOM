"""Offline contact audit on the previous *development* high-relief layout family.
A foot speed or normal is diagnostic only. It never enters the learned actor.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
import mujoco
from walk_field import build,Scheme,record,end_check
from outdoor_fit import save

COLS=("t","x","y","z","vx","vy","vz","roll","pitch","up","wx","wy","wz","contacts",
      "max_slip","mean_slip","steepest","peak_vertical","extension","clipped","effort_cap",
      "vx_cmd","yaw_cmd","lift_cmd","ankle_low","ankle_high","height_mean","body_z_rate")


def inspect(job):
    root,kind,seed=job
    env,agent=build(kind,seed,True,Scheme(kind="classic",current_servo=True),None)
    plant=env.robot
    m,d=plant.model,plant.data
    prior=plant.step
    frames=[]
    wrench=np.empty(6)
    def capture(v,w,lift=0.):
        result=prior(v,w,lift)
        if plant.warming:return result
        slips=[]
        steep=peak=0.
        for i,c in enumerate(d.contact):
            if c.efc_address<0:continue
            a,b=c.geom1,c.geom2
            if a in plant.foot_ids:a,b=b,a
            if b not in plant.foot_ids:continue
            mujoco.mj_contactForce(m,d,i,wrench)
            if wrench[0]<4:continue
            nr=c.frame[:3]
            vfoot=np.zeros(3)
            mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_GEOM,b,twist,0)
            vfoot[:]=twist[3:]+np.cross(twist[:3],c.pos-d.geom_xpos[b])
            slips.append(float(np.linalg.norm(vfoot-np.dot(vfoot,nr)*nr)))
            steep=max(steep,1.-abs(nr[2]))
            peak=max(peak,wrench[0])
        rot=d.xmat[plant.base].reshape(3,3)
        q=d.qpos[7:].reshape(4,3)
        feet=(d.geom_xpos[plant.foot_ids]-d.qpos[:3])@rot
        height=-feet[:,2]
        frames.append([d.time,*d.qpos[:3],*(rot.T@d.qvel[:3]),np.arctan2(rot[2,1],rot[2,2]),
            np.arcsin(np.clip(-rot[2,0],-1,1)),rot[2,2],*d.qvel[3:6],len(slips),max(slips,default=0),
            sum(slips)/max(1,len(slips)),steep,peak,height.max(),plant.saturations,
            plant.effort_at_limit,v,w,lift,q[:,2].min(),q[:,2].max(),height.mean(),d.qvel[2]])
        return result
    twist=np.zeros(6)
    plant.step=capture
    r=record(env,agent,"diagnosis")
    before=np.asarray(frames)
    assert before.shape[1]==len(COLS)
    why=plant.stop_reason
    hold=end_check(plant) if r["reached"] else None
    r.update(file=f"{kind}_{seed}.npz",end_cause=why,hold=hold)
    np.savez_compressed(root/r["file"],observations=before)
    return r


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    # Earlier development seeds only; no final acceptance layout.
    jobs=[(a.output,k,seed) for seed in range(9732100,9732106)
          for k in ("mixed","rubble","cross_slope","roots","ripples")]
    with ProcessPoolExecutor(a.workers) as pool:
        rows=[]
        for row in pool.map(inspect,jobs):
            rows.append(row)
            print(row["kind"],row["seed"],row["end_cause"],row["strict"],round(row["advance"],1))
    save(a.output/"summary.json",dict(columns=COLS,episodes=rows))
    print(Counter((r["kind"],r["end_cause"]) for r in rows))
