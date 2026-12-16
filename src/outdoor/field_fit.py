"""Match the directional gait to sloped terrain using local surface estimates.
No ground type, map, true z, future turn or episode seed enters the controller.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import math
import json
import numpy as np
from survey_ground import BASE,FieldEnv,ROADS,record,summarize,simulate
from outdoor_fit import save
from go1_terrain import CAM_OFFSET,CAM_TILT
from go1_pair import rotation

V,U=np.mgrid[:12,:24]
RIGHT=((U+.5)/12-1)*np.tan(np.deg2rad(43.5))
DOWN=((V+.5)/6-1)*np.tan(np.deg2rad(29.0))
RAYS=np.stack([np.ones_like(U),-RIGHT,-DOWN],axis=-1)@rotation(0.,CAM_TILT).T
OFFSET=np.array(CAM_OFFSET)


def unproject(depth,valid,angles):
    xyz=(OFFSET+RAYS[valid]*depth[valid,None])@rotation(*angles).T
    xyz[:,2]+=.288
    return xyz


@dataclass(frozen=True)
class Survey:
    cruise:float=.43
    lift:float=.008
    over:float=.027
    throttle:float=.0
    roll_gain:float=.0
    yaw_kp:float=1.8
    yaw_damp:float=.12
    decay:float=.28
    ceiling:float=.09
    slope_boost:float=0.
    damping:float=.08335004260363964
    brace:float=.5665484275534944
    bias:float=.075
    roll_bias:float=0.


class SurveyControl:
    def __init__(self,profile=Survey()):
        self.p=profile
        self.history=deque(maxlen=8)
        self.last_reason="start"
        self.latch=False
        self.expires=self.blind=-1.
        self.lastframe=-.1
        self.filtered=np.zeros(3)
        self.support=0
        self.shifts=0
        self.imu_pitch=0.
        self.imu_roll=0.
        self.roughness=0.
        self.rise=0.

    def stop(self,label):
        self.filtered.fill(0.)
        self.last_reason=label
        self.support=0
        return 0.,0.,0.

    def drop_suspected(self,x,y,z,near):
        return np.count_nonzero(near&(z<-.26))>=2 or np.count_nonzero(near&(x<.99)&(z<-.19))>=3

    def act(self,obs):
        t=float(obs["t"])
        stamp=float(obs.get("depth_source_t",t))
        self.history.append((t,obs["roll"],obs["pitch"]))
        if self.latch:return self.stop("edge")
        d=np.asarray(obs["depth"])
        valid=np.isfinite(d)&(d>=.20)&(d<=4.)&obs["valid"]
        if not 0<=t-stamp<=.25 or valid.mean()<.14 or valid[-4:,7:17].mean()<.32:
            self.blind=t+.37
            return self.stop("depth_loss")
        if stamp<=self.lastframe+1e-7:return self.stop("stale")
        self.lastframe=stamp
        history=np.asarray(self.history)
        angles=[np.interp(stamp,history[:,0],history[:,i]) for i in (1,2)]
        x,y,z=unproject(d,valid,angles).T
        b=np.clip(obs["bearing"],-.38,.38)
        f=x*math.cos(b)+y*math.sin(b)
        lat=y*math.cos(b)-x*math.sin(b)
        ahead=(f>.30)&(f<1.42)&(abs(lat)<.36)
        front=(x>.27)&(x<1.4)&(abs(y)<.32)
        near=ahead|front
        # Treat a large negative return as a discontinuity, not a steeper desired heading.
        if self.drop_suspected(x,y,z,near):
            self.latch=True
            return self.stop("edge")
        upright=(x>.23)&(x<1.95)&((abs(y)<.46)|(abs(lat)<.42))
        obstacle=np.count_nonzero(upright&(z>.24+.10*np.maximum(0.,x-.9)))>=2
        watcher=getattr(getattr(self,"track",None),"watcher",None)
        if watcher is not None:
            obstacle=watcher.obstructed(obs,x,y,z,lat,upright,obstacle)
        if obstacle:
            self.expires=t+.62
        if t<self.expires:return self.stop("vertical")
        if t<self.blind:return self.stop("reacquire")
        if near.sum()<12 or np.count_nonzero(front&(x<.89))<4:return self.stop("unknown")
        # Fit an inclined local plane using an outlier-resistant second pass.
        coords=np.stack([x[near]-.74,y[near],np.ones(int(near.sum()))],axis=1)
        elev=z[near]
        plane=np.linalg.solve(coords.T@coords+np.diag([.006,.006,.0001]),coords.T@elev)
        e=elev-coords@plane
        weights=np.minimum(1.,.044/(np.abs(e)+1e-9))
        plane=np.linalg.solve((coords.T*weights)@coords+np.diag([.006,.006,.0001]),(coords.T*weights)@elev)
        err=elev-coords@plane
        peak=np.percentile(err,94.)
        # Uphill or sideways bank is allowed only with visible support on both sides.
        if abs(plane[1])>.43 or plane[0]<-.39 or abs(plane[2])>.21:
            return self.stop("rough_or_unverified")
        if not (np.any(front&(y>.06)) and np.any(front&(y<-.06))):return self.stop("one_sided")
        if np.max(elev)>.23 and peak>.083:return self.stop("steep")
        if self.support==0:
            self.filtered=plane
        self.support+=1
        self.filtered+=self.p.decay*(plane-self.filtered)
        sx,sy,zc=self.filtered
        self.imu_pitch+=.32*(obs["pitch"]-self.imu_pitch)
        self.imu_roll+=.32*(obs["roll"]-self.imu_roll)
        self.roughness=max(self.roughness*.84,min(.095,peak))
        self.rise=max(self.rise*.82,np.percentile(elev,90.))
        v=np.clip(self.p.cruise+self.p.slope_boost*np.clip(sx,0.,.29)
                  -self.p.throttle*np.clip(self.roughness/.06,0,1),.24,.70)
        w=self.p.yaw_kp*np.clip(obs["bearing"],-.66,.66)-self.p.yaw_damp*obs["yaw_rate"]+self.p.roll_gain*sy
        w+=self.p.roll_bias*self.imu_roll
        w=np.clip(w,-.64,.64)
        lift=self.p.lift+self.p.over*np.clip((self.roughness-.013)/.045,0,1)
        lift+=self.p.ceiling*np.clip(self.rise-.07,.0,.12)
        lift=float(np.clip(lift,0,.072))
        self.last_reason="rough" if self.roughness>.031 else "field"
        return float(v),float(w),lift


def tuning(p):
    return dict(BASE["terrain_profile"],velocity_damping=p.damping,brace=p.brace,low_speed_bias=p.bias)


def run(job):
    road,seed,hard,profile,short=job
    env=FieldEnv(road,seed,hard,tuning(profile))
    if short:env.scene.goal=(9.5,env.scene.goal[1])
    ctrl=SurveyControl(profile)
    return record(env,ctrl,"survey",deadline=46. if short else 76.)


def rank(result):
    ok=[r for r in result if r["strict"]]
    good=len(ok)
    rough=sum(r["strict"] and r["stress"] for r in result)
    fails=sum(r["fallen"] or r["exited"] or r["collision"] for r in result)
    violation=sum(r["angle_excess"] or r["overspeed"] for r in result)
    cost=np.mean([r["angular95"]+.22*r["elapsed"] for r in ok]) if ok else 1000
    return (good+rough*.15-fails*.35-.5*violation,good,-fails,-cost)


def proposals():
    yield Survey()
    # Vary travel speed and swing height together, including the unmodified rough gait.
    for v,lift,add in ((.34,0,0),(.40,0.,0.),(.49,0.,0.),(.57,0.,0.),(.62,.008,0.),
                       (.365,.012,.025),(.39,.018,.012),(.48,.014,.015),(.55,.018,.014),
                       (.49,.012,.034),(.56,.008,.03),(.42,.02,.02)):
        yield Survey(cruise=v,lift=lift,over=add)
    for v,damp,g,b in ((.44,.05,.95,.32),(.39,.11,.65,-.25),(.49,.13,.4,.4),(.46,.06,.7,.6)):
        yield Survey(cruise=v,damping=damp,brace=g,roll_gain=b,slope_boost=.3)


def sample(seed,n):
    return [(road,seed+i,hard) for i in range(n) for hard in (True,False) for road in ROADS]


def evaluate(pool,root,name,scenes,profile,short=False):
    if profile is None:
        rows=list(pool.map(simulate,[(k,i,h,"long",{}) for k,i,h in scenes]))
    else:
        rows=list(pool.map(run,[(k,i,h,profile,short) for k,i,h in scenes]))
    m=summarize(rows)
    m["score"]=rank(rows)
    save(root/f"{name}.json",dict(profile=asdict(profile) if profile else "long",metrics=m,episodes=rows))
    print(name,m["strict"],m["n"],m["fallen"],m["exited"],m["timeout"],round(m["angular95"],1),
          m["by_kind"],flush=True)
    return m


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.output
    root.mkdir(exist_ok=False,parents=True)
    options=list(proposals())
    save(root/"protocol.json",dict(dev=9733200,val=9733300,test=9733400,
         settings=list(map(asdict,options)),note="Static rough height fields, new profiles for known clear routes only"))
    with ProcessPoolExecutor(a.workers) as pool:
        screen=[evaluate(pool,root,f"dev{i}",sample(9733200,1),p,True) for i,p in enumerate(options)]
        ids=sorted(range(len(screen)),key=lambda i:screen[i]["score"],reverse=True)[:4]
        val={i:evaluate(pool,root,f"val{i}",sample(9733300,3),options[i]) for i in ids}
        best=max(ids,key=lambda k:val[k]["score"])
        save(root/"selection.json",dict(chosen=best,profile=asdict(options[best]),val=val,dev=screen))
        stats={}
        for name,prof in (("baseline",None),("candidate",options[best])):
            stats[name]=evaluate(pool,root,name,sample(9733400,10),prof)
            save(root/"summary.json",stats)
