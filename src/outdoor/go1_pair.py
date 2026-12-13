"""Go1 paired front/chin sensor approximation for a near-ground simulation experiment.

Uses offsets and depth range in go1_hardware.json; idealised upright rectified
views sampled at 24 x 16 per camera. Calibration and stereo quality are *not*
measurements of the lab unit. Inputs are ranges, timestamped IMU attitude and a
local direction cue. No image resynthesis or far-field information is available.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import mujoco
from go1_limits import hardware
from go1_terrain import Go1Walk,Go1Stress,stress

N,M=16,24
CAMS=hardware()["cameras"]
RMIN,RMAX=CAMS["depth_range_m"]
XYZ=np.array([CAMS["mounts"][k]["xyz_m"] for k in ("front","chin")])
FOV=np.deg2rad([112.,94.])
CENTRAL=np.s_[0:N,5:19]


def directions(fov):
    # Forward points down the trunk x axis. Chin optical axis is -z.
    x,y=np.meshgrid((2*(np.arange(M)+.5)/M-1)*np.tan(fov[0]*.5),
                    (2*(np.arange(N)+.5)/N-1)*np.tan(fov[1]*.5))
    front=np.stack((np.ones_like(x),-x,-y),axis=-1)
    chin=np.stack((-y,-x,-np.ones_like(x)),axis=-1)
    out=np.stack((front,chin))
    return out/np.linalg.norm(out,axis=-1,keepdims=True)


DIR=directions(FOV)


def rotation(roll,pitch,yaw=0.):
    sx,cx,sy,cy,sz,cz=math.sin(roll),math.cos(roll),math.sin(pitch),math.cos(pitch),math.sin(yaw),math.cos(yaw)
    return np.array([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],
                     [sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])


class ShortRange:
    """Radial range cap is conservative relative to wrapping a flat depth image."""
    def __init__(self,env,shift):
        self.model=env.robot.model
        self.data=env.robot.data
        self.base=env.body
        self.scene=env.scene
        self.rng=np.random.default_rng(env.seed+19031)
        params=np.random.default_rng(env.seed+18937)
        self.poses=XYZ.copy()
        self.rays=DIR.copy()
        self.sigma=.002
        self.drop=.025
        if shift:
            self.poses+=params.uniform(-.008,.008,(2,3))
            for i in (0,1):
                self.rays[i]=directions(FOV+np.deg2rad(params.uniform(-4,4,2)))[i]@rotation(
                    *np.deg2rad(params.uniform(-2.,2.,3))).T
            self.sigma=.005
            self.drop=.085
        self.group=np.array([0,0,0,0,0,1],np.uint8)
        self.geom=np.empty(1,np.int32)

    def capture(self,t):
        rot=self.data.xmat[self.base].reshape(3,3)
        pos=self.data.xpos[self.base]
        image=np.zeros((2,N,M))
        for j in range(2):
            origin=pos+rot@self.poses[j]
            vec=np.ascontiguousarray(self.rays[j].reshape(-1,3)@rot.T)
            for i,ray in enumerate(vec):
                image[j].flat[i]=mujoco.mj_ray(self.model,self.data,origin,ray,self.group,1,-1,self.geom)
        valid=(image>=RMIN)&(image<=RMAX)&(self.rng.random(image.shape)>self.drop)
        # Depth dropouts, not privileged floor or object labels.
        if self.rng.random()<.14:
            j=int(self.rng.integers(2))
            x=int(self.rng.integers(0,M-6))
            y=int(self.rng.integers(0,N-4))
            valid[j,y:y+5,x:x+7]=False
        interval=self.scene.loss_interval
        if interval and interval[0]<=t<interval[1]:
            valid[:]=False
        noisy=np.round(np.clip(image+self.rng.normal(0.,self.sigma,image.shape),RMIN,RMAX),3)
        return np.where(valid,noisy,0).reshape(2*N,M).astype(np.float32),valid.reshape(2*N,M)


class Onboard:
    """Mix in before Go1Walk or Go1Stress. Fault buffer and physical evaluator are retained."""
    perturb=False

    def reset(self):
        self.t=0.
        self.robot.start(self.scene)
        self.camera=ShortRange(self,self.perturb)
        self.origin=tuple(map(float,self.robot.data.qpos[:3]))
        if self.fault:
            self.buffer.clear()
            stress.validate_physics(self)
        return self._observe()


class PairWalk(Onboard,Go1Walk):
    pass


class PairFault(Onboard,Go1Stress):
    pass


@dataclass(frozen=True)
class Settings:
    speed:float=.32
    cruise:float=.36
    lift:float=.072
    rise_speed:float=.40
    grade_speed:float=.56
    lift_limit:float=.051
    grade_lift:float=.008
    slope_duration:float=3.6
    yaw_gain:float=1.82
    baseline:bool=False


def cloud(depth,valid,angle):
    mask=valid.reshape(2,N,M)
    ranges=depth.reshape(2,N,M)
    pts=XYZ[:,None,None,:]+DIR*ranges[...,None]
    xyz=pts[mask]@rotation(*angle).T
    xyz[:,2]+=.288
    return xyz


class LocalPair:
    def __init__(self,settings=Settings()):
        self.p=settings
        self.history=deque(maxlen=8)
        self.last_reason="init"
        self.last_t=-10.
        self.prev_t=-10.
        self.cliff=False
        self.wait_until=self.grade_until=self.cross_until=-1.
        self.rise_hits=self.grade_hits=0
        self.cross_lift=0.
        self.recover_until=-1.
        self.lost=False

    def command(self,label,v=0.,w=0.,h=0.):
        self.last_reason=label
        return float(v),float(w),float(h)

    def obstructed(self,obs,x,y,z,f,l):
        barrier=(f>.22)&(f<1.10)&(abs(l)<.34)&(z>.19)
        return np.count_nonzero(barrier)>=4

    def act(self,obs):
        t=obs["t"]
        self.history.append((t,obs["roll"],obs["pitch"]))
        age=t-obs.get("depth_source_t",t)
        valid=obs["valid"]&np.isfinite(obs["depth"])&(obs["depth"]>=RMIN-1e-6)&(obs["depth"]<=RMAX+1e-6)
        if self.cliff:return self.command("cliff")
        if (t<=self.prev_t or not 0<=age<=.25 or valid[N:,:].mean()<.42
              or valid[CENTRAL].sum()<16):
            self.lost=True
            self.grade_hits=self.rise_hits=0
            self.grade_until=self.cross_until=-1.
            return self.command("invalid")
        self.prev_t=t
        if self.lost:
            self.lost=False
            self.recover_until=t+.32
        hist=np.asarray(self.history)
        stamp=t-age
        angles=tuple(float(np.interp(stamp,hist[:,0],hist[:,i])) for i in (1,2))
        x,y,z=cloud(obs["depth"],valid,angles).T
        b=float(np.clip(obs["bearing"],-.7,.7))
        c,s=math.cos(b),math.sin(b)
        f,l=x*c+y*s,-x*s+y*c
        corridor=(abs(l)<.238)&(f>.31)&(f<1.06)
        danger=(abs(y)<.225)&(x>.27)&(x<.9)
        under=(abs(y)<.215)&(x>.12)&(x<.44)
        z0=np.median(z[under]) if under.sum()>=9 else 0.
        rel=z-np.clip(z0,-.045,.045)
        ledge=(np.count_nonzero(danger&(z<-.23))>=3 or
               np.count_nonzero(danger&(z<-.16))>=8)
        if ledge:
            self.cliff=True
            return self.command("cliff")
        # A tall object inside the swept corridor. No path or scene identifier.
        if self.obstructed(obs,x,y,z,f,l):
            self.wait_until=t+.52
        if self.wait_until>t:return self.command("obstacle")
        if self.recover_until>t:return self.command("reacquire")
        if np.count_nonzero(corridor & (rel<.175) & (rel>-.145))<12:
            return self.command("no_support")
        w=np.clip(self.p.yaw_gain*b,-.57,.57)
        if self.p.baseline:
            return self.command("constant",self.p.speed,w,0.)
        # Median heights in disjoint ground bands. A ramp has persistent slope;
        # a curb or strip has a localised elevation jump.
        heights=[]
        for a,d in ((.29,.43),(.43,.56),(.56,.69),(.69,.83),(.83,1.025)):
            band=corridor&(f>a)&(f<=d)
            if np.count_nonzero(band)>=3:
                heights.append((float(np.median(f[band])),float(np.median(rel[band]))))
        high=corridor&(rel>self.p.lift_limit)&(rel<.183)
        steep=False
        if len(heights)>=4:
            deltas=np.diff(heights,axis=0)
            slopes=deltas[:,1]/np.maximum(.035,deltas[:,0])
            up=(slopes>.08)&(slopes<.36)
            steep=bool(np.any(up[:-1]&up[1:]) and heights[-1][1]-heights[0][1]>.055)
        if stamp>self.last_t:
            self.grade_hits=self.grade_hits+1 if steep else 0
            self.rise_hits=self.rise_hits+1 if high.sum()>=4 else 0
            self.last_t=stamp
        if self.grade_hits>=2:
            self.grade_until=t+self.p.slope_duration
        if self.rise_hits>=2 and self.grade_until<t:
            self.cross_until=t+2.3
        if t<self.grade_until:return self.command("grade",self.p.grade_speed,w,self.p.grade_lift)
        if t<self.cross_until:return self.command("rise",self.p.rise_speed,w,self.p.lift)
        return self.command("walk",self.p.cruise,w,0.)
