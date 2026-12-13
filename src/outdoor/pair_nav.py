"""Body-relative, short-range obstacle memory for simulated front/chin views."""
from dataclasses import dataclass,asdict
import math
import numpy as np
from go1_pair import LocalPair,Settings,CENTRAL,N
from pair_trials import trial,create


@dataclass(frozen=True)
class Waypoint(Settings):
    gap: float=.334
    width: float=.242
    lateral: float=.63
    rate: float=1.95
    pace: float=.265
    tilt_threshold: float=.285
    hold_time: float=3.6
    narrow: float=.27
    anticipation: float=.90


def planar(angle):
    s,c=math.sin(angle),math.cos(angle)
    return np.array([[c,-s],[s,c]])


class NearNav(LocalPair):
    def __init__(self,settings=Waypoint()):
        super().__init__(settings)
        self.cells={}
        self.yaw=0.
        self.tprev=None
        self.yawprev=0.
        self.turn=0.
        self.turn_time=-1.
        self.clear_time=-1.
        self.ped=None
        self.stopping_since=None

    def obstructed(self,obs,x,y,z,f,l):
        tall=(x>.18)&(x<1.10)&(abs(y)<.74)&(z>self.p.tilt_threshold)
        if not tall.any():return False
        # A central upright object or dual leg-like columns should cause a hold.
        ahead=(f>.20)&(f<1.10)&(np.abs(l)<.216)
        central=tall&ahead&(z>.493)
        split=tall&(f>.2)&(abs(l)<.26)&(z>.275)&(z<.63)
        if np.count_nonzero(central)>=3 and np.any(split&(l>.035)) and np.any(split&(l<-.035)):
            self.ped=obs["t"]
        centre_low=((abs(l)<.20)&(f>.16)&(z>.24)&(z<.49))
        if self.ped is not None:
            if np.count_nonzero(centre_low)>=2:self.ped=obs["t"]
            if obs["t"]-self.ped<.68:return True
            self.ped=None
        if obs["t"]<self.wait_until:return True if np.count_nonzero(centre_low)>2 else False
        if np.count_nonzero(tall)<2:return False
        points=np.column_stack((x[tall],y[tall]))
        cells=np.rint((points@self.rot.T+self.pos)/.04).astype(int)
        for a,b in cells:self.cells[(a,b)]=obs["t"]
        return False

    def act(self,obs):
        t=obs["t"]
        if self.tprev is not None:
            self.yaw+=.5*(t-self.tprev)*(self.yawprev+obs["yaw_rate"])
        self.tprev,self.yawprev=t,obs["yaw_rate"]
        self.rot=planar(self.yaw)
        self.goal=obs["distance"]*np.array([math.cos(obs["bearing"]),math.sin(obs["bearing"])])
        self.pos=-(self.rot@self.goal)
        self.cells={k:v for k,v in self.cells.items() if t-v<self.p.hold_time}
        ref=super().act(obs)
        if self.last_reason=="invalid" and obs["valid"][N:].mean()>.60 and obs["valid"][CENTRAL].sum()<16:
            self.clear_time=t+.9
        if ref[0]<=0:return ref
        if t<self.clear_time:return self.command("scan")
        if not self.cells:return ref
        points=(np.asarray(list(self.cells),float)*.04-self.pos)@self.rot
        return self.avoid(obs,points,ref)

    def avoid(self,obs,points,ref):
        # Estimate corridor bounds normal to the local goal vector. Keep previous
        # obstacles visible while their near edge passes below the chin camera.
        turn=np.clip(obs["bearing"],-1.1,1.1)
        ahead=points@planar(turn)
        mask=(ahead[:,0]>-.09)&(ahead[:,0]<min(1.07,obs["distance"]))&(abs(ahead[:,1])<.64)
        if not mask.any():return ref
        a=points[mask]
        if np.linalg.norm(a,axis=1).min()<.236:return self.command("clearance_stop")
        # Local straight-line paths with clearance for the swept trunk.
        angles=np.linspace(-1.18,1.18,41)
        u=np.stack((np.cos(angles),np.sin(angles)))
        along=a@u
        across=abs(a@np.stack((-np.sin(angles),np.cos(angles))))
        gap=np.hypot(across,along-np.clip(along,0.,self.p.anticipation))
        clearance=gap.min(axis=0)
        risk=np.max(np.maximum(self.p.gap-gap,0.)*(1.12-np.clip(along,0.,.9)*.30),axis=0)
        risk[clearance<self.p.width]+=2.
        cost=abs(angles-turn)+.15*abs(angles-self.turn)+.08*abs(angles)+risk*14.
        pick=int(cost.argmin())
        if clearance[pick]<self.p.width:return self.command("no_route")
        angle=angles[pick]
        self.turn=angle
        speed=min(ref[0],self.p.pace)*np.clip(1.-abs(angle)*.63,.3,1.)
        if abs(angle)>.88:speed=0.
        return self.command("bypass",speed,np.clip(self.p.rate*angle,-.74,.74),ref[2])


def navigate(job):
    r,profile,shift,record=job
    env=create(r,shift)
    return trial(env,r,NearNav(profile),shift,record)
