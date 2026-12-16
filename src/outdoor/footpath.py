"""Short-horizon path selection from the onboard depth proxy.

All positions are relative to the initial goal ray. Older pixels fill the
blind region below the nose. No scene, terrain API, seed or physical state
object enters this module.
"""
from collections import deque
from pathlib import Path
import math
import numpy as np
from field_fit import unproject
from src import ROOT

RES=.06
NX,NY=32,31
CX,CY=2,15
WINDOW_X=np.arange(-5,7)*RES
WINDOW_Y=np.arange(-4,5)*RES
DX,DY=np.meshgrid(WINDOW_X,WINDOW_Y,indexing='ij')
STATIONS=np.array([.54,.72,.90,1.08])
OFFSETS=np.arange(-5,6)*.082


def smooth(a,w):
    # Normalized separable tent filter. Invalid rays carry no height.
    b=np.zeros_like(a)
    b[1:]=a[:-1]
    b[:-1]+=a[1:]
    b+=w*a
    c=b*w
    c[:,1:]+=b[:,:-1]
    c[:,:-1]+=b[:,1:]
    return c


def sample(a,x,y):
    u=np.clip(x/RES+CX,0.,NX-1.0001)
    v=np.clip(y/RES+CY,0.,NY-1.0001)
    i=u.astype(np.int32)
    j=v.astype(np.int32)
    f=u-i
    g=v-j
    return (1.-f)*((1.-g)*a[i,j]+g*a[i,j+1])+f*((1.-g)*a[i+1,j]+g*a[i+1,j+1])


class GroundWindow:
    def __init__(self):
        self.points=deque(maxlen=22)
        self.pose=deque(maxlen=4)
        self.last=-1.
        self.level=0.
        self.raw_velocity=0.
        self.filtered=0.
        self.traverse=0.
        self.origin=0.
        self.floor=deque([0.],maxlen=68)
        self.count=0

    def motion(self,up,speed):
        self.level+=.01*(up+self.raw_velocity)
        self.raw_velocity=up
        self.filtered+=.24*(up-self.filtered)
        # A spatial average keeps the altitude estimate local even on long
        # trips, and does not erase the dip while the machine waits.
        self.traverse+=.02*max(0.,speed)
        if self.traverse>=.05:
            self.traverse-=.05
            self.floor.append(self.level)
            self.origin=sum(self.floor)/max(45,len(self.floor))

    @property
    def relative(self):
        return self.level-self.origin

    def read(self,o,cross):
        stamp=float(o.get('depth_source_t',o['t']))
        now=float(o['t'])
        d=max(.32,float(o["distance"]))
        theta=-float(o["bearing"])-math.asin(np.clip(cross/d,-.75,.75))
        # The axial coordinate grows towards the goal. The unknown initial
        # offset cancels when old returns are registered to the latest pose.
        origin=-math.sqrt(max(0.,d*d-cross*cross))
        self.pose.append((now,origin,cross,theta,self.level,float(o['roll']),float(o['pitch'])))
        if not (self.last<stamp and 0.<=now-stamp<=.125):return None
        t,px,py,yaw,z,roll,pitch=min(self.pose,key=lambda p:abs(p[0]-stamp))
        if abs(t-stamp)>.012:return None
        self.last=stamp
        depth=o['depth']
        mask=o['valid']&np.isfinite(depth)&(depth>=.20)&(depth<=2.45)
        if mask[-5:,6:18].sum()<24:return None
        x,y,h=unproject(depth,mask,(roll,pitch,0.)).T
        c,s=math.cos(yaw),math.sin(yaw)
        X=c*x-s*y
        Y=s*x+c*y
        ok=(X>.20)&(X<1.82)&(abs(Y)<1.03)&(h>-.46)&(h<.4)
        if ok.sum()<22:return None
        group=np.column_stack((X[ok]+px,Y[ok]+py,h[ok]+z))
        self.points.append((stamp,group))
        while self.points and now-self.points[0][0]>2.12:self.points.popleft()
        allpoints=np.concatenate([v for t,v in self.points])
        x,y,h=allpoints.T
        i=np.rint((x-origin)/RES+CX).astype(np.int32)
        j=np.rint((y-cross)/RES+CY).astype(np.int32)
        keep=(i>=0)&(i<NX)&(j>=0)&(j<NY)
        flat=i[keep]*NY+j[keep]
        n=np.bincount(flat,minlength=NX*NY).reshape(NX,NY)
        u=np.bincount(flat,h[keep],minlength=NX*NY).reshape(NX,NY)
        mass=smooth(n.astype(float),2.55)
        height=smooth(u,2.55)/np.maximum(mass,.01)
        # Fill small stereo shadows, penalizing weak support separately.
        broad=smooth(mass,1.8)
        reference=smooth(height*mass,1.8)/np.maximum(.01,broad)
        height=np.where(mass>=1.8,height,reference)
        height=np.where(broad>.01,height,self.level)
        self.count+=1
        return height-self.level,np.clip(mass/6.,0.,1.),theta


def geometric(patch,confidence,weights):
    # A patch covers the current/predicted four support positions, the trunk
    # and the area just in front of both forelegs.
    z=patch
    rail=z[...,1:11,2:7:4]
    rise=rail[...,2:,:]-rail[...,:-2,:]
    high=np.maximum(0.,rise-.019).max(axis=(-2,-1))
    drop=np.maximum(0.,-rise-.026).max(axis=(-2,-1))
    bank=abs(rail[...,0]-rail[...,1]).max(axis=-1)
    fore=rail[...,7:10,:].mean(axis=(-2,-1))
    hind=rail[...,:3,:].mean(axis=(-2,-1))
    center=z[...,4:7,3:6].max(axis=(-2,-1))
    mid=np.maximum(0.,center-.5*(fore+hind)-.018)
    nose=np.maximum(0.,z[...,9:12,2:7].max(axis=(-2,-1))-hind-.049)
    texture=np.mean(np.abs(rail[...,1:,:]-rail[...,:-1,:]),axis=(-2,-1))
    twist=abs((rail[...,2,0]-rail[...,2,1])-(rail[...,8,0]-rail[...,8,1]))
    cost=sum(a*b for a,b in zip((high,drop,bank,mid,nose,texture,twist),weights,strict=True))
    return cost


class ProfileRisk:
    def __init__(self,path):
        with np.load(ROOT/path,allow_pickle=False) as f:
            self.w={k:f[k] for k in f.files}
        for v in self.w.values():
            if v.dtype!=np.float32 or not np.isfinite(v).all():raise ValueError("Invalid terrain forecaster")

    def __call__(self,patch):
        w=self.w
        z=patch.reshape(-1,DX.size).astype(np.float32)
        z=np.clip((z-z.mean(1,keepdims=True))*25.,-4.,4.)
        z=np.tanh(z@w['w0'].T+w['b0'])
        z=np.tanh(z@w['w1'].T+w['b1'])
        y=z@w['w2'].T+w['b2']
        return (1./(1.+np.exp(-np.clip(y,-20.,20.)))).reshape(*patch.shape[:2],-1)


class FootPath:
    def __init__(self,*,weights=None,network=None,bend=.12,memory=.11,center=.085,
                 response=.40,threshold=.021,unknown=.15,reach=.99,max_side=.57,
                 strength=1.,brake=0.,feed=.0,mode="geometry",valley=0.,extension=0.,
                 onset=.087,flank=0.,inertia=.0):
        self.scan=GroundWindow()
        self.weights=weights or [1.,.54,.43,1.10,.52,1.30,.25]
        self.net=ProfileRisk(network) if network else None
        self.bend=bend
        self.memory=memory
        self.center=center
        self.response=response
        self.threshold=threshold
        self.unknown=unknown
        self.reach=reach
        self.max_side=max_side
        self.strength=strength
        self.brake=brake
        self.feed=feed
        self.mode=mode
        self.valley=valley
        self.extension=extension
        self.onset=onset
        self.flank=flank
        self.inertia=inertia
        self.target=0.
        self.rate=0.
        self.risk=0.
        self.events=0
        self.path_peak=0.
        self.lane=0.

    def extend(self,cmd,action):
        if not self.extension or cmd[0]<.22:return action
        depth=-self.scan.relative-.085*self.scan.filtered
        amount=np.clip((depth-self.onset)/.052,0.,1.)
        if amount>0.:
            d=self.extension*amount
            action[1::3]-=.5*d
            action[2::3]+=d
            np.clip(action,-1.6,1.6,out=action)
        return action

    def plan(self,o,track):
        result=self.scan.read(o,track.cross)
        if result is None or o["distance"]<1.95 or self.scan.count<5:
            self.target*=.79
            self.rate*=.7
            self.risk*=.75
            return self.target
        terrain,confidence,heading=result
        cross=track.cross
        target=np.clip(cross+OFFSETS,-self.max_side,self.max_side)
        delta=target-cross
        u=np.clip((STATIONS-.12)/self.reach,0.,1.)
        blend=u*u*(3.-2.*u)
        remaining=.23*track.drift+.044*math.sin(heading)
        drift=delta[:,None]*blend+remaining*(1.-.63*blend)
        # Rotate the estimated footprint into the local tangent of each curve.
        tangent=np.arctan(np.clip((delta[:,None]-.52*remaining)*(6.*u*(1.-u))/self.reach,-.5,.5))
        c=np.cos(tangent)[:,:,None,None]
        s=np.sin(tangent)[:,:,None,None]
        x=STATIONS[None,:,None,None]+c*DX-s*DY
        y=drift[:,:,None,None]+s*DX+c*DY
        patches=sample(terrain,x,y)
        seen=sample(confidence,x,y)
        support=seen[:,:,2:10,1:8].mean(axis=(2,3))
        geom=geometric(patches,seen,self.weights)
        cost=geom
        if self.net:
            estimate=self.net(patches)
            pred=.59*estimate[:,:,0]+.28*estimate[:,:,1]+.21*estimate[:,:,2]
            cost=pred if self.mode=='forecast' else .56*geom+.58*pred
        if self.valley:
            rails=patches[:,:,2:10,2:7:4]
            footbed=.7*rails.mean(axis=(2,3))+.3*rails.min(axis=2).mean(axis=2)
            horizon=footbed+self.scan.relative
            cost=cost+self.valley*np.clip(-horizon-.051,0.,.12)
        if self.flank:
            cost=cost+self.flank*np.maximum(abs(drift+cross)-.26,0.)**2
        weight=np.array([.76,1.,1.,.70])
        terrain_cost=(.55*(cost*support*weight).max(1)+
                      .45*((cost*weight*support).sum(1)/np.maximum((weight*support).sum(1),.01)))
        middle=len(OFFSETS)//2
        missing=np.maximum(0.,.82-support).mean(1)
        score=(terrain_cost+self.unknown*missing+self.bend*abs(delta)+self.center*abs(target)
               +self.memory*abs(target-self.target))
        choice=int(np.argmin(score))
        ref=int(np.argmin(abs(target-self.target)))
        confidence_ok=support[choice,1:3].min()>.62
        improvement=score[ref]-score[choice]
        desired=self.target
        if confidence_ok and improvement>self.threshold:
            desired=float(target[choice])
            self.events+=1
        elif terrain_cost[middle]<.097 and abs(self.target)>.018:
            desired*=.74
        self.lane=self.inertia*self.lane+(1.-self.inertia)*desired
        correction=float(np.clip(self.response*(self.lane-self.target),-.078,.078))
        self.target+=correction
        self.rate+=.30*(correction*10.-self.rate)
        self.path_peak=max(self.path_peak,abs(self.target))
        self.risk=.64*self.risk+.36*float(terrain_cost[middle])
        return self.target
