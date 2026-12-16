"""Causal Go1 residual policy used by both the physical benchmark and the viewer.

The actor uses the rough gait observation, preceding actions, local command
and their histories. Version 5 adds local depth. No map, contacts, case identifier,
load, world position or friction label is passed to this module.
"""
from pathlib import Path
import numpy as np

OBS_SIZE = 120
FOOT_SIZE = 168
DESCENT_SIZE = 144
TRAIL_SIZE = OBS_SIZE + 8
PREVIEW_SIZE = OBS_SIZE + 54
GUIDE_SIZE = 132
CATCH_SIZE = 136
VERSION = 1
SCALE = np.tile([.32,.46,.56],4).astype(np.float32)
GAIN = np.array([2.1,3.2,4.5,1.8,1.7,1.35,6.,6.,3.],np.float32)
MAX_COMMAND = np.array([.75,.33,.98],np.float32)


class History:
    def __init__(self, policy, n=1):
        self.base = policy
        self.inputs = np.zeros((n,48),np.float32)
        self.actor_input = np.zeros((n,OBS_SIZE),np.float32)
        self.smooth = np.zeros((n,33),np.float32)
        self.slow = np.zeros((n,9),np.float32)
        self.last = np.zeros((n,12),np.float32)
        self.prev = self.inputs[:,33:45]
        self.fresh = np.ones(n,bool)

    def clear(self, indices, previous=0., last=0.):
        self.prev[indices] = previous
        self.last[indices] = last
        self.fresh[indices] = True

    def read(self, state, command):
        x = self.inputs
        x[:,:33] = state
        x[:,45:] = np.clip(command,-MAX_COMMAND,MAX_COMMAND)
        z = self.base.normalize(x)
        nominal = self.base.action(x)
        # Limit the influence of outliers on the residual's memory.
        z[:,:9] = state[:,:9]*GAIN
        z[:,8] += 3.
        z = np.clip(z,-5.,5.)
        if self.fresh.any():
            self.smooth[self.fresh] = z[self.fresh,:33]
            self.slow[self.fresh] = z[self.fresh,:9]
            self.fresh.fill(False)
        self.smooth += .28*(z[:,:33]-self.smooth)
        self.slow += .065*(z[:,:9]-self.slow)
        out=self.actor_input
        out[:,:48]=z
        out[:,45:48]=x[:,45:48]*[2.25,4.,1.8]
        out[:,48:60]=nominal*2.
        out[:,60:72]=self.last*2.
        out[:,72:105]=self.smooth
        out[:,105:114]=self.slow
        out[:,114:117]=(state[:,[0,1,5]]-x[:,45:48])*[3.,4.,1.5]
        out[:,117:120]=(self.smooth[:,[0,1,5]]/GAIN[[0,1,5]]-x[:,45:48])*[3.,4.,1.5]
        return out,nominal

    def advance(self, executed):
        self.prev[:] = self.last
        self.last[:] = executed


class TrailHistory(History):
    """Causal vertical odometry and filtered pitch/roll transients at 50 Hz."""
    def __init__(self,policy,n=1):
        super().__init__(policy,n)
        self.x=np.zeros((n,TRAIL_SIZE),np.float32)
        self.memory=np.zeros((n,6),np.float32)

    def clear(self,indices,previous=0.,last=0.):
        super().clear(indices,previous,last)
        self.memory[indices]=0.

    def read(self,state,command):
        raw,base=super().read(state,command)
        v=state[:,:3]
        w=state[:,3:6]
        # Linear velocity is measured at the simulated IMU, not at the trunk.
        x=v[:,0]+.00617*w[:,1]-.06659*w[:,2]
        y=v[:,1]-.00617*w[:,0]+.01592*w[:,2]
        z=v[:,2]-.01592*w[:,1]+.06659*w[:,0]
        up=-(state[:,6]*x+state[:,7]*y+state[:,8]*z)
        m=self.memory
        m[:,0]=.986*m[:,0]+.02*up
        m[:,1]=.94*m[:,1]+.02*up
        m[:,2]+=.24*(up-m[:,2])
        m[:,3]+=.16*(x-m[:,3])
        m[:,4]+=.19*(y-m[:,4])
        m[:,5]=np.maximum(.89*m[:,5],np.abs(state[:,6]+.061*w[:,1]))
        self.x[:,:OBS_SIZE]=raw
        extra=self.x[:,OBS_SIZE:]
        extra[:,:6]=m*[11.,22.,4.,1.8,4.,6.]
        extra[:,6]=(self.inputs[:,45]-m[:,3])*5.
        extra[:,7]=(state[:,7]-.058*w[:,0])*7.
        np.clip(extra,-4.,4.,out=extra)
        return self.x,base


class FeetHistory(History):
    """Analytic body-frame foot positions and velocities, plus filtered values.

    The simulated ground truth contacts are not accessible here. These are
    velocities of foot centres, not surface slip measurements.
    """
    def __init__(self,policy,n=1):
        super().__init__(policy,n)
        self.x=np.zeros((n,FOOT_SIZE),np.float32)
        self.pose=np.asarray(policy.spec["default_pose"],np.float32)
        self.sign=np.array([-1,1,-1,1],np.float32)
        self.hip=np.array([[.1881,-.04675,0.],[.1881,.04675,0.],
                           [-.1881,-.04675,0.],[-.1881,.04675,0.]],np.float32)
        self.imu=np.array([-.01592,-.06659,-.00617],np.float32)

    def read(self,state,command):
        first=self.fresh.copy()
        raw,nominal=super().read(state,command)
        n=len(raw)
        x=self.x
        x[:,:OBS_SIZE]=raw
        a,h,k=np.moveaxis((state[:,9:21]+self.pose).reshape(n,4,3),2,0)
        ad,hd,kd=np.moveaxis(state[:,21:33].reshape(n,4,3),2,0)
        c,s=np.cos(a),np.sin(a)
        c1,s1,c2,s2=np.cos(h),np.sin(h),np.cos(h+k),np.sin(h+k)
        z0=-.213*(c1+c2)
        dx=-.213*(c1*hd+c2*(hd+kd))
        dz=.213*(s1*hd+s2*(hd+kd))
        y=.08*self.sign*c-z0*s
        z=.08*self.sign*s+z0*c
        rel=np.stack((-.213*(s1+s2),y,z),axis=-1)
        v=np.stack((dx,-ad*z-s*dz,ad*y+c*dz),axis=-1)
        v+=state[:,None,:3]+np.cross(state[:,None,3:6],rel+self.hip-self.imu)
        rel[:,:,1]-=.105*self.sign
        rel[:,:,2]+=.267
        x[:,120:132]=rel.reshape(n,12)*14.
        x[:,132:144]=v.reshape(n,12)*1.65
        np.clip(x[:,120:144],-4.,4.,out=x[:,120:144])
        if first.any():x[first,144:]=x[first,120:144]
        x[:,144:]+=.24*(x[:,120:144]-x[:,144:])
        return x,nominal


class RecoveryGate:
    """Blend two gait residuals using only inertial and commanded motion."""
    def __init__(self,n):
        self.trace=np.zeros((n,4),np.float32)

    def reset(self,idx):
        self.trace[idx]=0.

    def update(self,raw,command):
        gx,gy,gz=raw[:,3:6].T
        x=raw[:,0]+.00617*gy-.06659*gz
        y=raw[:,1]-.00617*gx+.01592*gz
        z=raw[:,2]-.01592*gy+.06659*gx
        up=-(raw[:,6]*x+raw[:,7]*y+raw[:,8]*z)
        m=self.trace
        m[:,0]=.985*m[:,0]+.02*up
        m[:,1]+=.29*(x-m[:,1])
        m[:,2]+=.24*(up-m[:,2])
        pitch=abs(raw[:,6]+.057*gy)
        roll=abs(raw[:,7]-.057*gx)
        risk=np.maximum.reduce(((pitch-.064)*9.,(roll-.055)*11.,
            (-m[:,2]-.055)*6.,(-m[:,0]-.054)*18.,(abs(y)-.14)*6.,
            (command[:,0]-m[:,1]-.155)*3.6))
        target=np.clip(risk,0.,1.)*(command[:,0]>.05)
        m[:,3]+=np.clip(target-m[:,3],-.055,.44)
        return m[:,3:4]


def compose(nominal, residual, gain=1.):
    return np.clip(nominal + np.tanh(residual)*SCALE*np.float32(gain), -1.6, 1.6)


class BalanceNet:
    def __init__(self, path):
        self.path=Path(path)
        with np.load(self.path,allow_pickle=False) as f:
            self.version=int(f["version"])
            if self.version not in (VERSION,2,3,4,5,6,7):
                raise ValueError("Unsupported Go1 balance weights")
            self.layers=[(f[f"w{i}"],f[f"b{i}"]) for i in range(3)]
        dim={VERSION:OBS_SIZE,2:FOOT_SIZE,3:DESCENT_SIZE,4:TRAIL_SIZE,5:PREVIEW_SIZE,6:GUIDE_SIZE,7:CATCH_SIZE}[self.version]
        for w,b in self.layers:
            if (w.shape!=(len(b),dim) or b.ndim!=1 or
                    any(t.dtype!=np.float32 or not np.isfinite(t).all() for t in (w,b))):
                raise ValueError("Invalid Go1 balance actor")
            dim=len(b)
        if dim!=12:
            raise ValueError("Go1 expects twelve joint residuals")

    def __call__(self,x):
        for w,b in self.layers[:-1]:
            x=np.tanh(x@w.T+b)
        w,b=self.layers[-1]
        return x@w.T+b


class BalanceController:
    def __init__(self,base,weights,gain=1.):
        self.net=BalanceNet(weights)
        if self.net.version==3:
            raise ValueError("Stair actors require the registered descent controller")
        if self.net.version in (6,7):
            raise ValueError("A gait adaptation policy requires a separate leg controller")
        self.history={1:History,2:FeetHistory,4:TrailHistory,5:History}[self.net.version](base)
        self.scan=None
        if self.net.version==5:
            from ridge_scan import DepthTrace, DIM
            assert PREVIEW_SIZE==OBS_SIZE+DIM
            self.scan=DepthTrace()
            self.features=np.zeros((1,PREVIEW_SIZE),np.float32)
        self.gain=gain

    def reset(self,previous,last):
        self.history.clear(0,previous,last)
        if self.scan is not None:self.scan.reset(0)

    def step(self,raw,command,frame=None):
        if not np.isfinite(raw).all() or not np.isfinite(command).all():
            raise ValueError("Invalid state for Go1 locomotion")
        x,base=self.history.read(np.asarray(raw[:33],np.float32)[None],command)
        if self.scan is not None:
            self.features[:,:OBS_SIZE]=x
            self.scan.single(self.history.inputs[:,:33],frame,self.features[:,OBS_SIZE:])
            x=self.features
        a=compose(base,self.net(x),self.gain)
        self.history.advance(a)
        return a[0]
