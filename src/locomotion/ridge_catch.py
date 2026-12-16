"""Causal gait correction, used only on a loss of posture or forward motion."""
import numpy as np
from balance_policy import BalanceNet,compose,CATCH_SIZE

CORRECTION=np.tile([.32,.40,.51],4).astype(np.float32)


class CatchState:
    def __init__(self,n):
        self.value=np.zeros((n,1),np.float32)

    def reset(self,idx):
        self.value[idx]=0.

    def sense(self,raw,cmd,proposal,out):
        gx,gy,gz=raw[:,3:6].T
        x=raw[:,0]+.00617*gy-.06659*gz
        y=raw[:,1]-.00617*gx+.01592*gz
        z=raw[:,2]-.01592*gy+.06659*gx
        down=raw[:,6]*x+raw[:,7]*y+raw[:,8]*z
        pitch=raw[:,6]+.056*gy
        roll=raw[:,7]-.056*gx
        stall=cmd[:,0]-x
        angle=np.maximum(abs(pitch),abs(roll))
        level=np.maximum.reduce(((angle-.113)*10.5,(down-.20)*6.5,
               np.minimum((stall-.185)*6.,(angle-.039)*14.),
               np.minimum((stall-.29)*8.,(down-.01)*9.)))
        signal=np.clip(level,0.,1.)*(cmd[:,0]>.22)
        self.value[:,0]=np.maximum(signal,self.value[:,0]*.908-.043)
        self.value[cmd[:,0]<=.15]=0.
        out[:,:12]=proposal*2.
        out[:,12]=self.value[:,0]
        out[:,13]=np.clip(7.*pitch,-4.,4.)
        out[:,14]=np.clip(7.*roll,-4.,4.)
        out[:,15]=np.clip(4.*down,-4.,4.)

    def apply(self,proposal,delta,strength=1.):
        amount=np.clip(self.value*np.float32(strength),0.,1.)
        return np.clip(proposal+amount*CORRECTION*np.tanh(delta),-1.6,1.6)


class Recovery:
    def __init__(self,path,strength=1.):
        self.net=BalanceNet(path)
        self.strength=float(strength)
        if self.net.version!=7 or not 0.<self.strength<=1.55:
            raise ValueError("Invalid corrective gait")
        self.state=CatchState(1)
        self.obs=np.empty((1,CATCH_SIZE),np.float32)
        self.reset()

    def reset(self):
        self.state.reset(0)
        self.calls=self.active=0

    def step(self,controller,raw,cmd):
        s=controller.history
        x=raw[None,:33]
        z,base=s.read(x,cmd)
        proposed=compose(base,controller.net(z),controller.gain)
        self.obs[:,:120]=z
        self.state.sense(x,cmd[None],proposed,self.obs[:,120:])
        self.calls+=1
        if self.state.value[0,0]>0.:
            self.active+=1
            proposed=self.state.apply(proposed,self.net(self.obs),self.strength)
        s.advance(proposed)
        return proposed[0]
