"""Portable last-turn and exit gait, shared with stair-only training."""
import numpy as np
import hashlib
from balance_policy import BalanceNet,History,compose,OBS_SIZE,DESCENT_SIZE
from src import ROOT


def registration(layout,bias,side,delay):
    """Only registered geometry, load-independent pose offsets and motor lag."""
    return [side,delay,layout.riser+bias[2],layout.stair_halves[0]+side*bias[1],
            layout.stair_halves[0]-layout.stair_halves[1],1.05+bias[0]]


def inputs(memory,raw,pose,registry,queued,speed,pivot=False):
    side,delay,h,outer,tread,center=registry.T
    x,y,z,yaw=pose.T
    forward=y*side
    lateral=side*(x-center)
    err=side*np.pi/2-yaw
    err=(err+np.pi)%(2.*np.pi)-np.pi
    distance=outer-forward
    top=distance-2.*tread
    cmd=np.empty((len(x),3),np.float32)
    cmd[:,0]=speed*np.clip(1.24-1.48*np.abs(err),.42,1.)
    cmd[:,1]=np.clip(1.42*lateral+.49*np.sin(err),-.20,.20)
    cmd[:,2]=np.clip(3.48*err-.064*raw[:,5],-1.01,1.01)
    if pivot:
        # Rotate over the landing centre. A straight approach before the turn
        # sends the outboard foreleg off a narrow platform.
        c,s=np.cos(yaw),np.sin(yaw)
        dx,dy=center-x,.009*side-y
        w=np.clip((np.abs(err)-.42)/.52,0.,1.)
        w=w*w*(3.-2.*w)
        cmd[:,0]+=w*(np.clip(2.36*(c*dx+s*dy),-.192,.20)-cmd[:,0])
        cmd[:,1]+=w*(np.clip(2.48*(c*dy-s*dx),-.205,.205)-cmd[:,1])
        cmd[:,2]=np.clip(cmd[:,2],-.95,.95)
    body,base=memory.read(raw,cmd)
    features=np.empty((len(x),DESCENT_SIZE),np.float32)
    features[:,:OBS_SIZE]=body
    # Queue and a bounded estimate of the three edges permit anticipation.
    # No hidden traction, payload, force or future foot target enters here.
    features[:,OBS_SIZE:OBS_SIZE+12]=np.column_stack([
        side,delay,(h-.075)*40.,(outer-.55)*12.,(tread-.13)*55.,
        lateral*9.,err*3.,forward*2.,top*5.,(distance-tread)*4.,distance*3.,
        (z-.285-h*np.clip(1.5+((distance-tread)/tread),0.,3.))*10.])
    features[:,OBS_SIZE+12:]=queued*2.
    np.clip(features[:,OBS_SIZE:],-5.,5.,out=features[:,OBS_SIZE:])
    return features,base,cmd


class DescentController:
    def __init__(self,env,config):
        p=ROOT/config["weights"]
        if config.get("sha256") and hashlib.sha256(p.read_bytes()).hexdigest()!=config["sha256"]:
            raise ValueError("Stair descent weights changed")
        self.net=BalanceNet(p)
        if self.net.version!=3:
            raise ValueError("Expected a registered stair residual")
        self.reg=np.array([registration(env.layout,env.bias,env.trial.side,env.lag)])
        self.history=History(env.policy)
        self.speed=config.get("speed",.61)
        self.pivot=config.get("pivot",False)
        self.gain=config.get("gain",1.)
        self.started=False

    def step(self,env):
        sim=env.sim
        if not self.started:
            self.history.clear(0,sim.observation_last_action,sim.last_action)
            self.started=True
        _,_,yaw,_=env._kinematics()
        pose=np.array([[*sim.data.qpos[:3],yaw]])
        pending=env.pending[0] if env.pending else sim.last_action
        raw=sim.observe((0.,0.,0.))[:33][None,:]
        x,base,cmd=inputs(self.history,raw,pose,self.reg,pending[None,:],self.speed,self.pivot)
        action=compose(base,self.net(x),self.gain)
        self.history.advance(pending if env.lag else action[0])
        return cmd[0],action[0]
