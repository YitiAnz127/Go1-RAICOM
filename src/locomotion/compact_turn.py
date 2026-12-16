"""Optional direction-aware policy for short, registered stair landings."""
import numpy as np
from descent_policy import DescentController,inputs
from balance_policy import compose


def compact_choice(config,geometry,bias,lag,side):
    """Use only the measured rise, registered tread width and turn request."""
    rule=config.get("compact_descent")
    if not rule or side!=rule["side"]:return None
    half=geometry.outer+side*bias[1]-2.*geometry.tread
    if geometry.height+bias[2]<rule["min_rise"] or half>rule["max_half"]:
        return None
    return rule["by_delay"].get(str(lag))


def reflect_joints(x):
    """Reflect hip abduction and swap FR/FL and RR/RL."""
    q=np.asarray(x)
    a=q.reshape(-1,4,3)[:,[1,0,3,2],:].copy()
    a[:,:,0]*=-1.
    return a.reshape(q.shape)


def reflect_sensor(raw):
    """Apply the sagittal reflection about the base, not the IMU site."""
    x=raw.copy()
    # The IMU lies at y=-.06659 m. Reflect the trunk velocity and
    # angular pseudovector, then put the velocity back at that same site.
    x[...,0]-=.13318*raw[...,5]
    x[...,2]+=.13318*raw[...,3]
    x[...,[1,3,5,7]]*=-1.
    x[...,9:21]=reflect_joints(raw[...,9:21])
    x[...,21:33]=reflect_joints(raw[...,21:33])
    return x


class ReflectedTurn(DescentController):
    def __init__(self,env,config):
        super().__init__(env,config)
        self.reg[0,0]*=-1.

    def step(self,env):
        s=env.sim
        if not self.started:
            self.history.clear(0,reflect_joints(s.observation_last_action),reflect_joints(s.last_action))
            self.started=True
        _,_,yaw,_=env._kinematics()
        x,y,z=s.data.qpos[:3]
        pose=np.array([[x,-y,z,-yaw]])
        pending=reflect_joints(env.pending[0] if env.pending else s.last_action)
        raw=reflect_sensor(s.observe((0.,0.,0.))[:33][None,:])
        obs,base,cmd=inputs(self.history,raw,pose,self.reg,pending[None,:],self.speed,self.pivot)
        a=compose(base,self.net(obs),self.gain)
        self.history.advance(pending if env.lag else a[0])
        cmd[:,1:]*=-1.
        return cmd[0],reflect_joints(a[0])
