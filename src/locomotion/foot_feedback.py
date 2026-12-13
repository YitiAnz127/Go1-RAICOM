"""Causal history of foot motion inferred from the same Go1 IMU / encoder observations."""
import numpy as np
from go1_motor import Adapt, N_FEAT
from go1_limits import hardware

GEOMETRY=hardware()["geometry"]
ORIGIN=np.array(GEOMETRY["hip_origins_trunk_m"],np.float32)
OFFSET=np.array(GEOMETRY["thigh_lateral_offsets_m"],np.float32)
IMU=np.array(GEOMETRY["imu_xyz_trunk_m"],np.float32)
THIGH=GEOMETRY["thigh_length_m"]
CALF=GEOMETRY["calf_length_m"]
FOOT_FEATS=N_FEAT+40


def feet(raw,pose):
    """Positions from body origin; contact-independent velocity in trunk axes."""
    a,h,k=(raw[9:21]+pose).reshape(4,3).T
    ad,hd,kd=raw[21:33].reshape(4,3).T
    sa,ca=np.sin(a),np.cos(a)
    c1,s1=np.cos(h),np.sin(h)
    c2,s2=np.cos(h+k),np.sin(h+k)
    x=-THIGH*s1-CALF*s2
    z0=-THIGH*c1-CALF*c2
    y=OFFSET*ca-z0*sa
    z=OFFSET*sa+z0*ca
    pos=ORIGIN+np.stack((x,y,z),axis=-1)
    dx=-THIGH*c1*hd-CALF*c2*(hd+kd)
    dz0=THIGH*s1*hd+CALF*s2*(hd+kd)
    dy=-ad*z-sa*dz0
    dz=ad*y+ca*dz0
    v=np.stack((dx,dy,dz),axis=-1)+raw[:3]+np.cross(raw[3:6],pos-IMU)
    return pos,v


class FootFeedback(Adapt):
    def reset(self):
        super().reset()
        self.memory=np.zeros(20,np.float32)
        self.jitter=np.zeros(4,np.float32)
        self.initial=True

    def observe(self,goal,noise=None):
        base=super().observe(goal,noise)
        p,v=feet(self.raw,self.sim.default_pose)
        h=(p@self.raw[6:9]-.262)*16
        speed=np.linalg.norm(v[:,:2],axis=1)
        innovation=np.concatenate((h,v.ravel()*1.8,speed))
        if self.initial:
            self.memory[:]=innovation
            self.initial=False
        else:
            self.memory+=.24*(innovation-self.memory)
        return np.clip(np.concatenate((base,innovation,self.memory)), -5.,5.).astype(np.float32)
