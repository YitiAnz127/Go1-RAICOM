"""Estimate initial friction and load from a short walking history.

The estimator is evaluated at the end of the first 64 control periods. It is
not an oracle for later surface changes. Only proprioception, past actions
and requested velocities are supplied by the runtime.
"""
from pathlib import Path
import numpy as np
from foot_feedback import feet

LENGTH=64


def signals(sequence,home):
    """Augment each sample with body-relative foot velocities and heights."""
    x=np.asarray(sequence,dtype=np.float32)
    values=[]
    for row in x:
        q,v=feet(row,np.asarray(home,np.float32))
        height=q@row[6:9]
        values.append(np.concatenate([row,v.ravel(),height,np.linalg.norm(v[:,:2],axis=1)]))
    return np.asarray(values,np.float32)


class Grip:
    def __init__(self,file,pose):
        with np.load(file,allow_pickle=False) as f:
            self.w={k:f[k] for k in f.files}
        if any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in self.w.values()):
            raise ValueError('Invalid response predictor')
        if self.w['mean'].shape!=(68,) or self.w['scale'].shape!=(68,) or np.min(self.w['scale'])<=0.:
            raise ValueError('Invalid normalization')
        self.pose=np.asarray(pose,np.float32)
        self.frames=int(self.w.get("frames",[LENGTH])[0])
        if self.frames not in (15,LENGTH):raise ValueError("Unsupported sensor history length")
        self.buffer=np.empty((self.frames,48),np.float32)
        self.reset()

    def reset(self):
        self.at=0
        self.estimate=None
        self.usable=False

    def push(self,state,previous,command):
        if self.at>=self.frames:return
        row=self.buffer[self.at]
        row[:33]=state[:33]
        row[33:45]=previous
        row[45:]=command
        self.at+=1
        if self.at==self.frames:
            self.usable=bool(np.isfinite(self.buffer).all() and
                             (self.frames==15 or (self.buffer[:,45]>.35).mean()>.67))
            if self.usable:self.estimate=self.predict(signals(self.buffer,self.pose))

    def predict(self,features):
        w=self.w
        x=np.clip((features-w['mean'])/w['scale'],-5.,5.).T
        for i in range(2):
            weight=w[f'w{i}']
            windows=np.lib.stride_tricks.sliding_window_view(x,weight.shape[2],axis=1)
            z=windows[:,::2,:].transpose(1,0,2).reshape(windows[:,::2,:].shape[1],-1)
            x=np.tanh(z@weight.reshape(len(weight),-1).T+w[f'b{i}']).T
        v=np.r_[x.mean(1),x.std(1),x.max(1),x[:,:5].mean(1)]
        y=np.tanh(w['w2']@v+w['b2'])
        z=w['w3']@y+w['b3']
        return np.array([.49+.12*z[0],.89+.48*z[1],1./(1.+np.exp(-np.clip(z[2],-30.,30.)))])
