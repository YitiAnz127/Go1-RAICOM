"""Short, bounded foot and velocity corrections for a fixed rough gait.

The same primitive table is used when labelling training rollouts and
when taking a decision. No simulated ground or absolute pose is consumed.
"""
import numpy as np
from balance_policy import compose,GAIN
from ridge_guidance import Guidance

# Forward and transverse speeds, yaw, steering multiplier, and leg corrections.
# Hip and knee are normalized servo actions, not joint angles or torques.
MOVES=np.array([
    [0.,0.,0.,1.,0.,0.,0.,0.,0.,0.],
    [-.165,0.,0.,1.,0.,0.,0.,0.,0.,0.],
    [.126,0.,0.,1.,0.,0.,0.,0.,0.,0.],
    [0.,0.,0.,.10,0.,0.,0.,0.,0.,0.],
    [-.064,-.120,-.246,.54,0.,0.,0.,0.,0.,0.],
    [-.064,.120,.246,.54,0.,0.,0.,0.,0.,0.],
    [.044,0.,0.,.84,.052,.020,0.,0.,0.,.022],
    [0.,0.,0.,1.,-.043,0.,0.,0.,0.,0.],
    [0.,0.,0.,1.,0.,.060,0.,0.,0.,0.],
    [0.,0.,0.,1.,0.,-.060,0.,0.,0.,0.],
    [.044,0.,0.,.75,0.,0.,.065,0.,0.,0.],
    [.044,0.,0.,.75,0.,0.,-.065,0.,0.,0.],
    [-.035,0.,0.,.77,0.,0.,0.,.132,0.,0.],
    [-.060,0.,0.,.87,0.,0.,0.,0.,.064,0.],
    [.048,0.,0.,.64,0.,0.,0.,0.,-.055,0.],
    [.032,0.,0.,.72,0.,0.,0.,0.,0.,.116],
],np.float32)
COUNT=len(MOVES)
SPAN=15
FRONT=np.array([1.,1.,-1.,-1.],np.float32)
SIDE=np.array([-1.,1.,-1.,1.],np.float32)


def act(source,actor,z,nominal,inputs,cmd,moves,t,pose):
    if t<0 or t>=SPAN:
        return cmd,compose(nominal,actor(z))
    amount=min(.50*(t+1.),.25*(SPAN-t),1.)*(cmd[:,0]>.26)
    delta=moves*amount[:,None].astype(np.float32)
    steer=1.+delta[:,3]-amount.astype(np.float32)
    ref=cmd.copy()
    ref[:,0]+=delta[:,0]
    ref[:,1]=np.clip(steer*ref[:,1]+delta[:,1],-.17,.17)
    ref[:,2]=np.clip(steer*ref[:,2]+delta[:,2],-.64,.64)
    req=inputs.copy()
    req[:,45:48]=ref
    base=source.action(req)
    feat=z.copy()
    feat[:,45:48]=ref*[2.25,4.,1.8]
    feat[:,48:60]=base*2.
    feat[:,114:117]=(req[:,[0,1,5]]-ref)*[3.,4.,1.5]
    feat[:,117:120]=(feat[:,[72,73,77]]/GAIN[[0,1,5]]-ref)*[3.,4.,1.5]
    adjusted=compose(base,actor(feat))
    q=adjusted.reshape(-1,4,3)
    target=q*.5+pose
    now=req[:,9:21].reshape(-1,4,3)+pose
    def fore(p):
        return -.213*(np.sin(p[:,:,1])+np.sin(p[:,:,1]+p[:,:,2]))
    swing=np.clip((fore(target)-fore(now)-.002)/.065,0.,1.)
    extend=delta[:,4,None]+delta[:,5,None]*FRONT+delta[:,6,None]*SIDE-delta[:,7,None]*swing
    q[:,:,1]-=extend
    q[:,:,2]+=2.*extend
    q[:,:,0]+=delta[:,8,None]*SIDE
    q[:,:,1]+=delta[:,9,None]*(1.-swing)
    return ref,np.clip(adjusted,-1.6,1.6)


LOSS=np.array([7.,5.5,.87,.68,.43,.21,.18,.43,.41,.16],np.float32)


class ChoiceNet:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.weights={k:f[k] for k in f.files}
        w=self.weights
        if not all(x.dtype==np.float32 and np.isfinite(x).all() for x in w.values()):
            raise ValueError("Invalid correction parameters")
        np.testing.assert_array_equal(MOVES,w["moves"])
        if w["mean"].shape!=(183,) or w["scale"].shape!=(183,) or np.any(w["scale"]<=0.):
            raise ValueError("Invalid local feedback normalization")
        width=183
        count=len(w['w0'])
        for j in range(3):
            layer=w['w'+str(j)]
            if layer.ndim!=3 or layer.shape[2]!=width or layer.shape[:2]!=(count,len(w['b'+str(j)][0])):
                raise ValueError("Invalid feedback layer")
            width=layer.shape[1]
        if width!=len(LOSS)*COUNT:raise ValueError("Unexpected number of outcomes")

    def predict(self,x):
        w=self.weights
        v=np.clip((x-w['mean'])/w['scale'],-4.5,4.5)
        for j in range(3):
            v=(w['w'+str(j)]@v[...,None])[...,0]+w['b'+str(j)]
            if j<2:v=np.tanh(v)
        return (1./(1.+np.exp(-np.clip(v,-36.,36.)))).reshape(-1,COUNT,len(LOSS))

    def choose(self,x,margin=.14,caution=.38,trigger=0.):
        y=self.predict(x)
        if trigger and y[:,0,:2].sum(axis=1).mean()<trigger:
            return 0
        cost=y@LOSS
        benefit=cost[:,:1]-cost
        value=benefit.mean(0)-caution*benefit.std(0)
        k=int(np.argmax(value))
        return k if value[k]>margin else 0


class ChooseStep:
    def __init__(self,pose,path,margin=.14,caution=.38,trigger=0.):
        self.net=ChoiceNet(path)
        self.pose=np.array(pose,np.float32).reshape(1,4,3)
        self.motion=Guidance(1,pose)
        self.margin=margin
        self.caution=caution
        self.trigger=trigger
        if not (0.<=margin<=4. and 0.<=caution<=3. and 0.<=trigger<=1.):
            raise ValueError("Invalid intervention threshold")
        self.reset()

    def reset(self):
        self.motion.reset(0)
        self.frame=0
        self.age=0
        self.choice=0
        self.counts=np.zeros(COUNT,int)

    def step(self,control,raw,command,frame):
        h=control.history
        cmd=command[None]
        sensor=raw[None,:33]
        cue=self.motion
        cue.scan.single(sensor,frame,cue.patch)
        cue.input(sensor,cmd,h.last)
        z,base=h.read(sensor,cmd)
        if cmd[0,0]<=.26:
            self.choice=0
        elif self.frame%5==0 and not self.choice:
            x=np.concatenate((z[0],cue.features[0,69:]))
            self.choice=self.net.choose(x,self.margin,self.caution,self.trigger)
            self.counts[self.choice]+=1
            self.age=0
        if self.choice:
            cmd,u=act(h.base,control.net,z,base,h.inputs,cmd,MOVES[self.choice:self.choice+1],
                      self.age,self.pose)
            self.age+=1
            if self.age>=SPAN:self.choice=0
        else:
            u=compose(base,control.net(z))
        self.frame+=1
        h.advance(u)
        return cmd[0],u[0]
