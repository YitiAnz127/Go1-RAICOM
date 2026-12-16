"""Ten-hertz gait adaptation using a fixed low-level actor.

Projected relative heights and recent IMU motion are sufficient inputs. A
zero output leaves the original command and actions intact. Forward changes
are disabled for stops and for the final slow approach to the target.
"""
import numpy as np
from ridge_scan import DepthTrace, DIM
from balance_policy import GAIN, GUIDE_SIZE


class Guidance:
    def __init__(self,n,pose,scan=None):
        self.pose=np.asarray(pose,np.float32).reshape(1,4,3)
        self.n=n
        self.scan=DepthTrace(n) if scan is None else scan
        self.features=np.zeros((n,GUIDE_SIZE),np.float32)
        self.patch=self.features[:,78:]
        assert self.patch.shape==(n,DIM)
        self.filtered=np.zeros((n,9),np.float32)
        self.motion=np.zeros((n,9),np.float32)
        self.target=np.zeros((n,12),np.float32)
        self.control=np.zeros_like(self.target)
        self.front=np.array([1,1,-1,-1],np.float32)
        self.left=np.array([-1,1,-1,1],np.float32)
        self.tick=0

    def reset(self,idx):
        self.scan.reset(idx)
        self.target[idx]=self.control[idx]=self.motion[idx]=self.filtered[idx]=0.
        self.features[idx]=0.
        self.tick=0

    def input(self,x,cmd,last):
        a=self.features
        a[:,:9]=x[:,:9]*GAIN
        a[:,8]+=3.
        a[:,9:21]=x[:,9:21]*3.4
        a[:,21:33]=x[:,21:33]*.135
        a[:,33:36]=cmd*[2.,5.,1.8]
        a[:,36:48]=last*1.65
        a[:,48:60]=self.control
        self.filtered+=.12*(a[:,:9]-self.filtered)
        a[:,60:69]=self.filtered
        gx,gy,gz=x[:,3:6].T
        vx=x[:,0]+.00617*gy-.06659*gz
        vy=x[:,1]-.00617*gx+.01592*gz
        vz=x[:,2]-.01592*gy+.06659*gx
        up=-(vx*x[:,6]+vy*x[:,7]+vz*x[:,8])
        m=self.motion
        m[:,0]=.986*m[:,0]+.02*up
        m[:,1]=.941*m[:,1]+.02*up
        m[:,2]+=.25*(up-m[:,2])
        m[:,3]+=.2*(vx-m[:,3])
        m[:,4]+=.18*(vy-m[:,4])
        m[:,5]=np.maximum(m[:,5]*.90,np.abs(x[:,6]+.059*gy))
        m[:,6]=np.maximum(m[:,6]*.90,np.abs(x[:,7]-.059*gx))
        m[:,7]+=.065*(x[:,6]-m[:,7])
        m[:,8]+=.065*(x[:,7]-m[:,8])
        a[:,69:78]=m*[13.,23.,4.,2.5,5.,7.,7.,9.,9.]
        np.clip(a[:,:78],-4.,4.,out=a[:,:78])
        return a

    def set_target(self,raw):
        self.target[:]=np.tanh(raw)

    def command(self,command):
        # Keep the original stopping and yaw limits. Use the preceding
        # command envelope for slowing at the destination.
        active=np.clip((command[:,0:1]-.224)/.165,0.,1.)
        self.control+=.43*(self.target-self.control)
        self.signal=self.control*active
        x=command.copy()
        x[:,0]+=self.signal[:,0]*.092
        x[:,1]+=self.signal[:,1]*.068
        x[:,2]+=self.signal[:,2]*.152
        x[:,1]=np.clip(x[:,1],-.135,.135)
        x[:,2]=np.clip(x[:,2],-.64,.64)
        return x

    def correct(self,state,action):
        s=self.signal
        joint=state[:,9:21].reshape(self.n,4,3)+self.pose
        wish=action.reshape(self.n,4,3)*.5+self.pose
        def x(q):
            return -.213*(np.sin(q[:,:,1])+np.sin(q[:,:,1]+q[:,:,2]))
        advancing=np.clip((x(wish)-x(joint)-.002)/.069,0.,1.)
        # Leg extension by hip/knee pairs, with a smaller differential
        # adjustment for each end and side of the body.
        ext=.026*s[:,3,None]+.019*s[:,4,None]*self.front+.017*s[:,5,None]*self.left
        ext-=(.028*s[:,6,None]+.017*s[:,7,None]*self.front)*advancing
        delta=np.clip(ext/np.maximum(.123,-.213*np.sin(.5*joint[:,:,2])),-.219,.219)
        result=action.reshape(self.n,4,3).copy()
        result[:,:,2]+=2.*delta
        result[:,:,1]-=delta
        result[:,:,0]+=.046*s[:,8,None]*self.left+.045*s[:,9,None]
        result[:,:,1]+=.079*s[:,10,None]*(1.-advancing)+.062*s[:,11,None]*advancing
        return np.clip(result.reshape(self.n,12),-1.6,1.6)

    def single_command(self,model,raw,cmd,previous,frame):
        x=raw[None,:33]
        self.scan.single(x,frame,self.patch)
        self.input(x,cmd[None],previous)
        if self.tick%5==0:
            self.set_target(model(self.features))
        self.tick+=1
        return self.command(cmd[None])[0]
