"""Compact inertial feedback on top of the rough-terrain gait.

The joint pairs change leg length with constant hip + half-knee angle.
Only measured motion, kinematic forward sweep, and the current command enter.
"""
import numpy as np

NAMES=('height','dip','recovery','fore','turn','pitch','roll','ankle','swing','lift',
       'stall','width','skid','brake','thrust','damping','bounce','head')
WIDTH=np.array([.010,.017,.014,.006,.005,.007,.007,.005,.014,.013,
                .011,.016,.012,.021,.035,.021,.008,.009],np.float32)
LO=np.array([-.012,-.015,-.026,-.016,-.018,-.011,-.011,-.010,-.02,-.025,
             -.014,-.047,-.04,-.06,-.08,-.05,-.015,-.017],np.float32)
HI=np.array([.036,.046,.042,.016,.018,.021,.021,.015,.035,.038,
             .033,.05,.046,.06,.088,.062,.023,.024],np.float32)


class Reflex:
    def __init__(self,pose,p):
        self.home=np.asarray(pose,np.float32).reshape(1,4,3)
        p=np.atleast_2d(np.asarray(p,np.float32))
        if p.shape[1]!=len(NAMES) or not np.isfinite(p).all() or (p<LO).any() or (p>HI).any():
            raise ValueError("Invalid gait adjustments")
        self.p=p.copy()
        self.mem=np.zeros((len(p),9),np.float32)
        self.fore=np.array([1,1,-1,-1],np.float32)
        self.side=np.array([-1,1,-1,1],np.float32)

    def clear(self,idx):
        self.mem[idx]=0.

    def apply(self,state,cmd,action):
        n=len(action)
        p=self.p
        m=self.mem
        if n!=len(m):raise ValueError("Unexpected batch size")
        gx,gy,gz=state[:,3:6].T
        x=state[:,0]+.00617*gy-.06659*gz
        y=state[:,1]-.00617*gx+.01592*gz
        z=state[:,2]-.01592*gy+.06659*gx
        up=-(state[:,6]*x+state[:,7]*y+state[:,8]*z)
        m[:,0]=.988*m[:,0]+.020*up
        m[:,1]+=.25*(x-m[:,1])
        m[:,2]+=.28*(up-m[:,2])
        m[:,3]+=.18*(y-m[:,3])
        m[:,4]+=.20*(state[:,6]-m[:,4])
        m[:,5]+=.20*(state[:,7]-m[:,5])
        pitch=state[:,6]+.052*gy
        roll=state[:,7]-.052*gx
        dip=np.clip((-m[:,0]-.14*m[:,2]-.024)/.089,0.,1.)
        inertia=np.maximum.reduce(((np.abs(pitch)-.045)/.12,(np.abs(roll)-.04)/.108,
                                  (-m[:,2]-.07)/.21,(np.abs(y)-.128)/.18))
        m[:,6]=np.maximum(.945*m[:,6],np.clip(inertia,0.,1.))
        m[:,7]=np.maximum(.899*m[:,7],np.clip((cmd[:,0]-m[:,1]-.073)/.268,0.,1.))
        m[:,8]+=np.clip(np.clip(cmd[:,0]/.36,0.,1.)-m[:,8],-.095,.128)
        risk=m[:,6]
        stall=m[:,7]
        active=m[:,8]
        pred=action.reshape(n,4,3)*.5+self.home
        q=state[:,9:21].reshape(n,4,3)+self.home
        def reach(a):
            return -.213*(np.sin(a[:,:,1])+np.sin(a[:,:,1]+a[:,:,2]))
        swing=np.clip((reach(pred)-reach(q)-.001)/.061,0.,1.)
        base=p[:,0]+dip*p[:,1]+risk*p[:,2]-p[:,16]*np.clip(m[:,2]*5.,-1.,1.)
        long=p[:,3]+p[:,5]*np.clip(pitch*7.,-1.5,1.5)+p[:,17]*np.clip((pitch-m[:,4])*9.,-1.5,1.5)
        cross=p[:,4]*np.clip(cmd[:,2]*1.6,-1.,1.)+p[:,6]*np.clip(roll*8.,-1.5,1.5)
        gain=p[:,8]+risk*p[:,9]+stall*p[:,10]
        length=base[:,None]+long[:,None]*self.fore+cross[:,None]*self.side
        length+=p[:,7,None]*np.clip(state[:,23:33:3]/6.,-1.,1.)
        length-=gain[:,None]*swing
        delta=np.clip(length/np.maximum(.131,-.213*np.sin(.5*q[:,:,2])),-.21,.21)
        out=action.reshape(n,4,3).copy()
        out[:,:,1]-=active[:,None]*delta
        out[:,:,2]+=2.*active[:,None]*delta
        out[:,:,0]+=(active*p[:,11])[:,None]*self.side
        out[:,:,0]+=(active*p[:,12]*np.clip((m[:,3]-cmd[:,1])*6.,-1.,1.))[:,None]
        out[:,:,1]+=(active*p[:,13]*np.clip(gy,-1.7,1.7))[:,None]
        out[:,:,1]+=(active*p[:,14]*stall)[:,None]*(1.-swing)
        out-=(p[:,15]*active)[:,None,None]*np.clip(state[:,21:33].reshape(n,4,3)/9.,-1.25,1.25)
        return np.clip(out.reshape(n,12),-1.6,1.6)
