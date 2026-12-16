"""Local view of the ground from depth, IMU and estimated base velocity.

Only the bottom five rows of the 12 x 24 proxy are used. Retaining the most
recent near row from older frames fills the blind spot below the camera.
All coordinates are relative to the trunk, with X along its level heading.
There is no lookup of the height field or global pose.
"""
import numpy as np

CROP = (slice(7,12), slice(5,19))
H,W = 5,14
BANDS = 9
DIM = 2*BANDS*3
KEEP = 23
LENGTH = (H+KEEP)*W


class DepthTrace:
    def __init__(self,n=1):
        from field_fit import RAYS, OFFSET
        self.rays=RAYS[CROP].reshape(-1,3).astype(np.float32)
        self.offset=OFFSET.astype(np.float32)
        self.n=n
        self.x=np.zeros((n,LENGTH),np.float32)
        self.y=np.zeros_like(self.x)
        self.z=np.zeros_like(self.x)
        self.valid=np.zeros((n,LENGTH),bool)
        self.clock=np.zeros(n,int)
        self.last=-np.inf
        self.range=np.arange(n)[:,None]*(2*BANDS)

    def reset(self,idx):
        self.valid[idx]=False
        self.clock[idx]=0
        self.last=-np.inf

    def expose(self,idx,depth,ux,uy,uz,norm):
        # The tail contains just the closest row of each preceding exposure.
        dest=slice(H*W,None)
        src=slice((H-1)*W,-W)
        for field in (self.x,self.y,self.z,self.valid):
            field[idx,dest]=field[idx,src]
        d=depth.reshape(len(idx),H*W)
        valid=(d>=.20)&(d<=1.75)&np.isfinite(d)
        xyz=self.offset+self.rays*np.where(valid,d,0.)[:,:,None]
        x,y,z=xyz.transpose(2,0,1)
        u=ux[idx];v=uy[idx];w=uz[idx];c=norm[idx]
        up=u*x+v*y+w*z
        near=slice(H*W)
        self.x[idx,near]=(x-u*up)/c
        self.y[idx,near]=(w*y-v*z)/c
        self.z[idx,near]=up
        self.valid[idx,near]=valid&(up>-.67)&(up<-.045)
        self.clock[idx]=0

    def integrate(self,state,idx,depth,out):
        # A 50 Hz body velocity update also works between camera exposures.
        x,y,z=self.x,self.y,self.z
        u=-state[:,6:9]
        u=u/np.maximum(.5,np.linalg.norm(u,axis=1,keepdims=True))
        ux,uy,uz=(u[:,i:i+1] for i in range(3))
        norm=np.maximum(.5,np.hypot(uy,uz))
        gx,gy,gz=(state[:,i:i+1] for i in range(3,6))
        vx=state[:,0:1]+.00617*gy-.06659*gz
        vy=state[:,1:2]-.00617*gx+.01592*gz
        vz=state[:,2:3]-.01592*gy+.06659*gx
        up=ux*vx+uy*vy+uz*vz
        x-=.02*(vx-ux*up)/norm
        y-=.02*(uz*vy-uy*vz)/norm
        z-=.02*up
        theta=.02*(uy*gy+uz*gz)/(norm*norm)
        c,s=np.cos(theta),np.sin(theta)
        rotated=c*x+s*y
        y[:]=c*y-s*x
        x[:]=rotated
        self.clock+=1
        if len(idx):
            self.expose(idx,depth,ux,uy,uz,norm)
        stale=self.clock>7
        if stale.any(): self.valid[stale]=False
        if out is None:return
        # Linear splat into forward stations centred on the two foot tracks.
        f=(x+.24)*(1./.14)
        keep=self.valid&(f>-1.)&(f<BANDS)&(np.abs(y)<.28)
        row,col=np.nonzero(keep)
        pos=f[row,col]
        lateral=y[row,col]
        cells=self.range[row,0]+BANDS*(lateral>0.)
        low=np.floor(pos).astype(np.int32)
        side=1.-np.abs(np.abs(lateral)-.14)/.14
        mix=pos-low
        target=np.concatenate((cells+low,cells+low+1))
        height=np.clip(z[row,col]+.29,-.22,.22)
        height=np.concatenate((height,height))
        weights=np.concatenate((side*(1.-mix)*(low>=0),side*mix*(low+1<BANDS)))
        count=2*self.n*BANDS
        target=np.clip(target,0,count-1)
        def reduce(values):
            return np.bincount(target,values,minlength=count)
        support=reduce(weights)
        inv=1./np.maximum(1.e-6,support)
        level=reduce(weights*height)*inv
        rough=np.sqrt(np.maximum(0.,reduce(weights*height*height)*inv-level**2))
        conf=np.minimum(1.,support*.42)
        view=out.reshape(self.n,3,2*BANDS)
        view[:,0]=(level*conf*21.).reshape(self.n,-1)
        view[:,1]=(rough*conf*38.).reshape(self.n,-1)
        view[:,2]=np.minimum(1.,support*.12).reshape(self.n,-1)
        np.clip(out,-4.,4.,out=out)

    def single(self,raw,frame,out):
        idx=()
        depth=None
        if frame is not None:
            now=float(frame["t"])
            stamp=float(frame.get("depth_source_t",now))
            if self.last<stamp and 0.<=now-stamp<=.12:
                self.last=stamp
                idx=np.array([0])
                depth=np.where(frame["valid"][CROP],frame["depth"][CROP],0.).astype(np.float32)
        self.integrate(raw,idx,depth,out)
