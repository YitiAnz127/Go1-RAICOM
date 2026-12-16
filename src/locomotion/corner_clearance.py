"""Keep the rear knees inside a surveyed turn, using measured joint motion."""
import math
import numpy as np
from foot_feedback import ORIGIN,OFFSET,IMU,THIGH


def envelope(raw,home,heading,sign):
    """Project each rear knee's centre and outward velocity onto a wall normal."""
    ux,uy,uz=-raw[6:9].astype(float)
    c=max(.5,math.hypot(uy,uz))
    sine,cosine=math.sin(heading),math.cos(heading)
    normal=sign*np.array([sine*c,(cosine*uz-sine*ux*uy)/c,(-cosine*uy-sine*ux*uz)/c])
    a,h,_=(raw[15:21].astype(float)+home[6:12]).reshape(2,3).T
    ad,hd,_=raw[27:33].reshape(2,3).T
    ca,sa,ch,sh=np.cos(a),np.sin(a),np.cos(h),np.sin(h)
    x=-THIGH*sh
    y=OFFSET[2:]*ca+THIGH*sa*ch
    z=OFFSET[2:]*sa-THIGH*ca*ch
    point=ORIGIN[2:]+np.column_stack((x,y,z))
    # The lower-leg origin is the knee. Its position is independent of knee flexion.
    ga=np.column_stack((np.zeros(2),-z,y))
    gh=np.column_stack((-THIGH*ch,x*sa,-x*ca))
    vel=raw[None,:3]+np.cross(raw[None,3:6],point-IMU)+ad[:,None]*ga+hd[:,None]*gh
    return point@normal,vel@normal,np.column_stack((ga@normal,gh@normal))


def retract(raw,home,action,heading,clearance,sign,lag,profile):
    """Shift only the two proximal targets that can reduce predicted intrusion."""
    margin,lead,gain=profile
    if not (0.<=margin<=.045 and 0.<=lead<=.09 and 0.<=gain<=2.5):
        raise ValueError("Invalid corner clearance calibration")
    k,v,jac=envelope(raw,home,heading,sign)
    closing=np.clip(v,0.,.55)
    need=k+.013+margin+(lead+lag*.02)*closing-clearance
    if not np.any(need>0.):return action,0.
    change=-gain*np.clip(need,0.,.048)[:,None]*jac/(.002+np.sum(jac**2,axis=1,keepdims=True))
    bounded=np.clip(change,-.144,.144)
    out=action.copy()
    out[6:].reshape(2,3)[:,:2]+=2.*bounded
    return np.clip(out,-2.,2.),float(np.abs(bounded).max())
