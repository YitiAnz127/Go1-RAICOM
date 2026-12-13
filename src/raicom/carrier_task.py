"""A continuous MuJoCo Go1 pick, transport, exchange and delivery segment.

Simulation assumptions: top-down rectified depth at a surveyed station estimate,
local tabletop marker pose continuously available and bounded by the sensor model,
small horizontal Cartesian gantry; the route is straight and has no stairs.
"""
from dataclasses import dataclass,asdict
from collections import Counter
from pathlib import Path
import math
import numpy as np
import mujoco
from carrier_model import Carrier,Draw,PLATFORM,START,DROP,REPLACE,LANDINGS,TIP,OPEN,PAD,STOW,HEIGHT,APOTHEM,OBJECTS
from outdoor_fit import save


@dataclass(frozen=True)
class Design:
    closing:float=.00145
    cube:float=.0013
    cone:float=.0032
    touch:float=.012
    pinch_z:float=.021
    walk:float=.23
    transport_z:float=.03
    compensation:float=.00165
    control:str="tracked"
    anchor:float=0.
    quiet:bool=False
    realign:bool=False
    shelf:bool=False
    shelf_clearance:float=.001
    hold_force:float=0.


def spin(angle,period=math.tau):
    return (angle+period/2)%period-period/2


def depth_estimate(s,station,rng,stress,visualise=False):
    # Emulate a single rectified overhead view. The sensor sees surfaces by ray
    # intersection, not the cargo pose, geometry identifier or class.
    half=.064
    y,x=np.mgrid[-half:half:54j,-half:half:54j]
    xy=np.stack((x,y),axis=-1)
    center=np.r_[np.array(station),PLATFORM+.26]
    axis=np.concatenate((xy,np.full((54,54,1),-.26)),axis=2).reshape(-1,3)
    axis/=np.linalg.norm(axis,axis=1,keepdims=True)
    depth=np.empty(len(axis))
    mask=np.array([0,0,0,0,1,0],np.uint8)
    hits=np.empty(1,np.int32)
    for i,r in enumerate(axis):
        depth[i]=mujoco.mj_ray(s.model,s.data,center,r,mask,1,-1,hits)
    depth+=rng.normal(0,.0016 if stress else .00065,len(axis))
    hits=axis*depth[:,None]+np.array([0.,0.,.26])
    obj=(depth>.1)&(depth<.4)&(hits[:,2]>.006)&(rng.random(len(depth))>(.055 if stress else .018))
    if obj.sum()<35:raise Reject("no_depth_cluster")
    # Orthographic footprint from the highest return per horizontal cell.
    points=hits[obj]
    p=points[:,0]+1j*points[:,1]
    p0=complex(np.median(points[:,0]),np.median(points[:,1]))
    central=np.abs(p-p0)<.049
    p=p[central]
    pts=points[central]
    height=np.quantile(pts[:,2],.995)
    planar=np.mean(np.abs(pts[:,2]-height)<(.0080 if stress else .0045))
    top=pts[:,2]>.045
    # Sphere and cylinder share radial control, but keep four-way accuracy auditable.
    if planar<.55:
        sharp=np.mean(top)<.12
        name="pyramid" if sharp else "sphere"
        if sharp:
            core=pts[:,2]>.028
            p0=.55*p[core].mean()+.45*p.mean() if core.any() else p.mean()
            m=np.mean((p-p0)**3)
            yaw=np.angle(-m)/3.
        else:
            p0=p.mean()
            yaw=0.
    else:
        p=p[top]
        if len(p)<20:raise Reject("too_few_top_samples")
        p0=p.mean()
        moment=np.mean((p-p0)**4)/(np.mean(abs(p-p0)**4)+1.e-12)
        name="box" if abs(moment)>.19 else "cylinder"
        yaw=np.angle(-moment)/4 if name=="box" else 0.
    offset=np.array([p0.real,p0.imag])
    if not np.isfinite(offset).all() or np.linalg.norm(offset)>.056:raise Reject("invalid_depth")
    return dict(kind=name,yaw=float(yaw),xy=(station+offset).tolist(),height=float(height),
                flat=float(planar),area=int(obj.sum()),peak=float(top.mean()))


class Reject(Exception):
    pass


class Run:
    def __init__(self,draw,profile=Design(),hook=None):
        self.s=s=Carrier(draw,hook)
        self.c=draw
        self.p=profile
        self.rng=np.random.default_rng(draw.seed+1329)
        self.status=[]
        self.events=[]
        self.measurements=[]
        self.stations=[]
        self.carrying=None
        self.held_ticks=self.lost_ticks=0
        self.max_reach=0.
        self.min_height=10.
        self.goal_error=0.
        self.track_points=[]
        self.station_bias=self.rng.normal(0.,.00145 if draw.stress else .00055,3)
        self.station_bias[2]*=.46
        self.xy_bias=self.rng.uniform(-.007,.007,size=2)
        self.yaw_bias=self.rng.uniform(-.014,.014)
        self.sweep_radius=0.
        self.hold_profile=None
        self.shelf_ticks=0
        self.unsupported=0

    def event(self,name):
        self.s.phase=name
        self.events.append((name,round(self.s.data.time,3)))

    def step(self,cmd=(0.,0.,0.)):
        s=self.s
        if self.hold_profile is not None:
            measured=-s.data.actuator_force[-3:]
            self.hold_profile+=np.clip((measured-self.p.hold_force)*.000032,-.00011,.00008)
            self.hold_profile[:]=np.clip(self.hold_profile,.014,.027)
            s.arm[-3:]=self.hold_profile
        if self.p.quiet and not np.any(cmd):
            s.step(cmd,s.policy.action(s.observe(cmd)))
        else:
            s.command(cmd)
        if s.fallen:raise Reject("fall")
        if s.leg_table:raise Reject("chassis_platform_contact")
        if self.carrying is not None:
            # Instrumentation only; dynamic failures are scored, never repaired by reset.
            self.held_ticks+=1
            count=s.touching(self.carrying,s.pads)
            supported=s.touching(self.carrying,{s.model.geom("mount").id})>0
            self.shelf_ticks+=int(supported)
            self.unsupported+=int(count<2 and not supported)
            self.lost_ticks+=int(count<2)
            h=float(s.data.body(f"part{self.carrying}").xpos[2]-PLATFORM)
            self.min_height=min(self.min_height,h)
            if h<.048:raise Reject("cargo_drop")
        if s.ticks%10==0:
            self.track_points.append([round(float(v),5) for v in (s.data.time,*s.data.qpos[:3],s.yaw)])

    def arrive(self,x):
        self.event("drive")
        s=self.s
        for _ in range(1100):
            rel=np.array([x+self.p.anchor,0.])-s.data.qpos[:2]+self.xy_bias
            yaw=s.yaw+self.yaw_bias
            c,b=math.cos(yaw),math.sin(yaw)
            err=np.array([c*rel[0]+b*rel[1],-b*rel[0]+c*rel[1]])
            if -.071<rel[0]<.055 and abs(rel[1])<.069 and abs(yaw)<.145:
                break
            speed=self.p.walk if rel[0]>.19 else max(.104,rel[0]*1.38)
            if rel[0]<.025:speed=-.104 if rel[0]<-.071 else 0.
            self.step([speed,np.clip(err[1]*2.15,-.14,.14),np.clip(-yaw*2.7,-.4,.4)])
        else:raise Reject("station_timeout")
        self.event("stand")
        for _ in range(38):self.step()
        self.stations.append(dict(x=x,trunk=s.data.qpos[:3].tolist(),angle=s.yaw,
                             speed=float(np.linalg.norm(s.data.qvel[:2]))))
        if np.linalg.norm(s.data.qvel[:2])>.105:raise Reject("unsettled_chassis")
        if abs(x-s.data.qpos[0])>.125:raise Reject("alignment")

    def place(self,xy,z,yaw,radii):
        s=self.s
        # A continuously observed table coordinate expressed in the moving trunk frame.
        point=np.array([xy[0],xy[1],PLATFORM+z])+self.station_bias
        delta=s.R.T@(point-s.data.qpos[:3])-TIP
        delta[2]+=self.p.compensation
        az=s.arm[3]+spin(yaw-s.yaw-s.arm[3],2*math.pi/3.)
        return np.r_[delta,az,radii]

    def move(self,target,seconds):
        s=self.s
        initial=s.arm.copy()
        steps=int(round(seconds/.02))
        fixed=target() if callable(target) else target
        for j in range(1,steps+1):
            final=target() if callable(target) and self.p.control=="tracked" else fixed
            if np.any(final<s.model.actuator_ctrlrange[12:,0]) or np.any(final>s.model.actuator_ctrlrange[12:,1]):
                raise Reject("target_unreachable")
            self.max_reach=max(self.max_reach,abs(final[1]))
            u=j/steps
            s.arm=initial+u*u*(3.-2.*u)*(final-initial)
            self.step()

    def grab(self,i,where):
        self.event("scan")
        s=self.s
        estimate=depth_estimate(s,np.asarray(where),self.rng,self.c.stress)
        name=estimate["kind"]
        pos=np.asarray(estimate["xy"])
        # Only the following diagnostics read ground truth at capture.
        truth=s.data.body(f"part{i}").xpos[:2]
        estimate["centre_error_m"]=float(np.linalg.norm(truth-pos))
        estimate["actual"]=(self.c.first,self.c.second)[i]
        self.measurements.append(estimate)
        yaw=estimate["yaw"]
        z=self.p.pinch_z
        closed=np.full(3,.025+PAD-self.p.closing)
        if name=="box":
            closed=np.array([.024+PAD,(.024+PAD)/np.sin(np.pi/3),(.024+PAD)/np.sin(np.pi/3)])-self.p.cube
        if name=="pyramid":
            z=self.p.touch
            k=APOTHEM/HEIGHT
            closed=np.full(3,APOTHEM-z*k+PAD*np.sqrt(1.+k*k)-self.p.cone)
        wide=np.full(3,OPEN)
        command=lambda height,r:lambda:self.place(pos,height,yaw,r)
        self.event("align_wrist")
        self.move(command(.156,wide),1.06)
        self.event("lower")
        self.move(command(z,wide),.66)
        self.event("pinch")
        self.move(command(z,closed),.48)
        self.move(command(z,closed),.16)
        estimate["pads"]=s.touching(i,s.pads)
        self.event("lift")
        self.move(command(z+.124,closed),.70)
        lift=float(s.data.body(f"part{i}").xpos[2]-PLATFORM)
        estimate["lift"]=lift
        if lift<.088 or s.touching(i,s.pads)<2:raise Reject("no_lift")
        self.carrying=i
        self.event("stow")
        stored=np.r_[.0,.0,self.p.transport_z,s.arm[3],closed]
        if name=="pyramid" and self.p.hold_force:
            self.hold_profile=closed.copy()
        self.move(stored,1.12)
        if name=="pyramid" and self.p.shelf:
            self.event("shelf")
            stored[2]=.120+z+self.p.shelf_clearance-TIP[2]+self.p.compensation
            self.move(stored,.42)
        return closed,z

    def release(self,i,place,name,closed,z):
        s=self.s
        self.event("position")
        xy=np.asarray(place)
        yaw=s.arm[3]+s.yaw
        if s.arm[2]<self.p.transport_z-.001:
            clear=s.arm.copy()
            clear[2]=self.p.transport_z
            self.move(clear,.5)
        self.move(lambda:self.place(xy,z+.13,yaw,closed),1.08)
        self.carrying=None
        closed=s.arm[-3:].copy()
        self.hold_profile=None
        if s.touching(i,s.pads)<2:raise Reject("grip_lost")
        self.event("lower_cargo")
        self.move(lambda:self.place(xy,z+.003,yaw,closed),.64)
        self.event("release")
        wide=np.full(3,OPEN)
        self.move(lambda:self.place(xy,z+.003,yaw,wide),.40)
        self.move(lambda:self.place(xy,.15,yaw,wide),.64)
        self.move(STOW,.98)
        if not s.supported(i,name):raise Reject("unstable_release")
        q=s.data.body(f"part{i}").xpos.copy()
        for _ in range(22):self.step()
        if not s.supported(i,name) or np.linalg.norm(s.data.body(f"part{i}").xpos-q)>.005:
            raise Reject("roll_off")

    def run(self):
        failure=None
        stage=0
        try:
            s=self.s
            if not(s.supported(0,"source") and s.supported(1,"exchange")):raise Reject("initial")
            self.arrive(START[0])
            cl,z=self.grab(0,START)
            stage=1
            self.arrive(LANDINGS["exchange"][0])
            self.release(0,DROP,"exchange",cl,z)
            stage=2
            if self.p.realign:
                self.arrive(REPLACE[0]-.038)
            cl,z=self.grab(1,REPLACE)
            stage=3
            name=("one","two")[self.c.destination-1]
            self.arrive(LANDINGS[name][0])
            self.release(1,LANDINGS[name],name,cl,z)
            if not s.supported(0,"exchange"):raise Reject("exchange_roll")
            stage=4
        except Reject as ex:
            failure=str(ex)
        flags=s.summary()
        strict=stage==4 and not any(flags[k] for k in ("fallen","speed_ticks","angle_ticks",
                       "torque_ticks","arm_limit_ticks","table_hits","tool_hits"))
        return dict(draw=asdict(self.c),stage=stage,success=stage==4,strict=strict,
                    failure=failure,phase=s.phase,events=self.events,stations=self.stations,
                    estimates=self.measurements,held_ticks=self.held_ticks,lost_ticks=self.lost_ticks,
                    shelf_ticks=self.shelf_ticks,unsupported=self.unsupported,
                    min_lift=self.min_height if self.held_ticks else None,reach=self.max_reach,
                    trace=self.track_points,**flags)
