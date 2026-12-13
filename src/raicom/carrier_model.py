"""Proposed light Cartesian gripper for the RAICOM Go1 simulation, not a hardware model.

Go1's 12 joint actuators, a bounded 3-slide/yaw wrist and three radial fingers
share one free-base plant with two unconstrained cargo solids. All axes are servo
controlled. Nothing teleports, welds or attaches a cargo body during an episode.
The support rail is an assumed enclosure with simplified collision geometry.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import numpy as np
import mujoco

from go1_motor import GUARDS, Adapt
from vendor.weeble.eval.sim import Policy
from inspection_env import POLICY,VENDOR
from go1_limits import hardware
from raicom_mission_grip import OBJECTS,APOTHEM,HEIGHT,NORMALS,vector

PLATFORM=.246
PAD=.008
OPEN=.064
TIP=np.array([0.,0.,.154])
ACTIVE=("rail_x","rail_y","rail_z","wrist","finger0","finger1","finger2")
LANDINGS={"source":(1.05,.47),"exchange":(2.60,.47),"one":(4.48,.47),"two":(4.48,-.47)}
START=(1.05,.47)
DROP=(2.51,.47)
REPLACE=(2.69,.47)
STOW=np.array([0.,.0,.040,0.,OPEN,OPEN,OPEN],float)
FOOT={"FR","FL","RR","RL"}


@dataclass(frozen=True)
class Draw:
    first:str
    second:str
    destination:int
    seed:int
    stress:bool=False


def xml(first,second,show=False):
    root=ET.parse(VENDOR/"assets/go1/walk.xml").getroot()
    world=root.find("worldbody")
    torso=world.find("body")
    asset=root.find("asset")
    for body in torso.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class")=="visual":
                if not show:body.remove(geom)
            else:geom.attrib.update(contype="2",conaffinity="0",condim="3")
    if not show:
        for mesh in asset.findall("mesh"):asset.remove(mesh)
    fl=root.find(".//geom[@name='floor']")
    fl.set("conaffinity","2")
    root.find("option").attrib.update(timestep=".002",iterations="12",cone="elliptic",
                                       impratio="1",integrator="Euler")
    actuator=root.find("actuator")
    # An explicit main-class body avoids inheriting the leg motor's low-level defaults.
    rail=ET.SubElement(torso,"body",name="bridge",pos="0 0 .102",childclass="main")
    ET.SubElement(rail,"geom",name="mount",type="box",size=".119 .059 .018",mass=".29",
                  rgba=".2 .2 .3 1",contype="2",conaffinity="0")
    def axis(parent,name,kind,direction,bounds,kp,kd,effort,pos="0 0 0",armature=.0):
        b=ET.SubElement(parent,"body",name=name,pos=pos)
        ET.SubElement(b,"joint",name=name,type=kind,axis=vector(direction),range=vector(bounds),
                      armature=str(armature),damping=".003")
        ET.SubElement(actuator,"position",name=name,joint=name,kp=str(kp),kv=str(kd),
                      ctrlrange=vector(bounds),forcerange=vector((-effort,effort)))
        return b
    carriage=axis(rail,"rail_x","slide",(1,0,0),(-.205,.205),2600,65,40,"0 0 .218")
    ET.SubElement(carriage,"geom",name="rail",type="box",size=".040 .235 .010",mass=".17",
                  rgba=".15 .4 .46 1",contype="2",conaffinity="0")
    boom=axis(carriage,"rail_y","slide",(0,1,0),(-.62,.62),2700,58,42)
    ET.SubElement(boom,"geom",name="boom",type="box",size=".022 .042 .014",mass=".11",
                  rgba=".11 .25 .31 1",contype="2",conaffinity="0")
    z=axis(boom,"rail_z","slide",(0,0,1),(-.257,.059),3600,57,36,"0 0 -.077")
    ET.SubElement(z,"geom",name="zslide",type="box",size=".018 .018 .013",mass=".082",
                  rgba=".15 .4 .46 1",contype="2",conaffinity="0")
    wrist=axis(z,"wrist","hinge",(0,0,1),(-2.4,2.4),4.2,.124,1.9,"0 0 -.010",.0011)
    ET.SubElement(wrist,"geom",name="hub",type="cylinder",size=".075 .008",mass=".097",
                  rgba=".15 .28 .28 1",contype="8",conaffinity="5",condim="3")
    for i,n in enumerate(NORMALS):
        digit=axis(wrist,"finger"+str(i),"slide",(*n,0),(.009,.079),2200,10.,9.,
                   "0 0 -.079",.005)
        ET.SubElement(digit,"geom",name=f"link{i}",type="capsule",fromto="0 0 .005 0 0 .071",
                      size=".0032",mass=".016",contype="8",conaffinity="5",condim="4",
                      rgba=".3 .3 .33 1",friction=".9 .003 .0001")
        ET.SubElement(digit,"geom",name=f"pad{i}",type="sphere",size=str(PAD),mass=".012",
                      contype="8",conaffinity="5",priority="2",condim="6",friction="1.35 .006 .0008",
                      solref=".006 1",solimp=".99 .999 .001",rgba=".2 .2 .18 1")
    # The neutral pad offset is 0.102+0.218-0.077-0.010-0.079 = 0.154 m.
    for k,loc in LANDINGS.items():
        width=.184 if k=="exchange" else .108
        ET.SubElement(world,"geom",name=k,type="box",pos=vector([*loc,PLATFORM/2]),
                      size=vector([width,.105,PLATFORM/2]),contype="1",conaffinity="14",priority="1",
                      group="4",condim="6",friction="1.05 .005 .0006",solref=".006 1",solimp=".985 .999 .001",
                      rgba=".27 .39 .48 1")
    pyramid=np.vstack([np.column_stack([-2*APOTHEM*NORMALS,np.zeros(3)]),[0,0,HEIGHT]])
    ET.SubElement(asset,"mesh",name="tetra",vertex=vector(pyramid.ravel()))
    forms=dict(pyramid=dict(type="mesh",mesh="tetra"),sphere=dict(type="sphere",size=".025"),
               cylinder=dict(type="cylinder",size=".025 .025"),box=dict(type="box",size=".024 .024 .025"))
    for i,(kind,xy) in enumerate(((first,START),(second,REPLACE))):
        support=0. if kind=="pyramid" else .025
        b=ET.SubElement(world,"body",name=f"part{i}",pos=vector([*xy,PLATFORM+support+.0003]))
        ET.SubElement(b,"freejoint")
        ET.SubElement(b,"geom",name=f"cargo{i}",mass=".042",group="4",contype="4",conaffinity="15",
                      condim="6",friction="1. .005 .0005",solref=".008 1",
                      rgba=".92 .55 .10 1" if i==0 else ".69 .33 .06 1",**forms[kind])
    return root


@lru_cache(maxsize=12)
def build(first,second):
    model=mujoco.MjModel.from_xml_string(ET.tostring(xml(first,second),encoding="unicode"))
    if [model.actuator(i+12).name for i in range(7)]!=list(ACTIVE):raise ValueError("Arm order")
    assert model.nq==19+7+14 and model.nu==19
    return model


@lru_cache(maxsize=1)
def policy():
    return Policy.load(POLICY)


class Carrier:
    """Coupled dynamics with an unprivileged 48-dimensional leg policy observation."""
    def __init__(self,draw,hook=None):
        import copy
        self.draw=draw
        self.model=m=copy.copy(build(draw.first,draw.second))
        self.policy=base=policy()
        self.spec=base.spec
        self.default_pose=np.array(base.spec["default_pose"],np.float32)
        self.rng=rng=np.random.default_rng(draw.seed)
        self.hook=hook
        self.trunk=m.body("trunk").id
        self.ground=m.geom("floor").id
        self.feet={m.geom(n).id for n in FOOT}
        self.pads={m.geom(f"pad{i}").id for i in range(3)}
        self.boxes={m.geom(k).id for k in LANDINGS}
        self.cargo=[m.geom(f"cargo{i}").id for i in range(2)]
        self.leg_geoms={i for i in range(m.ngeom) if m.geom_contype[i]==2}
        self.tool_geoms={i for i in range(m.ngeom) if m.geom_contype[i]==8}
        for k,v in self.spec["model_parameters"]["arrays"].items():
            getattr(m,k)[:len(v)]=v
        self.limit=np.asarray(hardware()["training_command_limits_rad"])
        self.max_rate=np.asarray(hardware()["velocity_limits_rad_s"])
        self.effort=np.asarray(hardware()["effort_limits_nm"])
        self.dt=.02
        for i in range(2):
            body=m.body(f"part{i}")
            mass=rng.uniform(.027,.072) if draw.stress else rng.uniform(.034,.052)
            body.inertia[:]*=mass/body.mass[0]
            body.mass[:]=mass
        self.pad_mu=float(rng.uniform(.78,1.42) if draw.stress else rng.uniform(1.22,1.54))
        for i in self.pads:m.geom_friction[i,0]=self.pad_mu
        m.geom_friction[self.ground,0]=rng.uniform(.46,1.) if draw.stress else rng.uniform(.62,.95)
        self.data=d=mujoco.MjData(m)
        mujoco.mj_setConst(m,d)
        d.qpos[:19]=np.asarray(self.spec["default_qpos"])
        d.qpos[2]=.30
        d.qpos[1]=rng.uniform(-.035,.035)
        yaw=float(rng.uniform(-.07,.07))
        d.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
        self.scatter=[]
        for i in (0,1):
            a=26+7*i
            assert m.jnt_qposadr[m.body(f"part{i}").jntadr[0]]==a
            jitter=.019 if draw.stress else .009
            d.qpos[a:a+2]+=rng.uniform(-jitter,jitter,2)
            objyaw=rng.uniform(-math.pi,math.pi)
            d.qpos[a+3:a+7]=[math.cos(objyaw/2),0,0,math.sin(objyaw/2)]
            self.scatter.append([*d.qpos[a:a+2],objyaw])
        d.ctrl[:12]=self.default_pose
        d.qpos[19:26]=STOW
        d.ctrl[12:]=STOW
        self.arm=STOW.copy()
        self.last_action=np.zeros(12,np.float32)
        self.obs_action=self.last_action.copy()
        self.worst_q=self.speed_ticks=self.angle_ticks=self.torque_ticks=0
        self.peak_speed=self.peak_effort=self.peak_tilt=0.
        self.rail_contacts=self.arm_contacts=self.leg_table=self.trunk_hits=0
        self.arm_limit_ticks=self.arm_saturation_ticks=0
        self.fallen=False
        self.max_arm_excursion=0.
        self.closest=np.full(2,np.inf)
        self.pad_counts=np.zeros(2,int)
        self.traces=[]
        self.phase="initial"
        self.ticks=0
        self.pitch_error=0.
        self.front_axis=m.sensor("gyro").adr[0]
        self.velocity_axis=m.sensor("local_linvel").adr[0]
        mujoco.mj_forward(m,d)
        for _ in range(22):self.step((0.,0.,0.),self.policy.action(self.observe((0.,0.,0.))))
        self.motor=Adapt(self,"prior")

    @property
    def R(self):
        return self.data.xmat[self.trunk].reshape(3,3)

    @property
    def yaw(self):
        return math.atan2(self.R[1,0],self.R[0,0])

    def observe(self,goal):
        d=self.data
        a=self.front_axis
        b=self.velocity_axis
        return np.concatenate((d.sensordata[b:b+3],d.sensordata[a:a+3],-self.R[2],
            d.qpos[7:19]-self.default_pose,d.qvel[6:18],self.obs_action,goal)).astype(np.float32)

    def step(self,cmd,action):
        d,m=self.data,self.model
        desired=np.clip(self.default_pose+.5*np.asarray(action),*self.limit.T)
        d.ctrl[12:]=np.clip(self.arm,*m.actuator_ctrlrange[12:].T)
        brake=GUARDS
        soft=self.max_rate*brake["fraction"]
        lo,hi=self.limit.T
        for _ in range(10):
            q=d.qpos[7:19]; v=d.qvel[6:18]
            ahead=q+brake["lead"]*v
            torque=brake["brake"]*(v-np.clip(v,-soft,soft))/m.actuator_gainprm[:12,0]
            correction=brake["spring"]*(ahead-np.clip(ahead,lo+brake["margin"],hi-brake["margin"]))
            d.ctrl[:12]=np.clip(desired-torque-correction,lo,hi)
            mujoco.mj_step(m,d)
            ratio=np.max(np.abs(d.qvel[6:18])/self.max_rate)
            effort=np.max(np.abs(d.actuator_force[:12])/self.effort)
            self.speed_ticks+=int(ratio>1.00001)
            self.torque_ticks+=int(effort>1.00001)
            self.peak_speed=max(self.peak_speed,float(ratio))
            self.peak_effort=max(self.peak_effort,float(effort))
            self.angle_ticks+=int(np.any((q<lo)|(q>hi)))
            arm=d.qpos[19:26]
            bounds=m.actuator_ctrlrange[12:]
            excursion=max(float(np.max(bounds[:,0]-arm)),float(np.max(arm-bounds[:,1])),0.)
            self.max_arm_excursion=max(self.max_arm_excursion,excursion)
            self.arm_limit_ticks+=int(excursion>.0005)
            self.arm_saturation_ticks+=int(np.any(np.abs(d.actuator_force[12:])>=m.actuator_forcerange[12:,1]-.0001))
            for ct in d.contact:
                if ct.efc_address<0:continue
                x,y=int(ct.geom1),int(ct.geom2)
                if y in self.boxes or y==self.ground:x,y=y,x
                if x in self.boxes:
                    self.leg_table+=int(y in self.leg_geoms)
                    self.arm_contacts+=int(y in self.tool_geoms)
                if x==self.ground and y in self.leg_geoms and y not in self.feet:
                    self.trunk_hits+=int(m.geom_bodyid[y]==self.trunk)
            if d.qpos[2]<.15 or self.R[2,2]<.65 or self.trunk_hits:
                self.fallen=True
        self.obs_action=self.last_action.copy()
        self.last_action=np.asarray(action,np.float32).copy()
        self.peak_tilt=max(self.peak_tilt,float(np.degrees(np.arccos(np.clip(self.R[2,2],-1,1)))))
        if np.any(d.warning.number) or not np.isfinite(d.qvel).all():raise FloatingPointError(self.draw)
        self.ticks+=1
        if self.hook:self.hook(self)

    def command(self,target=(0.,0.,0.)):
        self.motor.apply(target)

    def touching(self,i,geoms):
        which=self.cargo[i]
        hits=set()
        for c in self.data.contact:
            if c.efc_address<0:continue
            a,b=int(c.geom1),int(c.geom2)
            if b==which:a,b=b,a
            if a==which and b in geoms:hits.add(b)
        return len(hits)

    def supported(self,i,station):
        return bool(self.touching(i,{self.model.geom(station).id}) and
               np.linalg.norm(self.data.qvel[25+6*i:28+6*i])<.015 and not self.touching(i,self.pads))

    def summary(self):
        return dict(elapsed=self.data.time,fallen=self.fallen,peak_tilt=self.peak_tilt,
            speed_ticks=self.speed_ticks,angle_ticks=self.angle_ticks,torque_ticks=self.torque_ticks,
            speed_ratio=self.peak_speed,effort_ratio=self.peak_effort,arm_limit_ticks=self.arm_limit_ticks,
            excess=self.max_arm_excursion,arm_saturations=self.arm_saturation_ticks,body_hits=self.trunk_hits,
            table_hits=self.leg_table,tool_hits=self.arm_contacts,friction=self.pad_mu,
            arm_mass=float(sum(self.model.body(k).mass[0] for k in ("bridge",*ACTIVE))))
