"""Go1 movement circuit in one 12-motor MuJoCo world, with no manipulation.

Layout approximates the 5 x 4 m course in the supplied competition rules.
A surveyed route and a simulated pose service with registration errors are
assumed. This is a locomotion test. No official score or visual autonomy.
"""
from dataclasses import asdict,dataclass
from pathlib import Path
import json
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from src import ROOT
from src.resources import settings
from course_rules import all_feet_inside
from course_scene import add_box,stair_layout,CourseTrial,SceneGeometry,FOOT_RADIUS
from inspection_env import VENDOR,POLICY
from vendor.weeble.eval.sim import Policy
from go1_motor import Adapt
from joint_data import JointCase
from jump_adapt import Jump,strategy
from stair_walk import StairWalk,PACK

PI=math.pi
ORIGIN=np.array([2.80,3.48])
DOCK=np.array([4.70,.405])
HALF=np.array([.25,.35])
BARS=((4.70,1.27),(3.46,.405))
WALLS=((4.10,3.99,.9,.01),(4.99,3.29,.01,.70),
       (4.40,3.00,.01,.40),(3.80,3.59,.01,.41),
       (3.20,3.0,.01,.40),(3.80,2.61,.61,.01))
GATES=((4.70,2.60),(4.10,3.29),(3.8,2.92),(3.50,3.29),(3.18,3.68))
MARKERS=((2.74,1.70),(.605,3.91),(.927,1.093),(2.21,.765),(2.21,.09))
# Survey coordinates. The physics frame is rotated by pi with the stair
# centre at (1.05, 0); no kinematic transforms are applied during a run.
TURN=((4.26,3.686,PI),(4.10,3.561,-PI/2),(4.10,3.064,-PI/2),
      (3.984,2.918,-PI/2),(3.938,2.927,PI),(3.65,2.92,PI),
      (3.50,3.07,PI/2),(3.50,3.59,PI/2),(3.347,3.692,PI/2),
      (3.303,3.675,PI),(2.688,3.67,PI))
PATHS=(
    ((1.55,2.23,-PI/2),(1.55,1.68,-PI/2),(1.73,1.23,-.78),(2.10,1.035,-.15),
     (2.715,1.035,.0),(3.115,1.18,.74),(3.335,1.495,1.28),(3.39,1.70,PI/2)),
    ((3.255,2.01,2.03),(3.046,2.27,2.74),(2.73,2.35,PI),(1.61,2.36,PI),
     (.955,2.355,PI),(.90,2.54,PI/2),(.90,3.42,PI/2),(.778,3.535,PI),(.605,3.535,PI)),
    ((.305,3.48,PI),(.256,3.295,-PI/2),(.256,1.28,-PI/2),(.295,.91,-1.27),(.468,.634,-PI/4)),
    ((.793,.445,-.32),(1.12,.405,0.),(1.965,.412,0.),(2.21,.405,0.)))


def wrap(a):
    return math.remainder(a,2*PI)


@dataclass(frozen=True)
class Route:
    seed:int
    stress:bool
    stair:dict
    bar:float

    @property
    def case(self):return "circuit"
    @property
    def goal(self):return tuple(ORIGIN-DOCK)

    def install(self,root):
        world=root.find("worldbody")
        entry=JointCase.from_json(self.stair["case"])
        layout=stair_layout(world,entry.trial.level,entry.trial.side,entry.geometry)
        for i,(x,y,w,h) in enumerate(WALLS):
            add_box(world,f"baffle_wall_{i}",(*list(ORIGIN-(x,y)),.19),(w,h,.19),".38 .54 .60 1")
        for i,(x,y) in enumerate(BARS):
            half=(.25,.019) if i==0 else (.019,.35)
            add_box(world,f"bar_{i}",(*list(ORIGIN-(x,y)),self.bar/2),(*half,self.bar/2),".94 .32 .08 1")
        for i,xy in enumerate(MARKERS):
            add_box(world,f"baffle_station_{i}",(*list(ORIGIN-xy),.135),(.09,.07,.135),".17 .33 .40 1")
        return layout

    def build(self,*_):
        root=ET.parse(VENDOR/"assets/go1/walk.xml").getroot()
        world=root.find("worldbody")
        for b in world.find("body").iter("body"):
            for g in b.findall("geom"):
                if g.get("class")=="visual":b.remove(g)
                else:g.attrib.update(contype="2",conaffinity="0",condim="3")
        # A conservative head envelope, with no added mass or arm actuators.
        g=add_box(world.find("body"),"head_envelope",(.215,0,.055),(.08,.093,.055),".2 .2 .25 1")
        g.attrib.update(contype="2",conaffinity="0",mass="0")
        asset=root.find("asset")
        for mesh in asset.findall("mesh"):asset.remove(mesh)
        for tex in root.findall(".//texture"):tex.attrib.update(width="8",height="8")
        root.find(".//geom[@name='floor']").set("conaffinity","2")
        layout=self.install(root)
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
        return model,layout


def generate(seed,stress=False):
    r=np.random.default_rng([seed,12588])
    h=r.uniform(.046,.066) if not stress else r.uniform(.062,.092)
    level=int(r.integers(0 if not stress else 3,6))
    height=(.048,.056,.064,.073,.082,.090)[level]
    g=SceneGeometry(height,float(r.uniform(.491,.518)),float(r.uniform(.108,.131)),True)
    t=CourseTrial("stairs",level,1,float(r.uniform(.47,.72) if stress else r.uniform(.71,1.02)),
                  float(r.uniform(.35,1.2) if stress else r.uniform(0.,.38)),0.,0.)
    case=JointCase(f"circuit-{seed}",2,t,g,height_bias=float(r.uniform(-.006,.006)),height_noise=.005)
    bias=r.uniform(-1.,1.,3)*([.013,.013,.004] if stress else [.006,.006,.002])
    return Route(seed,stress,dict(case=case.to_json(),delay=int(r.integers(2)),bias=bias.tolist()),float(h))


class Halt(Exception):pass


class Circuit:
    def __init__(self,route,stair_cfg,jump_cfg,*,capture=None,seconds=150.,debug=False,driver=None):
        self.driver=driver or {}
        self.route=route
        self.stair=StairWalk(route.stair,stair_cfg,scene_factory=route.build)
        self.s=s=self.stair.sim
        self.flat=Policy.load(POLICY)
        self.rough=s.policy
        self.jump_plan=strategy(jump_cfg)
        self.rng=r=np.random.default_rng([route.seed,12149])
        q=np.array(self.flat.spec["default_qpos"])
        q[:2]=ORIGIN-DOCK+[r.uniform(-.036,.036),0.]
        a=-PI/2+r.uniform(-.07,.07)
        q[3:7]=[math.cos(a/2),0.,0.,math.sin(a/2)]
        s.reset(qpos=q)
        s.start_limit_audit()
        s.air_ticks=0
        s.policy=self.flat
        self.motor=Adapt(s,"prior")
        self.walk_actor=None
        self.feedback_active=False
        self.clearance_ticks=0
        self.clearance_max=0.
        self.walk_sections=set(self.driver.get("walk_sections",("maze","align","return","dock")))
        if self.driver.get("walk_actor"):
            from balance_policy import BalanceController
            self.walk_actor=BalanceController(self.flat,ROOT/self.driver["walk_actor"])
        self.frames=0
        self.debug=debug
        self.capture=capture
        self.seconds=seconds
        self.phases=[]
        self.done=[]
        self.gates=0
        self.touches=set()
        self.walls=set()
        self.impacts=[]
        self.fallen=False
        self.peak=0.
        self.phase="start"
        self.stats={}
        self.dist=0.
        self.last=s.data.qpos[:2].copy()
        self.last_point=0
        if capture:capture.open(s,route)
        for _ in range(15):
            self.send((0.,0.,0.),self.flat.action(s.observe((0.,0.,0.))))

    @property
    def xy(self):return ORIGIN-self.s.data.qpos[:2]

    @property
    def heading(self):
        m=self.s.data.xmat[self.stair.trunk]
        return math.atan2(-m[3],-m[0])

    def begin(self,name):
        self.phase=name
        # The walking controller can request extra braking as joint rates
        # rise. Preserve the calibration of the stair and jump specialists.
        braking=self.driver.get("walk_damping")
        if braking and name in ("maze_turn","walk_to_0"):
            self.normal_profile=self.s.guard_profile
            fraction,brake=braking
            if not (.25<=fraction<=self.normal_profile["fraction"] and
                    self.normal_profile["brake"]<=brake<=5.5):
                raise ValueError("Invalid approach damping")
            self.s.configure_servo(dict(self.normal_profile,fraction=fraction,brake=brake))
        if braking and name in ("stairs","finish_approach"):
            self.s.configure_servo(self.normal_profile)
        self.bias=self.rng.uniform(-1.,1.,3)*[.005,.005,.009]*(1.85 if self.route.stress else 1.)
        item=dict(phase=name,t=self.frames*.02,xy=self.xy.tolist(),heading=float(self.heading),
                  speed=float(np.linalg.norm(self.s.data.qvel[:2])))
        self.phases.append(item)
        if self.debug:print(name,round(item["t"],2),np.round(self.xy,3),round(self.heading,3),len(self.walls),flush=True)

    def after(self,cmd):
        s=self.s
        self.frames+=1
        self.dist+=float(np.linalg.norm(s.data.qpos[:2]-self.last))
        self.last[:]=s.data.qpos[:2]
        for g in s.touched_baffles:
            if s.baffles[g] not in self.walls:
                self.impacts.append(dict(name=s.baffles[g],phase=self.phase,t=self.frames*.02,
                                         xy=self.xy.tolist(),heading=self.heading))
            self.walls.add(s.baffles[g])
        self.touches.update(s.bars[g] for g in s.touched_bars)
        up=s.data.xmat[self.stair.trunk,8]
        self.peak=max(self.peak,math.degrees(math.acos(np.clip(up,-1.,1.))))
        if self.gates<len(GATES) and np.linalg.norm(self.xy-GATES[self.gates])<.22:
            self.gates+=1
        if self.capture:self.capture.capture(s,self.phase,tuple(cmd))
        if np.any(s.data.warning.number) or not np.isfinite(s.data.qvel).all():
            raise FloatingPointError("Invalid whole course dynamics")
        if s.hard_floor or s.collision or up<.65 or s.data.qpos[2]<.15:
            self.fallen=True
            raise Halt("lost_balance")
        x,y=self.xy
        if not (0.<x<5. and 0.<y<4.):raise Halt("out_of_bounds")
        if self.frames*.02>=self.seconds-1e-8:raise Halt("time_limit")

    def send(self,cmd,action):
        e=self.stair
        e.pending.append(action.copy())
        applied=e.pending.popleft() if len(e.pending)>e.lag else e.pending[0]
        self.s.step(command=cmd,action=applied)
        self.after(cmd)

    def walk(self,cmd=(0.,0.,0.)):
        if self.walk_actor is not None:
            category=("align" if self.phase=="alignment" else "dock" if self.phase=="park" else
                      "maze" if self.phase.startswith(("maze","slalom")) else "return")
            if category in self.walk_sections:
                if not self.feedback_active:
                    self.walk_actor.reset(self.s.observation_last_action,self.s.last_action)
                    self.feedback_active=True
                goal=np.clip(cmd,[-.28,-.225,-.83],[.4,.225,.83]).astype(np.float32)
                self.send(goal,self.walk_actor.step(self.s.observe(goal),goal))
                return
            if self.feedback_active:
                self.motor.reset()
                self.feedback_active=False
        req,action=self.motor.commands(self.motor.observe(cmd))
        if self.driver.get("knee_space") and self.phase in ("slalom_1","slalom_6"):
            from corner_clearance import retract
            sign=1 if self.phase=="slalom_1" else -1
            wall=WALLS[0] if sign==1 else WALLS[5]
            y=self.xy[1]+self.bias[1]
            gap=sign*(wall[1]-y)-wall[3]
            action,amount=retract(self.motor.raw,self.s.default_pose,action,self.heading+self.bias[2],
                                  gap,sign,self.stair.lag,self.driver["knee_space"])
            if amount:
                self.clearance_ticks+=1
                self.clearance_max=max(self.clearance_max,amount)
        self.send(req,action)

    def hold(self,ticks=28):
        for _ in range(ticks):self.walk()

    def approach(self,x,y,yaw,*,speed=.36,tol=.04,angle=.08,side=.20):
        goal=np.array([x,y])
        steering=self.driver
        for i in range(420):
            if self.phase=="slalom_8" and i==88 and steering.get("corner_yaw"):
                # Start the next left turn if a pure sidestep has stalled.
                # The target position, surveyed gates and clock stay fixed.
                yaw=min(PI,PI/2+steering["corner_yaw"])
            h=self.heading+self.bias[2]
            d=goal-self.xy-self.bias[:2]
            err=wrap(yaw-h)
            if np.linalg.norm(d)<tol and abs(err)<angle:return
            c,b=math.cos(h),math.sin(h)
            f=c*d[0]+b*d[1]
            l=c*d[1]-b*d[0]
            vx=np.clip(2.15*f,-.19,speed)
            vy=np.clip(2.15*l,-side,side)
            if .024<abs(f) and abs(vx)<.102:vx=math.copysign(.102,f)
            if .024<abs(l) and abs(vy)<.087:vy=math.copysign(.087,l)
            if abs(f)<.011:vx=0.
            if abs(l)<.011:vy=0.
            rate=steering.get("rate",.91)
            if i>85:
                # Overcome the walking policy's dead band during alignment.
                if abs(f)>.022:vx=math.copysign(max(.128,abs(vx)),f)
                if abs(l)>.021:
                    threshold=self.driver.get("unstick",.124) if abs(l)>.04 else .124
                    vy=math.copysign(max(threshold,abs(vy)),l)
                    if abs(f)<.023 and abs(l)>.067:
                        vx=self.driver.get("dither",0.)*(1 if i//17%2==0 else -1)
            yawrate=np.clip(3.2*err,-rate,rate)
            if i>88 and abs(err)>angle:yawrate=math.copysign(max(.32,abs(yawrate)),err)
            self.walk((float(vx),float(vy),float(yawrate)))
        self.stats["align_error"]=[float(f),float(l),float(err)]
        raise Halt("alignment_timeout")

    def hurdle(self,i):
        self.begin("jump_start" if i==0 else "jump_finish")
        e=self.stair
        s=self.s
        g=Jump(self.flat,self.jump_plan,e.lag)
        axis=1-i
        heading=PI/2 if i==0 else 0.
        bias=self.rng.uniform(-.014,.014)
        flying=False
        for _ in range(168):
            xy=self.xy+self.bias[:2]
            gap=BARS[i][axis]-xy[axis]
            side=(xy[i]-BARS[i][i])*(1 if i else -1)
            cmd,action=g.action(s.observe((0.,0.,0.)),gap+bias,self.route.bar+self.bias[1],
                                side,wrap(self.heading+self.bias[2]-heading))
            self.phase="approach" if g.tick<0 else "thrust" if g.tick<16 else "landing"
            self.send(cmd,action)
            if abs(self.xy[axis]-BARS[i][axis])<.29 and s.airborne:flying=True
            if gap<-.45 and g.tick>=48:break
        else:raise Halt("jump_timeout")
        feet=ORIGIN[axis]-s.data.geom_xpos[s.feet_ids,axis]
        passed=bool(flying and feet.min()>BARS[i][axis]+.019+FOOT_RADIUS and "bar_"+str(i) not in self.touches)
        self.stats[f"hurdle_{i}"]=dict(airborne=flying,passed=passed)
        if passed:self.done.append(f"hurdle_{i}")
        self.motor.reset()
        self.feedback_active=False

    def slalom(self):
        self.begin("maze")
        self.approach(*GATES[0],PI/2,tol=.05)
        self.approach(self.driver.get("entry_x",4.68),3.55,PI/2,tol=.044)
        self.begin("maze_turn")
        self.approach(self.driver.get("pivot_x",4.575),self.driver.get("pivot_y",3.586),PI,
                      tol=self.driver.get("pivot_tol",.093),angle=.10)
        for i,(x,y,heading) in enumerate(TURN):
            self.begin("slalom_"+str(i))
            if str(i) in self.driver.get("adjust",{}):
                dx,dy=self.driver["adjust"][str(i)]
                x+=dx
                y+=dy
            self.approach(x,y,heading,speed=self.driver.get("maze_speed",.275),
                          tol=self.driver.get("tol",.064),angle=.108)
        self.begin("alignment")
        self.approach(self.driver.get("align_x",2.704),3.48,PI,speed=.245,
                      tol=.048,angle=.090,side=self.driver.get("align_side",.20))
        self.hold(26)
        if not self.walls and self.gates==len(GATES):self.done.append("maze")

    def climb(self):
        if self.clearance_ticks:
            self.stats["knee_clearance"]=dict(ticks=self.clearance_ticks,peak_rad=self.clearance_max)
        self.begin("stairs")
        e=self.stair
        s=e.sim
        s.policy=self.rough
        e.obs=e._observation()
        while True:
            done,timeout,info=e.advance()
            self.phase=e.phase
            self.after(e.applied)
            if done or timeout:break
        self.stats["stairs"]=dict(points=int(info["score"]),top_feet=len(e.judge.top_feet),
                                  tick=e.step_count,peak_N=s.peak,impulse_Ns=s.impulse)
        if not info["finished"]:raise Halt("stairs_incomplete")
        if info["score"]==30:self.done.append("stairs")
        self.begin("settle")
        for i in range(50):
            cmd=(.36*max(0.,1.-(i+1)/12.),0.,0.)
            self.send(cmd,s.policy.action(s.observe(cmd)))
        s.policy=self.flat
        if self.driver.get("restore_servo"):
            s.configure_servo(e.servo_profile)
        self.motor.reset()
        self.feedback_active=False

    def route_home(self):
        for idx,section in enumerate(PATHS):
            self.begin("walk_to_"+str(idx))
            for j,p in enumerate(section[:-1]):
                if idx==0 and j in (3,4) and self.driver.get("station_pad"):
                    p=(p[0],p[1]+self.driver["station_pad"],p[2])
                self.approach(*p,tol=.087,angle=.24,speed=.38)
            self.approach(*section[-1],tol=.042,angle=.088,speed=.22)
            self.begin("station_"+str(idx))
            self.hold(42)
            previous=np.linalg.norm(self.xy-section[-1][:2])
            self.stats[f"stop_{idx}"]=dict(error_m=float(previous),speed_mps=float(np.linalg.norm(self.s.data.qvel[:2])))
            if previous>.115:raise Halt("station_missed")
            self.last_point+=1
        self.done.append("stations")
        self.finish()

    def finish(self):
        self.begin("finish_approach")
        self.approach(self.driver.get("runup_x",2.52),.405,0.,tol=.055,angle=.090,speed=.27)
        pause=self.driver.get("plant_steps",0)
        if not isinstance(pause,int) or not 0<=pause<=28:
            raise ValueError("Invalid transition length")
        self.hold(28-pause)
        for _ in range(pause):
            prev=self.stair.pending[-1] if self.stair.pending else self.s.last_action
            self.send((0.,0.,0.),prev+np.clip(-prev,-.095,.095))
        self.hurdle(1)
        self.begin("park")
        for _ in range(self.driver.get("roll_steps",0)):
            speed=float(self.s.observe((0.,0.,0.))[0])
            if speed<.34 or self.xy[0]>DOCK[0]-.22:
                break
            self.walk((float(np.clip(speed*.82,.29,.72)),0.,0.))
        self.approach(DOCK[0]+self.driver.get("brake_at",.028),DOCK[1],0.,
                      tol=self.driver.get("park_tol",.036),angle=.090,speed=self.driver.get("park_speed",.255))
        self.park()
        self.begin("end")

    def park(self):
        """Blend to a compact stance within the original 55 + 25 control ticks."""
        s=self.s
        coast=self.driver.get("brake_steps",0)
        if not isinstance(coast,int) or not 0<=coast<=40:
            raise ValueError("Invalid number of braking ticks")
        self.hold(coast)
        stance=np.zeros(12,np.float32)
        stance[1::3]=2.*(self.driver.get("stand_bias",.07)+
                          self.driver.get("stand_width",.16)*np.array([1.,1.,-1.,-1.]))
        def settle():
            rate=self.driver.get("park_rate",.092)
            # With a delayed motor, ramp the last requested target. Starting
            # from the last applied target interleaves two different ramps.
            prev=self.stair.pending[-1] if coast and self.stair.pending else s.last_action
            self.send((0.,0.,0.),prev+np.clip(stance-prev,-rate,rate))
        for _ in range(55-coast):settle()
        ok=True
        margin=1.
        speed=spin=0.
        for _ in range(25):
            settle()
            xy=ORIGIN-s.data.geom_xpos[s.feet_ids,:2]
            ok&=all_feet_inside(xy,DOCK,HALF,FOOT_RADIUS)
            margin=min(margin,float(np.min(HALF-abs(xy-DOCK)))-FOOT_RADIUS)
            speed=max(speed,float(np.linalg.norm(s.data.qvel[:2])))
            spin=max(spin,float(abs(s.data.qvel[5])))
            ok&=bool(speed<.058 and spin<.14)
        self.stats["dock_margin_m"]=margin
        self.stats["dock_speed_mps"]=speed
        self.stats["dock_yaw_rate"]=spin
        if ok:self.done.append("park")

    def run(self):
        failure=None
        try:
            self.hurdle(0)
            self.slalom()
            self.climb()
            self.route_home()
        except Halt as exc:
            failure=str(exc)
        s=self.s
        if s.audit_steps!=10*self.frames or abs(s.data.time-.02*self.frames)>1e-6:
            raise RuntimeError("Lost simulation continuity")
        constraints=not(s.angle_excess or s.rate_excess or s.peak_effort>1.00001)
        complete=len(self.done)==6 and not failure and not self.walls and not self.touches
        return dict(case=asdict(self.route),reached=self.phase=="end",completed=self.done,
                    stable=bool(complete and constraints),clean=bool(complete and constraints and not s.parts),
                    failure=failure,phase=self.phase,fallen=self.fallen,
                    collision=bool(self.walls or self.touches or s.collision),gates=self.gates,
                    stations=self.last_point,wall_hits=sorted(self.walls),bar_hits=sorted(self.touches),
                    distance_m=self.dist,peak_tilt=self.peak,peak_speed_ratio=s.peak_rate,
                    speed_ticks=s.rate_excess,angle_ticks=s.angle_excess,peak_effort_ratio=s.peak_effort,
                    ticks=self.frames,substeps=s.audit_steps,elapsed=self.frames*.02,detail=self.stats,
                    transitions=self.phases,impacts=self.impacts,end_xy=self.xy.tolist())


def run_case(seed,stress=False,capture=None,seconds=150.,stair=None,jump=None,driver=None,debug=False):
    if seconds<.32 or not math.isfinite(seconds):
        raise ValueError("The full walking circuit requires at least 0.32 s")
    cfg=settings()
    stair=stair or json.loads(PACK.read_bytes())
    # The continuous course arrives with a live actuator queue. Its approach
    # distribution differs from the independent standing-start hurdle test.
    jump=jump or json.loads((ROOT/cfg.get("circuit_jump",cfg["adaptive_jump"])).read_bytes())
    if driver is None:driver=cfg["walk_circuit"]
    item=Circuit(generate(seed,stress),stair,jump,capture=capture,seconds=seconds,driver=driver,debug=debug)
    return item.run()
