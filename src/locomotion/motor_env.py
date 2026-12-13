"""Go1 body / sensor perturbation curriculum. CPU MuJoCo, policy only sees onboard features."""
from functools import lru_cache
import json, math
from dataclasses import dataclass,asdict
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from go1_motor import Adapt,GUARDS,Policy,POLICY,N_ACT,N_FEAT
from go1_terrain import source,scene_model
from course_scene import ContactSimulator
from survey_ground import Surface,ROADS

TYPES=("flat",*ROADS)
MOTIONS=("crawl","travel","lateral","reverse","pivot","blend")


@dataclass
class Trial:
    group:str
    motion:str
    seed:int
    level:int
    latency:int
    payload:float
    friction:float
    orientation:float
    start_x:float
    start_y:float
    kick:tuple
    bias:tuple
    noise:float
    segments:tuple


def trial(seed,level,group=None,motion=None,latency=None):
    rng=np.random.default_rng(seed)
    choice=lambda arr:arr[int(rng.integers(len(arr)))]
    un=lambda a,b:float(rng.uniform(a,b))
    group=group or choice(TYPES if level>=1 else ("flat","flat","roots","ripples"))
    motion=motion or choice(MOTIONS)
    latency=int(rng.random()<(0.,.24,.45)[level]) if latency is None else latency
    sign=choice((-1,1))
    first=un(.24,.49)
    second=un(.16,.34)
    turns=sign*un(.31,.73)
    side=sign*un(.095,.219)
    sequence={
      "crawl":((un(.075,.162),0.,0.),(un(.11,.22),0.,.53*turns)),
      "travel":((first,0.,0.),(second,0.,0.)),
      "lateral":((0.,side,0.),(second,-.7*side,0.)),
      "reverse":((-.71*first,0.,0.),(second,.43*side,.42*turns)),
      "pivot":((0.,0.,turns),(.4*second,0.,-.71*turns)),
      "blend":((first*.74,.8*side,.72*turns),(-.75*second,-.56*side,-.58*turns))
    }[motion]
    stop=(0.,0.,0.)
    durations=[int(rng.integers(72,102)),int(rng.integers(44,60)),int(rng.integers(68,94)),55]
    segments=tuple(zip(durations,(sequence[0],stop,sequence[1],stop)))
    peak=(0.,18.,38.)[level] if rng.random()<(.0,.4,.78)[level] else 0.
    angle=un(-np.pi,np.pi)
    force=un(.5*peak,peak)
    gain=(.0,.5,1.)[level]
    bias=tuple(map(float,gain*rng.uniform(-1.,1.,6)*[.014,.012,.008,.006,.006,.015]))
    return Trial(group,motion,seed,level,latency,un(0,(.68,1.2,1.52)[level]),
                 un((.60,.48,.38)[level],1.08),un(-np.pi,np.pi),un(3.,12.),un(-.35,.35),
                 (int(rng.integers(30,59)),force*math.cos(angle),force*math.sin(angle)),
                 bias,gain,segments)


@lru_cache(maxsize=1)
def flat():
    return Policy.load(POLICY)


def mount(case):
    kind=case.group if case.group!="flat" else "ripples"
    scene=Surface(kind,case.seed,case.level==2)
    if case.group=="flat":
        scene.grid.fill(0.)
        scene.minimum,scene.span=-.025,.05
    elif case.level==0:
        scene.grid*=.40
    scene.load=case.payload
    scene.friction=case.friction
    return scene


SENSOR_STD=np.array([.018,.018,.012,.025,.025,.016,.004,.004,.003]+[.002]*12+[.06]*12,np.float32)


class MotorEnv(gym.Env):
    dt=.02
    def __init__(self,method="residual",checkpoint=None,training=False):
        self.method=method
        self.checkpoint=checkpoint
        self.training=training
        self.action_space=spaces.Box(-1.,1.,shape=(N_ACT,),dtype=np.float32)
        self.observation_space=spaces.Box(-5.,5.,shape=(N_FEAT,),dtype=np.float32)
        self.stage=0
        self.counter=0
        self.sim=None

    def set_stage(self,k):
        self.stage=k

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.case=c=options["case"] if options else trial(int(self.np_random.integers(1,2**31)),self.stage)
        self.sc=mount(c)
        m=scene_model(self.sc)
        self.sc.populate(m)
        policy=flat() if self.method=="prior" else source()
        self.sim=s=ContactSimulator(policy,m)
        self.sc.attach(s)
        s.start_limit_audit()
        s.configure_servo(GUARDS)
        q=np.array(policy.spec["default_qpos"])
        xyz=np.array([c.start_x,c.start_y,1.5])
        mask=np.array([0,0,0,0,0,1],np.uint8)
        locs=np.asarray([[-.20,-.14],[.20,.14],[.20,-.14],[-.20,.14],[0.,0.]])
        rot=np.array([[math.cos(c.orientation),math.sin(c.orientation)],[-math.sin(c.orientation),math.cos(c.orientation)]])
        mujoco.mj_forward(m,s.data)
        down=np.array([0.,0.,-1.])
        z=max(xyz[2]-mujoco.mj_ray(m,s.data,xyz+np.r_[delta,0.],down,mask,1,-1,np.empty(1,np.int32)) for delta in locs@rot)
        if not -.9<z<.9:raise RuntimeError("Ground missing below start")
        q[:3]=[c.start_x,c.start_y,z+.30]
        q[3:7]=[math.cos(.5*c.orientation),0,0,math.sin(.5*c.orientation)]
        s.reset(qpos=q)
        for _ in range(18):
            s.step(command=(0.,0.,0.))
        self.initial_bad=bool(s.hard_floor or s.data.xmat[s.model.body("trunk").id,8]<.65)
        self.motor=Adapt(s,self.method,c.latency,self.checkpoint)
        self.body=s.model.body("trunk").id
        self.t=0
        self.commands=np.concatenate([np.tile(np.asarray(cmd,np.float32),(n,1)) for n,cmd in c.segments])
        self.noise=np.random.default_rng(c.seed+119).normal(0.,1.,(len(self.commands),33)).astype(np.float32)*SENSOR_STD*c.noise
        self.noise[:,:6]+=np.array(c.bias,np.float32)
        self.stop_xy=None
        self.mean_vel=np.zeros(3)
        self.prev_action=s.last_action.copy()
        self.limit_seen=False
        self.counter+=1
        return self.observe(),{}

    def observe(self):
        self.obs=self.motor.observe(self.commands[self.t],self.noise[self.t])
        return self.obs

    def step(self,act):
        s=self.sim
        c=self.case
        goal=self.commands[self.t]
        cmd,pose=self.motor.commands(self.obs,act)
        braking=not np.any(goal)
        if braking and self.stop_xy is None:self.stop_xy=s.data.qpos[:2].copy()
        if not braking:self.stop_xy=None
        # Publicly defined force input applied for five control periods.
        kick=c.kick
        force=(kick[1],kick[2],0.) if kick[0]<=self.t<kick[0]+5 else None
        s.step(command=cmd,action=pose,force=force)
        d=s.data
        R=d.xmat[self.body].reshape(3,3)
        v=np.r_[(R.T@d.qvel[:3])[:2],d.qvel[5]]
        self.mean_vel+=.28*(v-self.mean_vel)
        err=goal-v
        filtered=goal-self.mean_vel
        tilt=1.-float(np.clip(R[2,2],-1.,1.))
        omega=float(np.linalg.norm(d.qvel[3:5]))
        drift=float(np.linalg.norm(d.qpos[:2]-self.stop_xy)) if braking else 0.
        movement=float(np.mean((pose-self.prev_action)**2))
        self.prev_action=pose.copy()
        effort=float(np.mean((d.actuator_force/s.max_effort)**2))
        limit=bool(s.rate_excess or s.angle_excess or s.peak_effort>1.00001)
        if not np.isfinite(d.qvel).all() or np.any(d.warning.number):raise FloatingPointError("Unstable integration")
        # Preserve the historical episode termination rule, but never present
        # a corridor exit on its own as a physical fall.
        physical_failure=bool(self.initial_bad or s.hard_floor or tilt>.35)
        outside=bool(abs(d.qpos[1])>2.12)
        failed=physical_failure or outside
        self.t+=1
        end=self.t==len(self.commands)
        stopped=bool(braking and (end or np.any(self.commands[self.t])))
        terms={
            "instant":.34*math.exp(-min(25.,(err[0]/.145)**2+(err[1]/.115)**2+(err[2]/.35)**2)),
            "follow":.74*math.exp(-min(25.,(filtered[0]/.115)**2+(filtered[1]/.095)**2+(filtered[2]/.24)**2)),
            "stop":.20*math.exp(-min(30.,drift**2/.0016)) if braking else 0.,
            "smooth":-.085*min(3.,omega**2)-.065*min(3.,(d.qvel[2]/.22)**2)-.18*movement,
            "posture":-1.2*tilt-.07*float(s.leg_floor),
            "energy":-.15*effort-.008*float(self.motor.previous@self.motor.previous),
            "limits":-6.*(limit and not self.limit_seen),
            "fallen":-18.*failed}
        self.limit_seen |= limit
        info=dict(kind=c.motion,score=int(end and not failed and not limit),reward_components=terms)
        if not self.training:
            info.update(fallen=physical_failure,outside=outside,body_hit=bool(s.hard_floor),
                        tilt_limit=bool(tilt>.35),end=end,stop=stopped,braking=braking,speed_error=float(np.linalg.norm(err[:2])),
                        yaw_error=abs(float(err[2])),tilt=math.degrees(math.acos(1.-tilt)),angular=omega,drift=drift,
                        v=v.tolist(),floor_contact=bool(s.leg_floor),energy=effort)
        return (np.zeros(N_FEAT,np.float32) if end or failed else self.observe(),
                float(sum(terms.values())),failed,end and not failed,info)


def episode(env,c):
    obs,_=env.reset(options={"case":c})
    rows=[]
    while True:
        a=env.motor.actor(obs) if env.method=="residual" else None
        obs,_,done,t,info=env.step(a)
        rows.append(info)
        if done or t:break
    s=env.sim
    moving=[r for r in rows if not r['braking']]
    stops=[r for r in rows if r['stop']]
    def avg(key,group):
        return float(np.mean([r[key] for r in group])) if group else None
    return dict(id=c.seed,motion=c.motion,surface=c.group,lag=c.latency,complete=bool(info["end"] and not done),
                terminated=bool(done),fallen=info["fallen"],outside=info["outside"],
                body_hit=info["body_hit"],tilt_limit=info["tilt_limit"],
                initial=bool(env.initial_bad),strict=bool(t and not env.limit_seen),ticks=len(rows),
                angle_ticks=int(s.angle_excess),rate_ticks=int(s.rate_excess),effort_ratio=s.peak_effort,
                max_speed_ratio=s.peak_rate,linear=avg("speed_error",moving),yaw=avg("yaw_error",moving),
                drift=[r["drift"] for r in stops],stopped_speed=[math.hypot(*r["v"][:2]) for r in stops],
                angular95=float(np.rad2deg(np.quantile([r["angular"] for r in rows],.95))),
                energy=avg("energy",rows),leg_floor=avg("floor_contact",rows),
                max_tilt=max(r["tilt"] for r in rows))


def aggregate(rows):
    matched=[r for r in rows if r["complete"]]
    report=dict(n=len(rows),complete=len(matched),strict=sum(r["strict"] for r in rows),
       falls=sum(r["fallen"] for r in rows),exits=sum(r.get("outside",False) for r in rows),
       terminated=sum(r.get("terminated",r["fallen"]) for r in rows),initial=sum(r["initial"] for r in rows),
       rate=sum(r["rate_ticks"] for r in rows),angle=sum(r["angle_ticks"] for r in rows))
    if not matched:return report
    for k in ("linear","yaw","angular95","energy","leg_floor"):
        report[k]=float(np.mean([r[k] for r in matched]))
    report["drift95"]=float(np.quantile([v for r in matched for v in r["drift"]],.95))
    report["stop_speed"]=float(np.mean([v for r in matched for v in r["stopped_speed"]]))
    report["cost"]=(report["linear"]/.10+report["yaw"]/.12+report["angular95"]/55.
                    +report["drift95"]/.09+report["stop_speed"]/.05)
    return report
