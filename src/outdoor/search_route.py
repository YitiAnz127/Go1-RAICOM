"""Blind detours on a rigid outdoor surface with opaque trunks and blocks.

The driver receives the simulated relative target vector, sparse depth, IMU
and local odometry. Obstacle primitives and the height grid are used only by
the plant and by an independent clearance audit.
"""
from functools import partial
import math
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

from balance_drive import BalancedPlant,BalanceSurvey,TrackEstimate,supported_grade
from field_fit import Survey,tuning,unproject
from go1_terrain import Go1Walk
from terrain_suite import plant_parameters
from survey_ground import Surface
from walk_field import FieldDrive,Scheme
from src import ROOT


class Woodland(Surface):
    def __init__(self,seed,stress):
        super().__init__("mixed",seed,stress)
        rng=np.random.default_rng([seed,665107])
        self.kind="grove"
        self.grid*=.77 if stress else .63
        self.minimum=float(self.grid.min()-.025)
        self.span=float(self.grid.max()-self.minimum+.025)
        self.obstacles=[]
        mirror=rng.choice([-1,1])
        for i,x in enumerate([2.9,6.25,9.74,13.65]):
            x+=rng.uniform(-.30,.30)
            y=mirror*(-1)**i*rng.uniform(.055,.39)
            width=rng.uniform(.105,.185)
            self.obstacles.append((float(x),float(y),float(width),("trunk","stone")[i%2]))
        self.goal=(16.5,self.goal[1])
        # The harder panel includes an interruption in addition to the original
        # independent depth holes and corrupt pixels.
        self.loss_interval=(9.,9.5) if stress else None
        self.crossing_side=int(mirror)

    def install(self,root):
        super().install(root)
        world=root.find("worldbody")
        for i,(x,y,w,k) in enumerate(self.obstacles):
            height=1.46 if k=="trunk" else .68
            size=f"{w} {height/2+.14}" if k=="trunk" else f"{w} {w} {height/2+.14}"
            ET.SubElement(world,"geom",name=f"hazard_{k}_{i}",type="cylinder" if k=="trunk" else "box",
                          pos=f"{x} {y} {height/2-.14}",size=size,contype="1",conaffinity="2",
                          group="5",rgba=".37 .24 .15 1" if k=="trunk" else ".4 .47 .5 1")

    def verify(self,plant):
        # A ray toward test point (50,316) can legitimately hit a rock.
        # Check the floor itself here. The camera still sees all obstacles.
        model=plant.model
        g=model.geom("floor")
        if (model.nhfield!=1 or int(g.priority[0])!=1 or not g.contype[0] or
                not g.conaffinity[0] or abs(g.friction[0]-self.friction)>1.e-9):
            raise ValueError("Invalid support model")
        for row,col in ((50,40),(47,105),(54,237),(50,316)):
            pos=np.array([col*.05-2.,row*.05-2.5,1.5])
            t=mujoco.mj_rayHfield(model,plant.data,g.id,pos,np.array([0.,0.,-1.]))
            if t<0 or abs(1.5-t-self.grid[row,col])>5.e-5:
                raise ValueError("Inconsistent height field")


class SearchEnv(Go1Walk):
    def __init__(self,seed,stress,config,track):
        self.seed=seed
        self.scene=Woodland(seed,stress)
        self.suite,self.fault,self.transfer="grove",None,None
        params=plant_parameters(tuning(Survey()))
        if config["method"]=="classic":
            self.robot=FieldDrive(self.scene,mode=Scheme(kind="classic",current_servo=True),policy=None,**params)
            old=self.robot.step
            def measured(*a):
                if not self.robot.warming:track.update(self.robot.observe()[:33])
                return old(*a)
            self.robot.step=measured
        else:
            self.robot=BalancedPlant(self.scene,ROOT/config["weights"],config.get("gain",1.),
                                     track=track,brake=config.get("brake",0),**params)
        self.scene.populate(self.robot.model)
        self.scene.attach(self.robot)
        self.body,self.feet,self.dt=self.robot.base,self.robot.foot_ids,.1

    def reset(self):
        obs=super().reset()
        self.scene.verify(self.robot)
        return obs


def bound(x,a,b):
    return min(b,max(a,x))


class Detour:
    """Track visible clusters in a local frame, then return to the surveyed line."""
    def __init__(self,track,config):
        self.track=track
        self.config=config
        self.target=None
        self.origin=None
        self.last_reason="start"
        self.blind=-1.
        self.latch=False
        self.w=0.
        self.avoided=0
        self.closest=1.e3
        self.scan_t=-1.
        self.inspection=BalanceSurvey(Survey(),grade=True) if config.get("reinspect") else None

    def stop(self,why):
        self.last_reason=why
        self.w=0.
        self.track.side=0.
        return 0.,0.,0.

    def act(self,o):
        track=self.track
        track.bearing=bearing=float(o["bearing"])
        track.distance=dist=float(o["distance"])
        if self.origin is None:self.origin=dist
        d=self.origin-dist
        side=track.cross
        now=o["t"]
        stamp=o.get("depth_source_t",now)
        depth=o["depth"]
        valid=o["valid"]&np.isfinite(depth)&(depth>=.2)&(depth<=4.)
        if self.latch and not self.inspection:return self.stop("edge")
        if not 0<=now-stamp<=.25 or valid.mean()<.13 or valid[-4:,8:16].mean()<.28:
            self.blind=now+.35
            return self.stop("depth_loss")
        if stamp<=self.scan_t:return self.stop("stale")
        self.scan_t=stamp
        if now<self.blind:return self.stop("reacquire")
        x,y,z=unproject(depth,valid,(o["roll"],o["pitch"],0.)).T
        near=(x>.29)&(x<1.32)&(abs(y)<.355)
        suspect=(np.count_nonzero(near&(z<-.26))>=2 or
                 np.count_nonzero(near&(x<.99)&(z<-.19))>=3)
        if self.latch:
            self.inspection.check_ground(o)
            self.latch=self.inspection.latch
            if self.latch:return self.stop("edge")
        if suspect:
            if (self.inspection is None or now>=self.inspection.grade_until
                    or not supported_grade(x,y,z)):
                self.latch=True
                if self.inspection:
                    self.inspection.latch=True
                    self.inspection.check_ground(o)
                return self.stop("edge")
        if near.sum()<9:return self.stop("unknown")
        a=-bearing-math.asin(bound(side/max(dist,.35),-.62,.62))
        c,b=math.cos(a),math.sin(a)
        forward=x*c-y*b
        across=x*b+y*c
        # Elevated returns in several pixels are needed to start a track.
        high=(z>.22+.045*x)&(forward>.14)&(forward<3.0)&(np.abs(across+side)<1.42)
        if self.target is not None and d-self.target[0]>.71:
            self.target=None
            self.avoided+=1
        if high.sum()>=3:
            front_x=np.percentile(forward[high],8)
            cluster=high&(forward<front_x+.32)
            if cluster.sum()>=3:
                left,right=np.percentile(across[cluster]+side,[8,92])
                center=(left+right)*.5
                half=max(.135,(right-left)*.5)
                loc=d+float(front_x)+max(.115,half*.80)
                if self.target is None:
                    direction=-1 if center>0 else 1
                    self.target=[loc,center,half,direction]
                elif abs(loc-self.target[0])<.51 and front_x>.46:
                    self.target[0]+=.29*(loc-self.target[0])
                    self.target[1]+=.25*(center-self.target[1])
                    self.target[2]=max(self.target[2],half)
        speed=self.config.get("speed",.415)
        if self.target is None:
            goal=bound(-.74*side,-.52,.52)
            self.last_reason="search"
        else:
            tx,ty,r,sign=self.target
            gap=tx-d
            margin=r+self.config.get("buffer",.49)
            target_side=bound(ty+sign*margin,-.96,.96)
            deviation=target_side-side
            goal=bound(math.atan2(deviation,bound(gap-.46,.41,1.42)),-.80,.80)
            if -.44<gap<.76 and abs(ty-side)<margin-.19:
                speed*=.48
            self.last_reason="detour"
        if np.any((x<.54)&(abs(y)<.20)&(z>.21)):
            return self.stop("vertical")
        if dist<1.:
            goal=a+bearing
            speed=min(speed,max(.14,.62*dist))
            if self.config.get("approach"):
                speed=min(speed,.14+.72*max(0.,dist-.47))
        turn=bound(goal-a,-.82,.82)
        self.w+=.65*(bound(2.33*turn-.16*o["yaw_rate"],-.75,.75)-self.w)
        speed*=1.-.35*abs(turn)
        self.track.side=bound(.27*turn,-.13,.13)
        return float(speed),float(self.w),.024


def assemble(cfg,seed,stress):
    track=TrackEstimate()
    env=SearchEnv(seed,stress,cfg,track)
    return env,Detour(track,cfg)
