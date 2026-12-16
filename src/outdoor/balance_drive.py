"""Deploy the trained residual on the normal, instrumented simulation plant."""
from functools import partial
import math
from pathlib import Path
import numpy as np

from balance_policy import BalanceController,BalanceNet,FeetHistory,compose
from field_fit import Survey,SurveyControl,tuning,unproject
from walk_field import FieldDrive,Scheme
from src import ROOT


def supported_grade(x,y,z):
    """Fit a descending strip, refusing gaps, sudden drops and vertical returns."""
    mask=(x>.32)&(x<1.53)&(np.abs(y)<.35)
    if mask.sum()<24:return False
    f,l,h=x[mask],y[mask],z[mask]
    if h.min()<-.30 or h.max()>.16:return False
    for sign in (-1.,1.):
        path=l*sign>.01
        run=np.sort(f[path])
        if (len(run)<8 or run[0]>.755 or run[-1]<1.10 or
            np.max(np.diff(run))>.31):
            return False
    A=np.column_stack((f,l,np.ones_like(f)))
    plane=np.linalg.lstsq(A,h,rcond=None)[0]
    if not (-.32<=plane[0]<=.035 and abs(plane[1])<.32 and abs(plane[2])<.138):return False
    residual=np.abs(h-A@plane)
    return bool(np.max(residual)<.085 and np.mean(residual)<.029)


class TrackEstimate:
    """Odometry in the frame of the initial goal ray, without absolute pose."""
    def __init__(self,mix=None,vertical=None,reflex=None,guidance=None,choice=None):
        self.mix=mix
        self.rough=0.
        self.filtered=0.
        self.weight=0.
        self.cross=self.speed=self.drift=0.
        self.bearing=self.bias=self.side=0.
        self.distance=1.
        self.recovery=0.
        self.travel=0.
        self.vertical=vertical
        self.reflex=reflex
        self.guidance=guidance
        self.choice=choice
        self.planner=None
        self.response=None
        self.adaptation=None
        self.watcher=None
        self.synchronized=True
        self.level=self.zspeed=0.
        self.frame=None
        self.preview=False

    def check_time(self,obs):
        if self.adaptation is None:return
        # A 60 ms mismatch at the nominal 0.5 m/s moves the observed patch
        # by half a 6 cm cell. Use the original locomotion controller whenever
        # the selected gait and the camera cannot be time-aligned.
        age=float(obs["t"])-float(obs.get("depth_source_t",obs["t"]))
        self.synchronized=0.<=age<=.060

    def update(self,x,command=None):
        # Convert the IMU-site velocimeter to trunk velocity before projection.
        gx,gy,gz=map(float,x[3:6])
        vx=x[0]+.00617*gy-.06659*gz
        vy=x[1]-.00617*gx+.01592*gz
        vz=x[2]-.01592*gy+.06659*gx
        ux,uy,uz=-x[6:9]
        if self.vertical or self.planner is not None:
            up=float(ux*vx+uy*vy+uz*vz)
            self.level=.988*self.level+.02*up
            self.zspeed+=.23*(up-self.zspeed)
            if self.planner is not None:self.planner.scan.motion(up,float(vx))
        norm=max(.5,math.hypot(uy,uz))
        f=(vx-ux*(ux*vx+uy*vy+uz*vz))/norm
        l=(uz*vy-uy*vz)/norm
        c,s=math.cos(self.bearing),math.sin(self.bearing)
        ortho=c*l-s*f
        self.speed+=.25*(float(f)-self.speed)
        self.travel+=.02*math.hypot(float(f),float(l))
        self.drift+=.23*(float(ortho)-self.drift)
        self.cross+=.02*(float(ortho)-max(0.,self.speed)*self.cross/max(1.,self.distance))
        self.cross=max(-1.25,min(1.25,self.cross))
        self.recovery=max(.86*self.recovery,abs(float(uy))+.044*abs(gx),abs(float(ux))+.048*abs(gy))
        if self.mix:
            switch=self.mix.get("threshold",.025)
            self.filtered+=.19*(self.recovery-self.filtered)
            q=max((self.rough-switch)/.021,(self.filtered-.072)*16.,
                  (self.recovery-.136)*11.,(abs(self.drift)-.12)*9.)
            if self.mix.get("stumble"):
                # Trigger a high-clearance recovery only when the chassis is
                # slowing and tipping, or moving sideways unexpectedly.
                v=0. if command is None else float(command[0])
                lag=max(0.,v-self.speed)
                sag=max(float(x[6])+.058*gy,abs(float(x[7])-.055*gx))
                risk=max(sag-.055,(self.recovery-.095)*.68,
                         (abs(self.drift)-.15)*.38)
                q=max(risk*11.,(lag-.13)*3.9 if self.rough>.022 else 0.)
                if not v>0.:q=0.
                elif self.travel<.34:q=min(q,.1)
            target=max(self.mix.get("floor",0.),min(1.,q))
            self.weight+=np.clip(target-self.weight,-self.mix.get("decay",.015),.25)


class ResidualDrive:
    def __init__(self,plant,weights,gain,track,brake):
        self.plant=plant
        self.brake=brake
        self.track=track
        self.controller=BalanceController(plant.policy,weights,gain)
        if self.controller.scan is not None:
            if track is None or track.mix:
                raise ValueError("Depth-based gait requires a dedicated survey track")
            track.preview=True
        self.cruise=None
        self.recovery_gate=None
        self.reflex=None
        self.guide=None
        self.chooser=None
        self.response=None
        self.observer=None
        self.band='fixed'
        if track is not None and track.adaptation:
            from grip import Grip
            from ridge_catch import Recovery
            from footpath import FootPath
            cfg=track.adaptation
            if (self.controller.net.version!=1 or track.mix or track.reflex is not None or
                    track.vertical or track.guidance or track.choice or track.planner or track.response):
                raise ValueError("An estimated-grip selector needs a dedicated rough gait")
            self.observer=Grip(ROOT/cfg['observer'],plant.policy.spec["default_pose"])
            self.options={}
            for key in ('loose','firm'):
                options=cfg[key]
                correction=options.get('response')
                worker=Recovery(ROOT/correction['weights'],correction.get('strength',1.)) if correction else None
                self.options[key]=(worker,options.get('footpath'))
            self.footprint=FootPath
            if not .35<=cfg['cut']<cfg['until']<=.95:
                raise ValueError("Invalid adaptation thresholds")
        if track is not None and track.response:
            from ridge_catch import Recovery
            if (self.controller.net.version!=1 or track.mix or track.reflex is not None or
                    track.vertical or track.guidance or track.choice):
                raise ValueError("Incompatible emergency gait controls")
            self.response=Recovery(ROOT/track.response["weights"],track.response.get("strength",1.))
        if track is not None and track.choice:
            from ridge_choices import ChooseStep
            if (self.controller.net.version!=1 or track.mix or gain!=1. or
                    track.reflex is not None or track.vertical or track.guidance):
                raise ValueError("Incompatible terrain correction profiles")
            self.chooser=ChooseStep(plant.policy.spec["default_pose"],ROOT/track.choice["weights"],
                track.choice.get("margin",.14),track.choice.get("caution",.38),track.choice.get("trigger",0.))
            track.preview=True
        if track is not None and track.guidance:
            from ridge_guidance import Guidance
            self.adapt=BalanceNet(ROOT/track.guidance)
            if (self.adapt.version!=6 or self.controller.net.version!=1 or track.mix or
                    track.reflex is not None or track.vertical):
                raise ValueError("Incompatible high-level gait controls")
            self.guide=Guidance(1,plant.policy.spec["default_pose"])
            track.preview=True
        if track is not None and track.reflex is not None:
            from ridge_reflex import Reflex
            self.reflex=Reflex(plant.policy.spec["default_pose"],track.reflex)
        if track is not None and track.mix:
            self.cruise=BalanceNet(ROOT/track.mix["weights"])
            if track.mix.get("recovery"):
                from balance_policy import RecoveryGate
                if self.cruise.version!=1 or self.controller.net.version!=1:
                    raise ValueError("Recovery mixture requires two compatible proprioceptive actors")
                self.recovery_gate=RecoveryGate(1)
            if self.cruise.version in (3,5,6,7) or (self.cruise.version!=1 and
                    self.controller.net.version not in (1,self.cruise.version)):
                raise ValueError("Incompatible gait memories")
            if self.cruise.version==4 and self.controller.net.version==1:
                from balance_policy import TrailHistory
                self.controller.history=TrailHistory(plant.policy)
            if self.cruise.version==2 and self.controller.net.version==1:
                self.controller.history=FeetHistory(plant.policy)

    def reset(self):
        p=self.plant
        self.idle=0
        self.controller.reset(p.observation_last_action,p.last_action)
        if self.recovery_gate is not None:self.recovery_gate.reset(0)
        if self.reflex is not None:self.reflex.clear(0)
        if self.guide is not None:self.guide.reset(0)
        if self.chooser is not None:self.chooser.reset()
        if self.response is not None:self.response.reset()
        if self.observer is not None:
            self.response=self.track.planner=None
            if self.observer.frames==15:
                self.choose_profile()
            else:
                self.observer.reset()
                self.band='observing'
        if self.track is not None:self.track.frame=None

    def observe(self,command):
        return np.asarray(command,dtype=np.float32)

    def estimate_log(self):
        if self.observer is None:return {}
        est=self.observer.estimate
        return dict(estimator=dict(band=self.band,ticks=self.observer.at,usable=self.observer.usable,
             friction=float(est[0]) if est is not None else None,load=float(est[1]) if est is not None else None))

    def choose_profile(self):
        self.band='fixed'
        self.track.watcher=None
        cfg=self.track.adaptation
        if not self.observer.usable:return
        mu=float(self.observer.estimate[0])
        if mu>=cfg['until']:return
        self.band='loose' if mu<cfg['cut'] else 'firm'
        self.response,path=self.options[self.band]
        if cfg.get("ground_support"):
            from ground_support import GroundSupport
            self.track.watcher=GroundSupport(**cfg["ground_support"])
        if self.response:self.response.reset()
        if path:self.track.planner=self.footprint(**path)

    def commands(self,cmd,unused=None):
        raw=self.plant.observe(cmd)
        if self.track is not None:
            self.track.update(raw,cmd)
            if cmd[0]>0:cmd[1]=self.track.side
        if self.observer is not None and self.band=='observing':
            self.observer.push(raw,self.plant.last_action,cmd)
            if self.observer.at==len(self.observer.buffer):
                self.choose_profile()
        if self.cruise is None:
            frame=None
            if self.track is not None and self.track.preview:
                frame,self.track.frame=self.track.frame,None
            if self.guide is not None:
                cmd=self.guide.single_command(self.adapt,raw,cmd,self.controller.history.last,frame)
            if self.response is not None and self.track.synchronized:
                action=self.response.step(self.controller,raw,cmd)
            elif self.response is not None:
                self.response.state.reset(0)
                action=self.controller.step(raw,cmd)
            elif self.chooser is not None:cmd,action=self.chooser.step(self.controller,raw,cmd,frame)
            else:action=self.controller.step(raw,cmd,frame)
            if self.guide is not None:
                action=self.guide.correct(raw[None,:33],action[None])[0]
                self.controller.history.last[:]=action
        else:
            c=self.controller
            x,base=c.history.read(raw[None,:33],cmd)
            vector=lambda net:net(x[:,:net.layers[0][0].shape[1]])
            amount=self.track.weight
            if self.recovery_gate is not None:
                amount=float(self.recovery_gate.update(raw[None,:33],cmd[None])[0,0])
            if amount<=0.:action=compose(base,vector(self.cruise))
            elif amount>=1.:action=compose(base,vector(c.net),c.gain)
            else:
                fast=compose(base,vector(c.net),c.gain)
                eco=compose(base,vector(self.cruise))
                action=eco+np.float32(amount)*(fast-eco)
            c.history.advance(action)
            action=action[0]
        if self.reflex is not None:
            action=self.reflex.apply(raw[None,:33],cmd[None],action[None])[0]
            self.controller.history.last[:]=action
        if self.track is not None and self.track.planner is not None and self.track.planner.extension:
            action=self.track.planner.extend(cmd,action)
            self.controller.history.last[:]=action
        if self.track is not None and self.track.vertical and cmd[0]>.10:
            # Leaky vertical odometry estimates a downward excursion without
            # reading absolute elevation or the terrain height field.
            t=self.track
            v=t.vertical
            amount=np.clip((-t.level-.1*t.zspeed-v["onset"])/.058,0.,1.)
            if amount>0.:
                delta=amount*v["gain"]
                action[1::3]-=.5*delta
                action[2::3]+=delta
                np.clip(action,-1.6,1.6,out=action)
                self.controller.history.last[:]=action
        self.idle=0 if np.any(cmd) else self.idle+1
        if self.brake and self.idle:
            w=min(1.,self.idle/self.brake)
            action+=w*(self.plant.policy.action(raw)-action)
            self.controller.history.last[:]=action
        return cmd,action


class BalancedPlant(FieldDrive):
    """Same terrain, contact, velocity, angle, braking and fall guards as classic."""
    def __init__(self,scene,weights,gain,track=None,brake=0,**params):
        super().__init__(scene,Scheme(kind="balance",current_servo=True),None,**params)
        self.walk=ResidualDrive(self,weights,gain,track,brake)

    def start(self,scene):
        if self.walk.observer is not None:self.walk.observer.reset()
        super().start(scene)

    def step(self,vx,wz,lift=0.):
        result=super().step(vx,wz,lift)
        observer=self.walk.observer
        if self.warming and observer is not None and observer.frames==15:
            # Use the controller's original settling action and sensor sample.
            # No extra physics tick, movement request or terrain query.
            observer.push(self.observe(),self.last_action,np.zeros(3,np.float32))
        return result


class BalanceSurvey(SurveyControl):
    def __init__(self,profile,*,center=0.,caution=0.,minimum=.24,track=None,side=0.,
                 confirm_ground=False,grade=False,approach=0.,finish_speed=.15,
                 steer_damping=0.,path_bias=0.,yaw_filter=1.):
        super().__init__(profile)
        self.center=center
        self.track=track
        self.side=side
        self.caution=caution
        self.risk=0.
        self.minimum=minimum
        self.confirm_ground=confirm_ground
        self.confirmations=0
        self.confirm_stamp=-1.
        self.drop=False
        self.grade=grade
        self.grade_until=-1.
        self.now=0.
        self.approach=approach
        self.finish_speed=finish_speed
        self.steer_damping=steer_damping
        self.path_bias=path_bias
        self.aim=0.
        self.yaw_filter=yaw_filter
        self.filtered_yaw=0.

    def local_lane(self,o):
        """Score short left/right detours from the current depth exposure."""
        d=o["depth"]
        ok=o["valid"]&np.isfinite(d)&(d>=.20)&(d<=4.)
        if o["t"]-o.get("depth_source_t",o["t"])>.12 or self.track is None:
            return 0.
        x,y,z=unproject(d,ok,(o["roll"],o["pitch"],0.)).T
        keep=(x>.34)&(x<1.45)&(abs(y)<.78)
        if keep.sum()<38:return 0.
        x,y,z=x[keep],y[keep],z[keep]
        # Remove the common longitudinal slope. Prefer channels with a
        # continuous profile across both front footholds and low local roll.
        design=np.stack([x-.8,np.ones_like(x)],axis=1)
        model=np.linalg.lstsq(design,z,rcond=None)[0]
        residual=z-design@model
        offsets=np.array([-.25,-.125,0.,.125,.25])
        center=np.clip(.45*o["bearing"],-.16,.16)
        lat=y[:,None]-x[:,None]*(center+offsets)
        side=(lat>0.)
        weight=np.exp(-.5*((abs(lat)-.127)/.103)**2)
        sums=weight.sum(axis=0)
        scaled=weight/(sums+.01)
        relief=(scaled*np.minimum(.16,abs(residual[:,None]))**2).sum(axis=0)**.5
        support=[]
        for which in (side,~side):
            w=weight*which
            support.append((w*residual[:,None]).sum(axis=0)/(w.sum(axis=0)+.01))
        roll=np.abs(support[0]-support[1])
        cross=self.track.cross
        cost=(relief+.40*roll+.045*abs(cross+.9*offsets)+.029*abs(offsets-self.aim)
              +.026*abs(offsets)+.014*np.maximum(0.,.72-sums/max(1.,sums[2])))
        return float(offsets[np.argmin(cost)])

    def drop_suspected(self,x,y,z,near):
        if not super().drop_suspected(x,y,z,near):return False
        # Even after confirmation, every exposure must independently show a
        # continuous surface. Never ignore an unobserved gap based on history.
        return not (self.grade and self.now<self.grade_until and supported_grade(x,y,z))

    def check_ground(self,o):
        """Reinspect a suspected dip while stationary. A confirmed drop never releases."""
        stamp=float(o.get("depth_source_t",o["t"]))
        d=o["depth"]
        ok=o["valid"]&np.isfinite(d)&(d>=.20)&(d<=4.)
        if (self.drop or not 0.<=o["t"]-stamp<=.12 or stamp<=self.confirm_stamp
                or np.mean(ok[-5:,6:18])<.63 or abs(o["roll"])>.17 or abs(o["pitch"])>.24):
            self.confirmations=0
            return
        x,y,z=unproject(d,ok,(o["roll"],o["pitch"],0.)).T
        near=(x>.34)&(x<1.65)&(abs(y)<.37)
        if np.count_nonzero(near&(z<-.325))>=2:
            self.drop=True
        grade=self.grade and supported_grade(x,y,z)
        if self.drop or np.count_nonzero(near)<21 or (not grade and np.any(near&((z<-.22)|(z>.20)))):
            self.confirmations=0
            return
        # Reject an unsupported gap or abrupt step across either leg path.
        for sign in (-1,1):
            front=near&(sign*y>.012)
            prev=None
            for lo,hi in ((.34,.715),(.715,1.02),(1.02,1.38),(1.38,1.65)):
                points=front&(x>=lo)&(x<hi)
                if not points.any():
                    if grade and hi<.76:continue
                    if hi>1.4:continue
                    self.confirmations=0
                    return
                level=float(np.median(z[points]))
                if prev is not None and abs(level-prev)>.134:
                    self.confirmations=0
                    return
                prev=level
        self.confirmations=self.confirmations+1 if stamp-self.confirm_stamp<=.13 else 1
        self.confirm_stamp=stamp
        if self.confirmations>=4:
            self.latch=False
            if grade:self.grade_until=stamp+1.3
            self.confirmations=0
            self.support=0
            self.last_reason="ground_verified"

    def act(self,obs):
        self.now=obs["t"]
        v,w,lift=super().act(obs)
        if self.confirm_ground and self.latch:self.check_ground(obs)
        target=0.
        if self.track is not None:
            self.track.check_time(obs)
            self.track.bearing=obs["bearing"]
            if self.track.preview:self.track.frame=obs
            self.track.distance=obs["distance"]
            self.track.side=0.
            self.track.rough=self.roughness
            if self.track.planner is not None and self.track.synchronized:
                guide=self.track.planner
                target=guide.strength*guide.plan(obs,self.track)
                if v>0.:
                    w=np.clip(w+guide.feed*guide.rate,-.64,.64)
                    v=max(min(v,self.minimum),v-guide.brake*np.clip((guide.risk-.108)*8.,0.,1.))
            elif self.track.planner is not None:
                self.track.planner.target=self.track.planner.lane=self.track.planner.rate=0.
                self.track.planner.scan.points.clear()
                self.track.planner.scan.count=0
            if self.track.mix and not self.track.mix.get("recovery") and v>0.:
                nominal=self.track.mix.get("speed",.42)
                v=nominal+self.track.weight*(v-nominal)
        if v<=0.:
            self.aim=self.filtered_yaw=0.
            return 0.,0.,0.
        if self.track is not None:
            e=(self.track.cross-target)*min(1.,max(0.,obs["distance"]-.5)/2.)
            w=np.clip(w-self.center*(e+.36*self.track.drift),-.64,.64)
            self.track.side=np.clip(-self.side*(e+.64*self.track.drift),-.135,.135)
            if self.path_bias:
                desired=self.local_lane(obs) if self.roughness>.018 and obs["distance"]>1.7 else 0.
                self.aim+=.38*(desired-self.aim)
                w=np.clip(w+self.path_bias*self.aim,-.64,.64)
                self.track.side=np.clip(self.track.side+.24*self.path_bias*self.aim,-.135,.135)
        self.risk=max(.78*self.risk,np.clip((abs(obs["roll"])-.062)*7.,0.,1.),
                      np.clip((self.roughness-.027)*23.,0.,1.))
        if self.track is not None:
            self.risk=max(self.risk,float(np.clip((self.track.recovery-.12)*5.,0.,1.)))
        v=max(min(v,self.minimum),v-self.caution*self.risk)
        if self.steer_damping and self.track is not None:
            # Do not demand full lateral and yaw corrections during a stumble.
            reduction=1.-self.steer_damping*np.clip((self.track.recovery-.084)*7.,0.,1.)
            self.track.side*=reduction
            w*=reduction
        if self.approach and obs["distance"]<self.approach:
            # Approach a goal at low speed while preserving every mandatory
            # stop above. The hold test still sends the usual zero command.
            scale=np.clip((obs["distance"]-.48)/max(.05,self.approach-.48),0.,1.)
            v=min(v,self.finish_speed+scale*max(0.,v-self.finish_speed))
        if self.yaw_filter<1.:
            self.filtered_yaw+=self.yaw_filter*(w-self.filtered_yaw)
            w=self.filtered_yaw
        return float(v),float(w),0.


def build_controller(cfg):
    profile=Survey(cruise=cfg.get("speed",.44),yaw_kp=cfg.get("kp",1.8),
                   yaw_damp=cfg.get("kd",.12))
    track=TrackEstimate(cfg.get("mix"),cfg.get("vertical"),cfg.get("reflex"),cfg.get("guidance"),cfg.get("choice")) if any(
        cfg.get(k) for k in ("center","side","caution","mix","vertical","reflex","guidance","choice","footpath","response","adaptation")) else None
    if cfg.get("response"):track.response=cfg["response"]
    if cfg.get("adaptation"):track.adaptation=cfg["adaptation"]
    if cfg.get("footpath"):
        from footpath import FootPath
        track.planner=FootPath(**cfg['footpath'])
    driver=BalanceSurvey(profile,center=cfg.get("center",0.),caution=cfg.get("caution",0.),
                         track=track,side=cfg.get("side",0.),confirm_ground=cfg.get("confirm_ground",False),
                         grade=cfg.get("grade",False),approach=cfg.get("approach",0.),
                         finish_speed=cfg.get("finish_speed",.15),
                         steer_damping=cfg.get("steer_damping",0.),
                         path_bias=cfg.get("path_bias",0.),yaw_filter=cfg.get("yaw_filter",1.))
    factory=partial(BalancedPlant,weights=ROOT/Path(cfg["weights"]),gain=cfg.get("gain",1.),
                    track=track,brake=cfg.get("brake",0))
    params=tuning(profile)
    if "servo" in cfg:
        # Change only the onset/gain of damping, never the joint limits,
        # effort caps, control rate or integration timestep.
        tune=cfg["servo"]
        if set(tune)!={"brake_at","rate_guard"} or not (
                .25<=tune["brake_at"]<=params["brake_at"] and
                params["rate_guard"]<=tune["rate_guard"]<=5.5):
            raise ValueError("Invalid field damping settings")
        params.update(tune)
    return driver,params,factory
