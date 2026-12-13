"""Extra validation past the last stair; cached starts only for training and model selection."""
import json
from dataclasses import asdict
from pathlib import Path
import math
import numpy as np
from step_predict import Forecast,Preview,OLD,read

BANK=Path("runs/step_bank_q1")
SOURCE=Path(read(OLD)["stairs"])


def limit_ok(s):
    return not s.angle_excess and not s.rate_excess and s.peak_effort<=1.00001


def settle(env,steps=50):
    """Continue at 50 Hz with a deceleration followed by neutral commands.
    Measure independently after the original judge is done; never change its result.
    """
    s=env.sim
    xy0=s.data.qpos[:2].copy()
    state=s.data.xmat[env.trunk].reshape(3,3)
    start=np.clip(np.r_[state[:,:2].T@s.data.qvel[:3],s.data.qvel[5]],
                  [-.15,-.15,-.40],[.44,.15,.40]).astype(np.float32)
    max_travel=peak_angle=0.
    speeds=[]
    did_fall=False
    for i in range(steps):
        cmd=start*max(0.,1-(i+1)/12.)
        q=s.policy.action(s.observe(cmd))
        env.pending_targets.append(q)
        output=env.pending_targets.popleft()
        s.step(command=cmd,action=output)
        if not np.isfinite(s.data.qpos).all() or np.any(s.data.warning.number):
            raise FloatingPointError("Nonfinite roll-out after finish")
        up=float(s.data.xmat[env.trunk,8])
        peak_angle=max(peak_angle,float(np.degrees(np.arccos(np.clip(up,-1.,1.)))))
        max_travel=max(max_travel,float(np.linalg.norm(s.data.qpos[:2]-xy0)))
        speeds.append(float(np.linalg.norm(s.data.qvel[:2])))
        if up<.65 or s.hard_floor or s.data.qpos[2]<.15:
            did_fall=True
            break
    mean_speed=float(np.mean(speeds[-10:]))
    stable=bool(not did_fall and limit_ok(s) and mean_speed<=.14 and up>=.9)
    return dict(stable=stable,tail_fall=did_fall,end_velocity=mean_speed,coast=max_travel,
                max_tilt=peak_angle,limit_pass=limit_ok(s),end_up=up)


class FinishEnv(Forecast):
    """Initialisation from reached poses. Calibration is per-catalog and noise is paired."""
    for_learning=False

    def reset(self,*,seed=None,options=None):
        if seed is not None:
            self.np_random=np.random.default_rng(seed)
            self.offset=int(self.np_random.integers(len(self.rehearsals)))
        saved=self.rehearsals[self.offset%len(self.rehearsals)]
        self.configure(Preview(**saved["plan"]),tuple(saved["bias"]))
        if len(self.simulators)>100:
            self.simulators.clear()
        super().reset()
        self.sim.contact_levels[:]=saved["contact_levels"]
        self.sim.start_limit_audit()
        self.had_stair_contact=saved["body_at_turn"]
        self.begin_exit()
        self.motor_obs=self._observation()
        self.warned=False
        return self.features(),{}

    def step(self,action):
        obs,reward,done,timeout,info=super().step(action)
        if not self.for_learning:
            return obs,reward,done,timeout,info
        s=self.sim
        d=s.data
        up=d.xmat[self.trunk,8]
        xyaw=np.linalg.norm(d.qvel[3:5])
        v=np.linalg.norm(d.qvel[:2])
        extra={}
        # Penalise a dive or excessive body speed without asking for a level trunk on the slope.
        extra["posture"]=-.32*min(2.,max(0.,.938-up)/.11)**2
        extra["angular_rate"]=-.052*min(4.,max(0.,xyaw-1.8))**2
        extra["pace"]=-.25*max(0.,min(3.,(v-.68)/.21))**2
        extra["first_limit"]=-12.*(not limit_ok(s) and not self.warned)
        self.warned |= not limit_ok(s)
        if done or timeout:
            success=info["score"]==30
            result=settle(self) if success else None
            extra["finish_and_stay"]=9.*(success and result["stable"])
            extra["late_failure"]=-32.*(success and (result["tail_fall"] or not result["limit_pass"]))
            extra["coast_error"]=-4.*(success and not result["stable"])
            info["stable_after"]=bool(success and result["stable"])
        info["reward_components"].update(extra)
        return obs,float(reward+sum(extra.values())),done,timeout,info


def recovery_record(env,score):
    return settle(env) if score else dict(stable=False,tail_fall=False)


def summarize_finish(rows):
    return dict(n=len(rows),passed=sum(r["passed"] for r in rows),
                strict=sum(r["strict"] for r in rows),stable=sum(r["strict"] and r["tail"]["stable"] for r in rows),
                fallen=sum(r["fallen"] for r in rows),tail_falls=sum(r["tail"]["tail_fall"] for r in rows),
                violations=sum(r["violations"] for r in rows),timeouts=sum(r["timeout"] for r in rows),
                hard_stable=sum(r["mm"]>=82 and r["strict"] and r["tail"]["stable"] for r in rows),
                high90=sum(r["mm"]==90 and r["strict"] and r["tail"]["stable"] for r in rows),
                body_contacts=sum(r.get("body_contact",False) for r in rows))


def quality(m):
    return (m["stable"]+.25*m["strict"]+.25*m["hard_stable"]-.5*(m["fallen"]+m["tail_falls"])
            -.4*m["violations"]-.15*m["timeouts"])
