"""Causal trim for the existing low-speed and omnidirectional walking modes."""
from dataclasses import dataclass
import numpy as np
from inspection_env import COMMAND_LIMIT,RESIDUAL_LIMIT,ROOT


@dataclass(frozen=True)
class Trim:
    proportional:float=0.
    lateral:float=0.
    yaw:float=0.
    integral:float=0.
    gain:float=1.
    turn:float=1.
    shift:float=1.
    filter:float=.195
    brake:float=0.


class Straight:
    """Hold the heading selected by the operator between turn commands."""
    def __init__(self):
        self.heading=None
        self.cross=0.

    def correct(self,sim,body,vx,wz):
        if abs(wz)>1.e-7 or vx<=.01:
            self.heading=None
            self.cross=0.
            return wz
        # Yaw and local velocimeter are simulated navigation measurements.
        R=sim.data.xmat[body].reshape(3,3)
        yaw=np.arctan2(R[1,0],R[0,0])
        if self.heading is None:
            self.heading=yaw
        error=(self.heading-yaw+np.pi)%(2*np.pi)-np.pi
        obs=sim.observe((vx,0.,0.))
        forward=obs[0]+.00617*obs[4]-.06659*obs[5]
        lateral=obs[1]+.01592*obs[5]-.00617*obs[3]
        drift=np.cos(error)*lateral-np.sin(error)*forward
        self.cross=np.clip(self.cross+.02*drift,-.18,.18)
        return float(np.clip(2.45*error-1.65*self.cross,-.32,.32))


class CommandTracker:
    """Correct accumulated translation and heading errors within a held command.

    Displacement is estimated from the body velocimeter, including its lever
    arm. No absolute position, route, future command or seed is available.
    """
    def __init__(self, position=1.15, heading=2.55, limit=.064, fade=.998):
        self.position=position
        self.heading=heading
        self.limit=limit
        self.fade=fade
        self.last=None
        self.yaw=0.
        self.error=np.zeros(2)

    def correct(self,sim,body,goal):
        R=sim.data.xmat[body].reshape(3,3)
        yaw=np.arctan2(R[1,0],R[0,0])
        if not np.any(goal):
            self.last=None
            self.error.fill(0.)
            return goal.copy()
        if self.last is None or not np.array_equal(goal,self.last):
            self.last=goal.copy()
            self.yaw=yaw
            self.error.fill(0.)
        else:
            x=sim.observe(goal)
            # Express the previous tracking error in the new target frame.
            a=.02*goal[2]
            self.yaw+=a
            c,s=np.cos(a),np.sin(a)
            self.error[:]=self.fade*np.array([c*self.error[0]+s*self.error[1],
                                              c*self.error[1]-s*self.error[0]])
            b=yaw-self.yaw
            f=x[0]+.00617*x[4]-.06659*x[5]
            l=x[1]-.00617*x[3]+.01592*x[5]
            c,s=np.cos(b),np.sin(b)
            self.error+=.02*(goal[:2]-[c*f-s*l,s*f+c*l])
            np.clip(self.error,-self.limit,self.limit,out=self.error)
        delta=(self.yaw-yaw+np.pi)%(2*np.pi)-np.pi
        c,s=np.cos(delta),np.sin(delta)
        f,l=goal[:2]+self.position*self.error
        cmd=np.array([c*f-s*l,s*f+c*l,goal[2]+np.clip(delta*self.heading,-.24,.24)])
        return np.clip(cmd,-COMMAND_LIMIT,COMMAND_LIMIT).astype(np.float32)


class Operator:
    """Use the same command mapping during the benchmark and in the player."""
    def __init__(self,sim,gains,config,*,omni,trim=None,residual=None):
        self.omni=omni
        self.gains=gains
        self.p=trim
        self.sim=sim
        self.body=sim.model.body("trunk").id
        self.last=np.zeros(3,np.float32)
        self.prev=np.zeros(3)
        self.measured=np.zeros(3)
        self.integral=np.zeros(3)
        self.first=True
        self.straight=Straight()
        self.residual=None
        self.tracker=None
        sim.start_limit_audit()
        if residual:
            from balance_policy import BalanceController
            self.residual=BalanceController(sim.policy,ROOT/residual["weights"],residual.get("gain",1.))
            self.align=residual.get("align",not omni)
            if residual.get("tracking") is not None:
                self.tracker=CommandTracker(**residual["tracking"])
        elif omni:
            with np.load(ROOT/config["weights"],allow_pickle=False) as f:
                self.layers=[(f[f"w{i}"],f[f"b{i}"]) for i in range(3)]
        sim.configure_servo(config["servo"])

    def corrected(self,goal):
        p=self.p
        x=self.sim.observe(goal)
        # Remove the IMU velocity component due to rotational motion.
        v=np.array([x[0]+.00617*x[4]-.06659*x[5],
                    x[1]-.00617*x[3]+.01592*x[5],x[5]])
        if self.first:
            self.measured[:]=v
            self.first=False
        self.measured+=p.filter*(v-self.measured)
        self.integral[abs(goal-self.prev)>.025]=0.
        self.prev[:]=goal
        if not np.any(goal):
            self.integral.fill(0.)
            return goal.copy()
        error=goal-self.measured
        self.integral=np.clip(.988*self.integral+.02*error,-.065,.065)
        out=(goal*[p.gain,p.shift,p.turn]+error*[p.proportional,p.lateral,p.yaw]+
             p.integral*self.integral*[1.,1.,1.7])
        if not self.omni:out[1]=0.
        return np.clip(out,-COMMAND_LIMIT,COMMAND_LIMIT).astype(np.float32)

    def step(self,target):
        sim=self.sim
        goal=np.asarray(target,np.float32 if self.omni else np.float64)
        if goal.shape!=(3,) or not np.isfinite(goal).all():raise ValueError("Invalid Go1 command")
        cmd=goal if self.p is None else self.corrected(goal)
        if self.residual is not None:
            cmd=cmd.copy()
            if self.tracker is not None:
                cmd=self.tracker.correct(sim,self.body,goal)
            elif self.align and abs(goal[1])<1.e-7:
                cmd[2]=self.straight.correct(sim,self.body,float(goal[0]),float(goal[2]))
            elif self.align:
                self.straight.heading=None
                self.straight.cross=0.
            action=self.residual.step(sim.observe(cmd),cmd)
            sim.step(command=cmd,action=action)
            return
        if self.omni:
            x=np.concatenate((sim.observe(cmd),self.last))
            for w,b in self.layers[:-1]:x=np.tanh(w@x+b)
            w,b=self.layers[-1]
            self.last[:]=np.clip(w@x+b,-1.,1.)
            factor=1. if np.any(goal) else .6*(1.-(self.p.brake if self.p else 0.))
            adjusted=np.clip(cmd+factor*RESIDUAL_LIMIT*self.last,-COMMAND_LIMIT,COMMAND_LIMIT)
            sim.step(command=adjusted)
        else:
            measured=float(sim.data.xmat[self.body].reshape(3,3)[:,0]@sim.data.qvel[:3])
            # A trim correcting measured yaw must not disable straight-line hold.
            yaw=self.straight.correct(sim,self.body,float(goal[0]),float(goal[2]))
            if abs(goal[2])>1.e-7:
                yaw=float(cmd[2])
            adjusted,offset=self.gains.command(float(cmd[0]),yaw,measured)
            if not np.any(goal) and self.p:offset*=1.-self.p.brake
            action=sim.policy.action(sim.observe(adjusted))
            action[1::3]+=offset
            sim.step(command=adjusted,action=np.clip(action,-1.,1.))
