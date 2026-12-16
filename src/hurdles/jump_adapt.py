"""Causal, 50 Hz Go1 hurdle control for the MuJoCo competition segment.

Input is the released 48-vector (IMU, estimated velocity, joint encoders,
previous action and command), a biased local obstacle registration and the
actuator queue length. There is no scene/seed, payload or friction input.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import cos, isfinite, sin, sqrt
import numpy as np
from src import ROOT


@dataclass(frozen=True)
class Flight:
    speed: float = 1.03
    distance: float = .372
    velocity_lead: float = .13
    lag_lead: float = .015
    height_lead: float = 0.
    crouch: int = 6
    crouch_hip: float = 1.24
    crouch_knee: float = -2.31
    thrust: int = 9
    hip: float = 1.12
    knee: float = -.9
    pitch_bias: float = .17
    rear_delay: float = 0.
    pitch: float = 0.
    gyro: float = 0.
    roll: float = 0.
    early: int = 1
    front_lift: float = .15
    fold: int = 6
    fold_angle: float = 1.09
    fold_knee: float = -2.19
    sweep: float = .0
    rear_lift: float = .26
    rear_sweep: float = 0.
    land: float = .23
    land_lead: float = .075
    land_roll: float = 0.
    phase_gain: float = 0.
    phase_offset: float = 0.
    vertical_lead: float = 0.
    windup: float = 0.
    roll_launch: float = 0.
    stride: float = 0.
    low_speed_bias: float = 0.
    rear_hold: float = 0.
    recover: float = 0.
    fore_hold: float = 0.
    landing_stride: float = 0.
    rate_damp: float = 0.
    crouch_ramp: float = 0.
    use_limits: bool = False
    short_flight: float = 0.
    shoulder: float = 0.
    body_rate: float = 0.
    sweep_rate: float = 0.
    lift_rate: float = 0.
    brake_turn: float = 0.

    def __post_init__(self):
        if not all(isfinite(v) for v in vars(self).values()):
            raise ValueError("Nonfinite jump control parameter")
        if not 0. < self.speed <= 1.32 or min(self.crouch,self.thrust,self.fold) < 1:
            raise ValueError("Invalid approach speed or jump timing")


@dataclass(frozen=True)
class Catch:
    """Mid-air hind clearance followed by a yielding, pitch-regulated touchdown."""
    strength: float
    start: float
    duration: float
    knee: float
    rear_knee: float
    compression: float
    front: float
    rear: float
    sweep: float
    pitch: float
    roll: float
    lead: float
    balance: float
    damping: float
    width: float
    rolling: float = 0.
    support: float = 0.
    threshold: float = .12
    prediction: float = .05
    support_start: float = 2.
    stance_hip: float = .52
    stance_knee: float = -1.57
    hind_hip: float = 1.02
    hind_knee: float = -2.04
    cutoff: float = 0.

    def __post_init__(self):
        if not all(isfinite(v) for v in vars(self).values()):
            raise ValueError("Nonfinite landing parameter")
        if self.duration<=0 or not 0<=self.rolling<=.91 or not all(
                0<=k<=1. for k in (self.strength,self.support,self.cutoff)):
            raise ValueError("Invalid landing timing, speed or feedback blending")

    def adjust(self, q, x, default, t, pitch, gyro, roll):
        # Preserve support through the transition back to the running policy.
        # A low-grip landing can look steady at first, then pitch forward on braking.
        risk = bound((pitch+self.prediction*gyro-self.threshold)/.15,0.,1.)
        if self.support and t >= self.support_start:
            alpha = self.support*risk*bound((t-self.support_start+1.)*.45,0.,1.)
            q[:2,1] += alpha*(self.stance_hip-q[:2,1])
            q[:2,2] += alpha*(self.stance_knee-q[:2,2])
            q[2:,1] += alpha*(self.hind_hip-q[2:,1])
            q[2:,2] += alpha*(self.hind_knee-q[2:,2])
        u = t-self.start
        if u<0 or u>=self.duration:
            return
        ratio = self.strength*min(1.,.58*(u+1.),(self.duration-u)*.24)*(1.-self.cutoff*risk)
        lean = bound(pitch+self.lead*gyro,-.36,.36)
        shift = bound(self.pitch*lean,-.30,.30)
        bank = bound(self.roll*roll,-.20,.20)
        reach = bound(self.balance*max(0.,lean),0.,.4)
        # Bring the forefeet forward before contact, then sweep the feet back.
        # Plan through actuator delay; do not use contact time from the simulator.
        sweep = bound((t-3.)*self.sweep,-.19,.21)
        knee = self.knee + self.compression*bound((t-2.)*.22,0.,1.)
        target = default.reshape(4,3).copy()
        target[:,2] = (knee+shift+bank,knee+shift-bank,
                       knee-shift+bank+self.rear_knee,knee-shift-bank+self.rear_knee)
        target[:2,1] = -.5*target[:2,2] - self.front - reach + sweep
        target[2:,1] = -.5*target[2:,2] - self.rear + sweep
        target[::2,0] -= self.width
        target[1::2,0] += self.width
        target -= self.damping*np.clip(x[21:33].reshape(4,3),-14.,14.)
        q += ratio*(target-q)


def bound(x, lo, hi):
    return min(hi, max(lo, x))


def touchdown_ticks(x, default):
    """Ballistic compression time from leg reach and velocity, in control ticks.

    The obstacle course has level ground before each bar. Use the lowest toe as
    the stance estimate and remove the local IMU lever-arm velocity. Remain
    bounded during the short flight phase of a running trot.
    """
    gx, gy, gz = map(float, x[6:9])
    wx, wy, wz = map(float, x[3:6])
    vx = float(x[0]) + .00617*wy - .06659*wz
    vy = float(x[1]) + .01592*wz - .00617*wx
    vz = float(x[2]) + .06659*wx - .01592*wy
    vertical = bound(-(vx*gx + vy*gy + vz*gz), -.45, .45)
    height = .27
    for leg, (hip, thigh, knee) in enumerate((x[9:21]+default).reshape(4, 3)):
        side = 1. if leg%2 else -1.
        torso_x = .1881 if leg < 2 else -.1881
        px = torso_x - .213*(sin(thigh)+sin(thigh+knee))
        leg_z = -.213*(cos(thigh)+cos(thigh+knee))
        py = side*(.04675+.08*cos(hip))-sin(hip)*leg_z
        pz = side*.08*sin(hip)+cos(hip)*leg_z
        height = max(height, gx*px+gy*py+gz*pz+.021)
    flight = (vertical + sqrt(vertical**2+19.62*(height-.218)))/9.81
    return bound(flight/.02-.65, 3.5, 8.)


def stride_sample(x, default):
    """Kinematic proxy for slip. No MuJoCo contacts, normals, forces, or terrain labels."""
    q = (x[9:21]+default).reshape(4,3)
    qd = x[21:33].reshape(4,3)
    wx, wy, wz = map(float,x[3:6])
    gx, gy, gz = map(float,x[6:9])
    body_x = x[0] + .00617*wy - .06659*wz
    lower = []
    for i,(a,t,k) in enumerate(q):
        side = 1. if i%2 else -1.
        fx = (.1881 if i<2 else -.1881)-.213*(sin(t)+sin(t+k))
        length = .213*(cos(t)+cos(t+k))
        fy = side*(.04675+.08*cos(a))+length*sin(a)
        fz = side*.08*sin(a)-length*cos(a)
        vx = body_x+wy*fz-wz*fy-length*qd[i,1]-.213*cos(t+k)*qd[i,2]
        lower.append((gx*fx+gy*fy+gz*fz, vx))
    lower.sort(reverse=True)
    return [*x[:8], lower[0][0], lower[0][1], lower[1][1], lower[0][0]-lower[1][0]]


def encode(history, default, gap, height, lateral, yaw, delay, vx):
    """Include the recent gait phase, launch error and previous acceleration window."""
    a = np.asarray([stride_sample(x, default) for x in history])
    latest = history[-1]
    return np.concatenate((
        [gap, height, lateral, yaw, delay, vx, len(history), touchdown_ticks(latest,default)],
        latest[:45], a[-1,8:], a[max(0,len(a)-3)], a[max(0,len(a)-6)],
        a[-8:].mean(0), a[-8:].std(0), a.mean(0), a.std(0),
        a[:10].mean(0), a[:10].std(0)
    )).astype(np.float32)


@lru_cache(maxsize=4)
def load_weights(path):
    with np.load(path,allow_pickle=False) as data:
        layers = {name:data[name] for name in data.files}
    if any(not np.isfinite(value).all() for value in layers.values()) or np.any(layers["scale"]<=0):
        raise ValueError("Invalid jump selector parameters")
    return layers


class Bank:
    def __init__(self, plans, weights, utility, landing=None):
        self.plans = plans
        self.weights = weights
        self.utility = np.asarray(utility,np.float32)
        self.landing = landing
        if len({p.speed for p in plans}) != 1:
            raise ValueError("Branch comparison requires a common running command")
        if len({p.use_limits for p in plans}) != 1:
            raise ValueError("Inconsistent joint target limits")
        if weights is not None:
            if self.utility.shape!=(5,) or not np.isfinite(self.utility).all():
                raise ValueError("Invalid jump outcome utility")
            count = weights["w0"].shape[0]
            inputs = 153
            if count<1 or weights["mean"].shape!=(inputs,) or weights["scale"].shape!=(inputs,):
                raise ValueError("Invalid jump feature shape")
            for layer in range(3):
                w,b=weights[f"w{layer}"],weights[f"b{layer}"]
                if w.ndim!=3 or w.shape[0]!=count or w.shape[2]!=inputs or w.shape[:2]!=b.shape:
                    raise ValueError("Invalid jump selector dimensions")
                inputs=w.shape[1]
            if inputs!=len(plans)*len(self.utility):
                raise ValueError("Invalid jump selector output channels")

    def choose(self,x):
        w = self.weights
        z = np.clip((x-w["mean"])/w["scale"],-5.,5.)
        for i in range(2):
            z = np.tanh(np.matmul(w[f"w{i}"], z[...,None])[...,0] + w[f"b{i}"])
        logits = np.matmul(w["w2"],z[...,None])[...,0]+w["b2"]
        pred = 1./(1.+np.exp(-np.clip(logits,-40.,40.)))
        return int(np.argmax(pred.mean(axis=0).reshape(len(self.plans),-1) @ self.utility))


def strategy(config):
    if "plans" not in config:
        return Flight(**config["params"])
    return Bank([Flight(**p) for p in config["plans"]],
                load_weights(ROOT/config["weights"]),config["utility"],
                Catch(**config["landing"]) if "landing" in config else None)


class Jump:
    """Switch from running gait into a closed-loop jump and back into walking."""

    def __init__(self, policy, plan, delay):
        self.policy = policy
        self.bank = plan if isinstance(plan,Bank) else None
        self.plan = plan.plans[0] if self.bank else plan
        self.history = []
        self.selected = None
        self.delay = delay
        self.default = np.asarray(policy.spec["default_pose"], np.float32)
        self.scale = float(policy.spec["control"]["action_scale"])
        self.tick = -1
        self.vx = 0.
        self.trigger = None
        self.trigger_velocity = None
        self.trigger_range = None
        self.compression = self.plan.crouch
        self.fraction = 1.
        self.clipped = 0
        if self.plan.use_limits:
            from go1_limits import hardware
            hw = hardware()
            self.bounds = np.asarray(hw["training_command_limits_rad"],np.float32).reshape(4,3,2)
            self.rate = np.asarray(hw["velocity_limits_rad_s"],np.float32)

    def action(self, x, gap, height, lateral, yaw):
        if x.shape!=(48,) or not np.isfinite(x).all() or not all(
                isfinite(v) for v in (gap,height,lateral,yaw)):
            raise ValueError("Invalid jump observation")
        self.vx += .4 * (float(x[0]) - self.vx)
        ready = True
        if self.bank and self.selected is None:
            self.history.append(x.copy())
            if gap <= .49:
                self.features = encode(self.history,self.default,gap,height,lateral,yaw,self.delay,self.vx)
                self.selected = self.bank.choose(self.features)
                self.plan = self.bank.plans[self.selected]
            else:
                ready = False
        p = self.plan
        if self.tick < 0 and ready:
            # Predict distance at actuation from the running speed and known queue.
            lead = p.velocity_lead * (self.vx - .9) + p.lag_lead * self.delay
            if p.phase_gain or p.phase_offset or p.vertical_lead:
                predicted = touchdown_ticks(x, self.default)
                lead += p.vertical_lead * (predicted-p.crouch)*.02*self.vx
                compression = bound(p.crouch+p.phase_offset+p.phase_gain*(predicted-p.crouch),3.5,8.)
                self.compression = int(compression)
                self.fraction = 1.-(compression-self.compression)
            threshold = bound(p.distance + lead + p.height_lead * (height - .07), .29, .54)
            if gap <= threshold:
                self.tick = 0
                self.trigger = threshold
                self.trigger_velocity = self.vx
                self.trigger_range = gap
        elif self.tick >= 0:
            self.tick += 1
        speed = p.speed if self.tick < 0 else min(.91, max(0., 1.85 * (gap + .66)))
        landing = self.bank.landing if self.bank else None
        if landing and self.tick>=0:
            speed = max(landing.rolling,speed)
        cmd = np.array([speed, bound(-1.85*(lateral*cos(yaw)+(gap+.66)*sin(yaw)), -.28, .28),
                        bound(-2.45*yaw, -.79, .79)], np.float32)
        x = x.copy()
        x[45:48] = cmd
        start = self.compression
        push = start + p.thrust + int(self.fraction < .5)
        tuck = push + p.fold
        step = self.tick
        if step < 0 or (step >= tuck+21 and (not landing or not landing.support)):
            return cmd, self.policy.action(x)
        # +pitch means nose down. +roll means left side up.
        pitch, gyro = float(x[6]), float(x[4])
        roll = -float(x[7]) + .045*float(x[3])
        q = self.default.reshape(4, 3).copy()
        front = rear = side = 0.
        if step < start:
            q[:, 1] = p.crouch_hip
            q[:, 2] = p.crouch_knee
            q[:2, 1] += p.windup
            q[2:, 1] -= p.windup
            side = bound(p.roll_launch*roll, -.11, .11)
            if not step and p.crouch_ramp:
                current = (x[9:21]+self.default).reshape(4,3)
                q += p.crouch_ramp*(current-q)
        elif step < push:
            offset = bound(p.low_speed_bias*(1.0-self.trigger_velocity), -.11, .11)
            q[:2, 1] = p.hip+p.pitch_bias+offset
            q[2:, 1] = p.hip-p.pitch_bias-offset
            q[:, 2] = p.knee
            if step == start:
                if self.fraction != 1.:
                    q[:, 1] += (1.-self.fraction)*(p.crouch_hip-q[:, 1])
                    q[:, 2] += (1.-self.fraction)*(p.crouch_knee-q[:, 2])
                q[2:, 1] += p.rear_delay*(p.crouch_hip-q[2:, 1])
                q[2:, 2] += p.rear_delay*(p.crouch_knee-q[2:, 2])
            if step < start + 5:
                delta = bound(p.pitch*pitch+p.gyro*gyro, -.22, .22)
                front -= delta
                rear += delta
                side = bound(p.roll*roll, -.15, .15)
                # Foot placement feedback while the front and rear pairs are loaded.
                if p.body_rate:
                    correction = bound(p.body_rate*(pitch+.048*gyro), -.22, .22)
                    q[:2,1] -= correction
                    q[2:,1] += correction
            if step >= push-p.early:
                front += p.front_lift * min(1., (step-push+p.early+1)/3.)
        elif step < tuck:
            q[:, 1] = p.fold_angle
            q[:, 2] = p.fold_knee
            front = p.front_lift*.32
            q[:2, 1] += p.sweep
            front += p.fore_hold
            if p.sweep_rate or p.lift_rate:
                lead = bound(pitch+.050*gyro,-.25,.25)
                q[:2,1] += bound(p.sweep_rate*lead,-.20,.20)
                front += bound(p.lift_rate*lead,-.16,.16)
        elif step >= tuck+21:
            q[:, :] = (self.default + self.scale*self.policy.action(x)).reshape(4, 3)
        else:
            q[:, :] = (self.default + self.scale*self.policy.action(x)).reshape(4, 3)
            if step < tuck+6:
                blend = (step-tuck+1)/6.
                q[:, 1] = 1.06 + blend*(q[:, 1]-1.06)
                q[:, 2] = -2.06 + blend*(q[:, 2]+2.06)
                q[:, 0] = self.default[::3]+blend*(q[:, 0]-self.default[::3])
            delta = bound(p.land*(pitch+p.land_lead*gyro), -.15, .15)
            if step < tuck+7:
                q[:2, 1] -= bound(p.landing_stride+p.stride*(pitch+p.land_lead*gyro), -.20, .44)
            front -= delta
            rear += delta
            side = bound(p.land_roll*roll, -.15, .15)
        if push+2 <= step < tuck+1:
            rear += p.rear_lift
            q[2:, 1] -= p.rear_sweep
        elif tuck+1 <= step < tuck+6 and p.rear_hold:
            # Keep the folded hind shanks clear through the descent to the landing.
            u = bound(1.-(step-tuck-1)/p.rear_hold,0.,1.)
            rear += p.recover*u
            q[2:,1] -= p.rear_sweep*u
        if tuck <= step < tuck+10:
            if p.short_flight or p.shoulder:
                need = bound((gap+.30-.055*self.vx)/.15,0.,1.)
                rear += p.short_flight*need
                q[2:,1] -= p.shoulder*need
            if p.brake_turn:
                q[:2,1] -= bound(p.brake_turn*max(0.,pitch+.07*gyro-.10),0.,.38)
        shift = np.array((front-side, front+side, rear-side, rear+side), np.float32)
        q[:, 1] += shift
        q[:, 2] -= 2*shift
        if landing:
            landing.adjust(q,x,self.default,step-tuck+self.delay,pitch,gyro,roll)
        if p.use_limits:
            if p.rate_damp:
                v = x[21:33]/self.rate
                q -= (p.rate_damp*(v-np.clip(v,-.60,.60))).reshape(4,3)
            bounded = np.clip(q,self.bounds[:,:,0],self.bounds[:,:,1])
            self.clipped += int(np.count_nonzero(q != bounded))
            q = bounded
        action = (q.ravel()-self.default) / self.scale
        return cmd, np.clip(action, -2., 2.)
