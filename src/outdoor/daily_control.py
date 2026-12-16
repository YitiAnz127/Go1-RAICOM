"""Depth and IMU feedback for the existing Go1 navigation and rough gait.

Only the same local observation as the desktop navigator is available here.
No scene ID, friction, geometry, contact force or global position is an input.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from descent_exit import ReturnControl
from outdoor_incline import InclineControl
from go1_ground.policy import project


@dataclass(frozen=True)
class Tuning:
    crossing: bool = False
    coherent_crossing: bool = False
    step_recovery: tuple = ()
    curb_weights: str = ""
    curb_gain: float = 1.
    approach: float = .45
    clearance: float = .61
    brake_range: float = 0.
    approach_cap: float = 0.
    guard_drop: bool = False
    cliff_range: float = 1.95
    hold: float = 0.
    terminal: float = 0.
    turn_age: float = .07
    turn: float = 1.
    yaw_step: float = 2.
    turn_limit: float = .79
    forward_step: float = 1.
    post_margin: float = 0.
    lookahead: float = .76
    post_gain: float = 1.8
    post_yaw: float = .52
    grade: float = 0.
    grade_lift: float = .018
    grade_brace: float = -1.
    grade_damping: float = -1.
    grade_turn: float = 1.
    gains: tuple = ()
    riser_gains: tuple = ()
    climb: float = 0.
    climb_turn: float = 1.
    high_lift: float = .0736
    low_lift: float = 0.

    def __post_init__(self):
        for key,value in vars(self).items():
            if key == "curb_weights":
                if not isinstance(value,str):
                    raise ValueError("Invalid curb weights path")
            elif key == "step_recovery":
                v = np.asarray(value, dtype=float)
                if v.shape != (0,) and (v.shape != (5,) or not np.isfinite(v).all()
                        or (v < [.04,.22,.025,.1,.3]).any() or (v > [.22,.68,.1,1.4,1.5]).any()):
                    raise ValueError("Invalid step recovery profile")
            elif key in ("gains", "riser_gains"):
                data = np.asarray(value, dtype=float)
                if (data.shape not in ((0,), (9,)) or not np.isfinite(data).all()
                        or np.any(np.abs(data)>1.)):
                    raise ValueError(f"Invalid gait correction: {key}")
            elif key in ("crossing","guard_drop","coherent_crossing"):
                if not isinstance(value,bool):
                    raise ValueError(f"Expected a switch: {key}")
            elif not math.isfinite(value):
                raise ValueError(f"Invalid command parameter: {key}")
        if not (0. < self.turn <= 1. and .0 < self.yaw_step <= 2. and .0 < self.curb_gain <= 1.35
                and .0 < self.turn_limit <= 1.1 and .0 < self.forward_step <= 1.
                and .30 <= self.clearance <= 1.5 and .0 <= self.approach_cap <= .25
                and 0. <= self.hold <= .65 and .0 <= self.grade <= .85
                and .0 <= self.climb <= .70 and .0 <= self.terminal <= .40
                and .0 <= self.high_lift <= .10 and .0 <= self.low_lift <= .10
                and .0 <= self.grade_lift <= .05):
            raise ValueError("Motion correction outside the validated input range")


class Passage:
    """Detect an upright moving across the intended path before it fills the image."""
    def __init__(self, params):
        self.cfg = params
        self.history = deque(maxlen=8)
        self.waiting = False
        self.clear_since = None
        self.last_stamp = -1.
        self.range = None

    def track(self, obs, heading, points, cols, valid):
        t = float(obs["t"])
        self.range = None
        stamp = float(obs.get("depth_source_t", t))
        if (stamp <= self.last_stamp or not 0 <= t-stamp <= .25 or
                valid[-4:, 6:18].mean() < .23 or abs(heading) > .78):
            self.clear_since = None
            self.history.clear()
            return self.waiting
        if stamp-self.last_stamp > .18:
            self.history.clear()
            self.clear_since = None
        self.last_stamp = stamp
        x, y, z = points.T
        c, s = math.cos(heading), math.sin(heading)
        f, side = x*c+y*s, y*c-x*s
        tall = (f > .34) & (f < 1.90) & (z > .20) & (z < 1.4)
        centre = tall & (np.abs(side) < .55)
        if centre.any() and valid[-4:,6:18].mean() > .56:
            self.range = float(np.min(f[centre])) - obs.get("speed",0.)*(t-stamp)
        # A solitary noisy pixel cannot establish motion. Require a vertical
        # extent in at least one image column with a height above the floor.
        counts = np.bincount(cols[tall], minlength=valid.shape[1])
        hits = tall & (counts[cols] >= 2) & (z > .245)
        if self.cfg.coherent_crossing and hits.any():
            # A change of the closest return from one narrow chair leg to
            # another can look like a moving object. Retain clusters observed
            # in adjacent columns at similar depth for the motion estimate.
            compatible = np.zeros_like(hits)
            for i in np.flatnonzero(hits):
                compatible[i] = np.any(hits & (abs(cols-cols[i]) == 1) &
                                       (abs(f-f[i]) < .24))
            hits &= compatible
        if hits.any():
            q = np.flatnonzero(hits)[np.argmin(np.abs(side[hits]))]
            edge = abs(side[q])
            forward = float(f[q])
        else:
            edge, forward = math.inf, 0.
        if self.waiting:
            occupied = np.any(tall & (np.abs(side) < .48))
            supported = (valid[-5:, 6:18].mean() >= .53 and
                         np.count_nonzero((f>.40)&(f<1.55)&(abs(side)<.31)&(abs(z)<.12)) >= 8)
            if occupied or not supported:
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = stamp
            elif stamp-self.clear_since >= self.cfg.clearance:
                self.waiting = False
                self.clear_since = None
                self.history.clear()
            return self.waiting
        if edge < self.cfg.approach:
            previous = [(d, u) for ts,d,u in self.history if .21 < stamp-ts < .69
                        and abs(u-forward) < .53 and d < 1.15]
            if sum(d > max(.49, edge+.205) for d, u in previous) >= 2:
                self.waiting = True
                self.clear_since = None
                return True
        self.history.append((stamp, edge, forward))
        return False


class Daily:
    """Use the incumbent's hazard stops and refine its nonzero motion commands."""
    def __init__(self, core, options, plant=None):
        self.core = core
        self.params = options
        self.tracker = Passage(options)
        self.last_reason = ""
        self.previous = None
        self.aux = deque(maxlen=7)
        self.progress = deque(maxlen=6)
        self.release_step = -1.
        self.obstacle_until = -1.
        self.curb_until = -1.
        self.grade_until = -1.
        self.yields = 0
        self.braking = False
        self.post = None
        self.cliff_count = 0
        self.cliff_latched = False
        self.fresh_stamp = -math.inf
        self.plant = plant
        self.defaults = (plant.brace, plant.velocity_damping) if plant is not None else None
        self.gait = None
        self.curb_policy = None
        if options.curb_weights:
            from balance_policy import BalanceController
            from src import ROOT
            if plant is None or not options.climb:
                raise ValueError("Curb residual requires a plant and a forward speed")
            self.curb_policy = BalanceController(plant.policy,ROOT/options.curb_weights,options.curb_gain)
        if options.gains or options.riser_gains or options.hold:
            if plant is None:
                raise ValueError("Grade feedback needs the current robot")
            from daily_gait import GradeFeedback
            self.gait = GradeFeedback(plant.policy, options.gains, options.riser_gains, options.hold)
            plant.policy = self.gait

    def stop(self, reason):
        self.previous = None
        self.braking = False
        self.last_reason = reason
        self.progress.clear()
        self.release_step = -1.
        return 0., 0., 0.

    def passing_angle(self, t, x, y, z):
        """Centre the footprint in a depth-confirmed lane beside a compact post."""
        anchor = self.core
        if not anchor._poses:
            return None
        _,px,py,h,*_ = anchor._poses[-1]
        p = self.params
        c,s = math.cos(h),math.sin(h)
        f, side = x*c-y*s, y*c+x*s
        tall = (f>.34)&(f<2.55)&(z>.235)&(np.abs(side)<1.)
        near = (f>.4)&(f<2.2)&(np.abs(side)<.33)
        drop = (f>.48)&(f<2.55)&(z<-.12)
        if np.any(tall & (side>.11)) and np.any(tall & (side<-.11)):
            self.post = None
            return None
        if (np.count_nonzero(drop & (side>.41))>=3 and np.count_nonzero(drop & (side<-.41))>=3
                and tall.sum()>=4 and np.count_nonzero(near & (abs(z)<.085))>=12
                and not np.any(near & (z<-.11))):
            xh,yh=f[tall]+px,side[tall]+py
            sign = np.sign(np.median(yh))
            edge = np.min(sign*yh)
            if .115 < edge < .53 and np.ptp(xh)<.38 and np.ptp(yh)<.32:
                offset = -sign*np.clip(p.post_margin-edge,.04,.225)
                if self.post is None:
                    self.post = [float(np.median(xh)),offset,t]
                elif abs(self.post[0]-np.median(xh))<.25:
                    self.post[1] += .22*(offset-self.post[1])
                    self.post[2] = t
        if self.post is None:
            return None
        mid,offset,last = self.post
        if t-last>4.5 or px>mid+.44:
            self.post = None
            return None
        desired = math.atan2(offset-py,max(p.lookahead,mid-px-.22))
        return float(np.clip((desired-h)*p.post_gain,-p.post_yaw,p.post_yaw))

    @staticmethod
    def riser(x, y, z, rows):
        corridor = (x>.34)&(x<1.68)&(abs(y)<.24)&(z>-.10)&(z<.158)
        bands = []
        for k in np.unique(rows[corridor])[::-1]:
            group = corridor & (rows == k)
            if group.sum() >= 3:
                bands.append((np.median(x[group]), np.median(z[group])))
        if len(bands) < 4:
            return False
        xx, zz = np.array(bands).T
        return bool(zz[-1]-zz[0] > .068 and zz[-1] > .038 and
                    np.any((np.diff(zz)>.05) & (np.diff(zz)>.34*np.diff(xx))))

    def act(self, obs):
        p, a = self.params, self.core
        if self.plant is not None:
            self.plant.brace, self.plant.velocity_damping = self.defaults
            self.plant.curb_policy = None
        if self.gait is not None:
            self.gait.active = False
            self.gait.holding = self.cliff_latched
        if self.cliff_latched:
            return self.stop("depth_cliff")
        t = float(obs["t"])
        stamp = float(obs.get("depth_source_t", t))
        snapshot = a.avoidance.cells if p.crossing else None
        valid = np.asarray(obs["valid"], bool) & np.isfinite(obs["depth"]) & (obs["depth"]>0)
        if (not 0 <= t-stamp <= .25 or stamp <= self.fresh_stamp) and valid.any():
            # Never let the original detector learn from a stale image, or
            # count it as confirmation that a previously blocked path is clear.
            valid = np.zeros_like(valid)
            obs = dict(obs, valid=valid, depth=np.zeros_like(obs["depth"]), depth_source_t=t)
        if valid.any():
            self.fresh_stamp = stamp
        raw = a.act(obs)
        self.last_reason = a.last_reason
        self.aux.append((t, float(obs["bearing"])))
        if not valid.any() or not 0 <= t-stamp <= .25:
            self.tracker.history.clear()
            self.tracker.clear_since = None
            return self.stop("missing_depth")
        rows, cols = np.nonzero(valid)
        pts = project(obs["depth"], valid, *a._capture_pose_for_reacquire(obs))
        x,y,z = pts.T
        if p.guard_drop and isinstance(a, ReturnControl):
            # A deep discontinuity is different from a downhill ramp. Stop
            # even if the old descent classifier was in its release phase.
            beyond = (x>.48)&(x<p.cliff_range)&(np.abs(y)<.26)&(z<-.33)
            if beyond.sum()>=3 and np.any(y[beyond]<-.025) and np.any(y[beyond]>.025):
                self.cliff_count += 1
                self.cliff_latched = self.cliff_count>=2
                return self.stop("depth_cliff")
            self.cliff_count = 0
        if p.crossing:
            times, bearings = np.array(self.aux).T
            heading = float(np.interp(stamp,times,bearings))
            waiting = self.tracker.waiting
            if self.tracker.track(obs,heading,pts,cols,valid):
                if not waiting:
                    self.yields += 1
                    self.braking = p.brake_range > 0.
                # Do not paint a moving person into the map of fixed posts.
                a.avoidance.cells = snapshot
                # Brake on a long approach. A stop from the underlying navigation,
                # an unknown range or an already halted gait can never be released.
                front = self.tracker.range
                if (self.braking and front is not None and front > p.brake_range
                        and raw[0] > .05 and obs["speed"] > .07 and abs(heading)<.36
                        and raw[2] < .007 and not np.any((x<1.3)&(np.abs(y)<.32)&(z<-.095))):
                    # The static avoidance planner may request a near-spin
                    # around a still-distant moving obstruction. Trade that
                    # rotation for controlled straight-line deceleration.
                    limit = raw[0]
                    if abs(raw[1])>.46 and front>1.35:
                        limit = max(limit,p.approach_cap)
                    v = min(limit, .25, obs["speed"], .95*(front-p.brake_range))
                    if v > .045:
                        self.last_reason = "brake_for_crossing"
                        return float(v), float(np.clip(heading*1.5,-.22,.22)), 0.
                return self.stop("moving_crossing")
        vx,wz,lift = raw
        if not vx and not wz:
            return self.stop(a.last_reason)
        if p.post_margin and t-stamp<.04 and abs(obs["bearing"])<.8:
            target=self.passing_angle(t,x,y,z)
            if target is not None and vx>.035 and lift<.007:
                wz=target
                self.last_reason="depth_passage"
        if self.last_reason == "confirmed_grade":
            self.grade_until = t+.7
            if self.gait is not None and p.gains:
                self.gait.active = True
            if p.grade:
                vx, lift = p.grade, p.grade_lift
                wz *= p.grade_turn
                if self.plant is not None:
                    if p.grade_brace >= 0:
                        self.plant.brace = p.grade_brace
                    if p.grade_damping >= 0:
                        self.plant.velocity_damping = p.grade_damping
        elif vx > .055 and lift > .055 and t > self.grade_until:
            if p.climb and self.riser(x,y,z,rows):
                self.curb_until = t+4.2
            if p.climb and t < self.curb_until:
                vx,lift = p.climb, p.high_lift
                wz *= p.climb_turn
                if self.gait is not None and p.riser_gains:
                    self.gait.active = "curb"
                if self.curb_policy is not None:
                    self.plant.curb_policy = self.curb_policy
                self.last_reason = "riser_support"
            elif p.low_lift:
                lift = min(lift,p.low_lift)
        if p.step_recovery:
            threshold, speed, height, yaw_gain, duration = p.step_recovery
            if vx > .22 and lift > .055 and t > self.grade_until and t-stamp <= .15:
                self.progress.append((t, float(obs["distance"])))
                dt = t-self.progress[0][0]
                if (.45 <= dt <= .56 and -.26 < obs["pitch"] < -.035 and
                        abs(obs["roll"]) < .20 and abs(obs["bearing"]) < .27 and
                        (self.progress[0][1]-obs["distance"]) / dt < threshold):
                    self.release_step = t+duration
                if t < self.release_step:
                    vx, lift = speed, height
                    wz *= yaw_gain
                    self.last_reason = "step_recovery"
            else:
                self.progress.clear()
                self.release_step = -1.
        if (p.turn < 1. or p.yaw_step < 1.6) and t-stamp <= p.turn_age:
            obstacle = (x>.3)&(x<2.)&(abs(y)<1.)&(z>.22+.03*x)
            if obstacle.sum() >= 2:
                self.obstacle_until = t+1.45
            if t < self.obstacle_until and lift < .007:
                if self.previous is not None and 0 < t-self.previous[0] <= .14:
                    _,v,w = self.previous
                    wz = w + np.clip((wz-w)*p.turn, -p.yaw_step, p.yaw_step)
                    vx = min(vx,v+p.forward_step)
                wz = np.clip(wz,-p.turn_limit,p.turn_limit)
        if p.terminal and obs["distance"]<.74 and abs(wz)<.35 and lift<.03:
            vx = min(vx, p.terminal+1.1*max(0.,obs["distance"]-.39))
        self.previous = t, float(vx), float(wz)
        return float(vx),float(wz),float(lift)


def controller(model, profile, long_route=False, config=None, *, plant=None):
    base = (ReturnControl if long_route else InclineControl)(model, "learned", profile)
    if not config:
        return base
    return Daily(base, Tuning(**config), plant)
