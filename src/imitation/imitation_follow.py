"""Train and replay a COCO-17 gesture controller. Offline and MuJoCo only.

The fitted scalar is squat amplitude, not a human action class. Lateral arm
reach and alternating ankle cadence drive bounded turn and advance commands.
For external frames supply seconds and persistent IDs to Follow.update().
No simulator state or reference label is available to the mapper.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np

from gesture_go1 import Command, PoseMapper, GestureRobot, PROFILES, synthetic_pose, evaluate, write_trace


def reference(angle):
    return np.clip((2 * angle - np.deg2rad(15)) / np.deg2rad(85), 0, .91)


def measure(xy):
    """Translation, roll and scale invariant leg length, angle, asymmetry and arm reach."""
    shoulder = xy[..., 5:7, :].mean(axis=-2)
    axis = xy[..., 11:13, :].mean(axis=-2) - shoulder
    length = np.maximum(np.linalg.norm(axis, axis=-1), 1e-6)
    down = axis / length[..., None]
    right = down[..., ::-1] * [1., -1.]
    thigh = xy[..., 13:15, :] - xy[..., 11:13, :]
    shin = xy[..., 15:17, :] - xy[..., 13:15, :]
    den = np.maximum(np.linalg.norm(thigh, axis=-1) * np.linalg.norm(shin, axis=-1), 1e-6)
    angle = np.arccos(np.clip((thigh * shin).sum(axis=-1) / den, -1., 1.))
    leg = np.linalg.norm(thigh + shin, axis=-1) / length[..., None]
    vertical = ((xy[..., 15, :] - xy[..., 16, :]) * down).sum(axis=-1) / length
    wrists = xy[..., 9:11, :] - shoulder[..., None, :]
    arm_raise = xy[..., 9:11,:] - xy[..., 5:7,:]
    torso = np.linalg.norm(xy[..., 11:13,:]-xy[..., 5:7,:],axis=-1)
    arms = -(arm_raise * down[..., None, :]).sum(axis=-1) / np.maximum(torso,1e-6)
    side = (wrists * right[..., None, :]).sum(axis=-1) / length[..., None]
    return leg, angle, vertical, arms, side


def features(leg, angle, neutral):
    contraction = 1. - leg / np.maximum(neutral, .3)
    return np.stack((contraction.min(axis=-1), contraction.max(axis=-1),
                     angle.min(axis=-1), angle.max(axis=-1)), axis=-1)


def project(angle, lift, reach, size, yaw, pitch, roll, distance, noise, rng):
    """Pinhole projection of an approximate articulated person, in torso units.
    Y points down. Equal and opposite thigh and shin rotation keep ankles fixed
    during a squat. Fore-aft orientation changes the observed bend angle.
    """
    n = len(angle)
    p = np.zeros((n, 17, 3))
    for j, sign in enumerate((1, -1)):
        p[:, 5+j, 0] = sign*.34
        p[:, 5+j, 1] = -1
        p[:, 7+j, 0] = sign*.44
        p[:, 7+j, 1] = np.where(reach[:, j] > 0, -1.14, -.5)
        p[:, 9+j, 0] = sign*.52
        p[:, 9+j, 1] = np.where(reach[:, j] > 0, -1-reach[:, j], -.05)
        p[:, [11+j, 13+j, 15+j], 0] = sign*.19
        raised = np.maximum(lift * sign, 0)
        p[:, 13+j, 1] = size * np.cos(angle) - .4 * raised
        p[:, 13+j, 2] = size * np.sin(angle) + .55 * raised
        p[:, 15+j, 1] = 2 * size * np.cos(angle) - raised
    p[:, :5, 1] = -1.32
    p[:, :, 1] -= (2 * size * np.cos(angle))[:, None]
    # Camera near floor, observing a standing person.
    x, y, z = np.moveaxis(p, -1, 0)
    x, z = (x*np.cos(yaw[:, None]) + z*np.sin(yaw[:, None]),
            z*np.cos(yaw[:, None]) - x*np.sin(yaw[:, None]))
    y = y + .68
    d = distance[:, None] - z
    y, d = (y*np.cos(pitch[:, None]) + d*np.sin(pitch[:, None]),
            d*np.cos(pitch[:, None]) - y*np.sin(pitch[:, None]))
    x, y = x/d, y/d
    c, s = np.cos(roll[:, None]), np.sin(roll[:, None])
    xy = 490*np.stack((x*c-y*s, x*s+y*c), axis=-1) + [320., 240.]
    xy += rng.normal(size=xy.shape) * noise[:, None, None]
    return xy


def sample(seed, n):
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    size = rng.uniform(.72, .96, n)
    yaw = rng.uniform(-.83, .83, n)
    pitch = rng.uniform(.12, .29, n)
    dist = rng.uniform(3.8, 7.2, n)
    noise = rng.uniform(.5, 2., n)
    arms = np.zeros((n, 2))
    base = project(z, z, arms, size, yaw, pitch, z, dist, noise*.3, rng)
    kind = rng.integers(0, 5, n)
    angle = np.where(kind < 3, rng.uniform(0, .86, n), 0)
    lift = np.where(kind == 3, rng.uniform(-.45, .45, n), 0)
    p = project(angle, lift, arms, size, yaw, pitch+rng.uniform(-.05, .05, n),
                rng.uniform(-.25, .25, n), dist+rng.uniform(-.32, .32, n), noise, rng)
    leg, bend = measure(p)[:2]
    return features(leg, bend, measure(base)[0]), reference(angle)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit(out, samples):
    x, y = sample(82011, samples)
    vx, vy = sample(82012, samples//5)
    mean, std = x.mean(axis=0), x.std(axis=0)
    rng = np.random.default_rng(82013)
    w = rng.normal(size=(x.shape[1], 96)) * .7
    bias = rng.normal(size=96)
    def hidden(v):
        return np.column_stack((np.ones(len(v)), np.tanh((v-mean)/std @ w+bias)))
    h, vh = hidden(x), hidden(vx)
    gram = h.T @ h
    rhs = h.T @ y
    scores = []
    candidates = []
    for penalty in (.005, .1, 1., 10.):
        coeff = np.linalg.solve(gram + penalty*np.eye(len(rhs)), rhs)
        err = abs(np.clip(vh @ coeff, 0, .91) - vy)
        candidates.append(coeff)
        scores.append(dict(ridge=penalty, val_mae=float(err.mean()), val_p95=float(np.quantile(err,.95))))
    winner = min(range(len(scores)), key=lambda i:scores[i]["val_mae"])
    np.savez(out/"squat.npz", mean=mean, std=std, w=w, bias=bias, coeff=candidates[winner])
    save(out/"training.json", dict(training=samples, validation=len(vy), seeds=[82011,82012,82013],
                                  candidates=scores, winner=winner))


class Follow(PoseMapper):
    """A calibrated regressor inside the existing confidence, ID and timestamp gate."""
    def __init__(self, path):
        super().__init__()
        self.owner = None
        with np.load(path, allow_pickle=False) as m:
            self.mean, self.std, self.w, self.bias, self.coeff = (
                m[k] for k in ("mean", "std", "w", "bias", "coeff"))

    def invalidate(self):
        self.rest = []
        self.neutral = None
        self.flex = 0.
        self.offground = 0
        self.beats = []
        self.last_motion = -math.inf
        self.reach = 0.
        self.cue = 0
        self.cue_start = -math.inf
        self.bent = False
        return super().invalidate()

    def update(self, now, frame_time, keypoints, track_id=1, *, connected=True, emergency=False):
        # A new demonstrator requires explicit creation of a new session.
        if not math.isfinite(now) or (self.owner is not None and self.owner != track_id):
            return self.invalidate()
        old = self.last_frame
        cmd = super().update(now, frame_time, keypoints, track_id, connected=connected, emergency=emergency)
        if frame_time == old or cmd.label == "invalid":
            return cmd
        leg, bend, delta, arms, side = measure(np.asarray(keypoints)[..., :2])
        if cmd.label == "acquiring":
            self.rest.append(leg)
            return cmd
        if self.neutral is None:
            if len(self.rest) < 3:
                return self.invalidate()
            self.neutral = np.median(self.rest, axis=0)
            self.owner = track_id
        f = (features(leg, bend, self.neutral)-self.mean)/self.std
        pred = self.coeff[0] + np.tanh(f @ self.w+self.bias) @ self.coeff[1:]
        if not np.isfinite(pred):
            return self.invalidate()
        dt = max(0, frame_time-old)
        alpha = 1-math.exp(-dt/.09)
        self.flex += alpha*(np.clip(pred,0,.91)-self.flex)
        self.bent = self.flex > (.125 if self.bent else .215)
        raised = np.flatnonzero(arms > .43)
        if len(raised)>1:
            return self.invalidate()
        if len(raised) or self.bent:
            self.beats.clear()
            self.offground = 0
            self.last_motion = -math.inf
        if len(raised):
            idx = raised[0]
            direction = 1 if side[idx] < 0 else -1
            if direction != self.cue:
                self.cue_start = frame_time
                self.cue = direction
                self.reach = arms[idx]
            self.reach += alpha*(arms[idx]-self.reach)
            if self.bent or abs(side[idx]) < .24 or frame_time-self.cue_start < .095:
                self.command = Command("stand", True)
            else:
                v = float(np.clip(.34+.68*(self.reach-.54),.32,.56))
                self.command = Command("left" if direction > 0 else "right",True,wz=direction*v)
            return self.command
        self.reach = self.cue = 0
        if self.bent:
            self.command = Command("squat",True,squat=float(self.flex))
            return self.command
        if self.beats and frame_time-self.beats[-1] > .72:
            self.beats.clear()
            self.offground = 0
        if abs(delta) > .155:
            new_side = 1 if delta > 0 else -1
            if new_side != self.offground and (not self.beats or frame_time-self.beats[-1] > .145):
                self.beats = self.beats[-3:] + [frame_time]
                self.offground = new_side
            if self.beats and frame_time-self.beats[-1] < .44:
                self.last_motion = frame_time
        if len(self.beats) >= 3 and frame_time-self.last_motion < .245:
            cadence = .5/np.mean(np.diff(self.beats))
            self.command = Command("step", True, vx=float(np.clip(.08*cadence, .08, .17)))
        else:
            self.command = Command("stand", True)
        return self.command


EXTENDED = {
    "sweep": (("stand",1.), ("sweep",5.), ("stand",1.)),
    "cadence": (("stand",1.), ("slow",3.4), ("stand",1.), ("fast",3.4), ("stand",1.)),
    "reach": (("stand",1.), ("low",1.6), ("high",1.6), ("stand",.8), ("right",1.6), ("stand",1.)),
    "still": (("stand",5.),),
    **{name:(("stand",1.),("step",3.),(name,.8),("step",1.2),("stand",1.))
       for name in ("occluded", "identity", "emergency", "stale", "disconnect", "missing")},
}


def challenge(profile, seed, dt):
    """Replay fixtures with unseen identities, views, variable FPS and capture lag.

    Frames are generated before either controller runs. Stage labels and reference
    targets go only to the scorer. Positive episodes and false re-arm probes use
    the same camera model.
    """
    rng = np.random.default_rng(seed)
    stages = [(i, name, k*dt) for i, (name, sec) in enumerate(EXTENDED[profile])
              for k in range(round(sec/dt))]
    n = len(stages)
    t = np.arange(n)*dt
    angle = np.zeros(n)
    lift = np.zeros(n)
    arms = np.zeros((n, 2))
    vx = np.zeros(n)
    wz = np.zeros(n)
    for k, (i, name, u) in enumerate(stages):
        if name == "sweep":
            angle[k] = np.interp(u, [0.,1.,1.6,2.8,3.7,5.], [0.,.405,.405,.785,.785,0.])
        if name in ("slow","fast","step"):
            hz = {"slow":1.07, "fast":1.98, "step":1.5}[name]
            lift[k] = .39*math.sin(2*math.pi*hz*u)
            if i != 3 or profile=="cadence":
                vx[k] = .08*hz
        if name in ("low","high","right"):
            reach = {"low":.585, "high":.90, "right":.72}[name]
            arms[k, int(name!="right")] = reach
            wz[k] = (1 if name!="right" else -1)*min(.56,.22+.8*(reach-.46))
    size = rng.uniform(.74,.94)
    view = np.deg2rad([0, 12, -20, 28, -36, 42, -48, 52][seed%8])
    dist = rng.uniform(4.1,6.8)
    noise = rng.uniform(.8,1.55)
    xy = project(angle, lift, arms, np.full(n,size),view+.026*np.sin(2.4*t),
                 .18+.035*np.cos(4*t),.145*np.sin(5*t),dist+.27*np.sin(2*t),
                 np.full(n,noise),rng)
    points = np.concatenate((xy, np.full((n,17,1),.96)),axis=-1)
    next_frame = 0
    delivered = []
    for k,(i, name, u) in enumerate(stages):
        if k >= next_frame and name!="stale":
            capture = max(0, k-int(rng.integers(1,4)))
            if not delivered or capture > delivered[-1][0]:
                current = None if name=="missing" else points[capture].copy()
                if name=="occluded":
                    current[13:17,2] = .05
                delivered.append((capture,current,2 if name=="identity" else 1))
            next_frame = k+int(rng.integers(2,5))
        frame_index,p,track = delivered[-1]
        yield t[k],i,name,u,t[frame_index],p,track,reference(angle[k]),vx[k],wz[k]


def original(profile, seed, dt):
    rng = np.random.default_rng(seed)
    k = 0
    for i,(stage,seconds) in enumerate(PROFILES[profile]):
        for j in range(round(seconds/dt)):
            t = k*dt
            if j%2 == 0 and stage!="stale":
                ft = t
                p = synthetic_pose(t,stage,rng,profile=="stationary_person" or seed%2==0)
            yield t,i,stage,j*dt,ft,p,1,0.,0.,0.
            k += 1


def grade(profile, rows):
    def part(index, since=0.):
        return [r for r in rows if r["stage_index"]==index and r["elapsed"]>=since]
    metrics = {}
    checks = {"upright":not any(r["fallen"] for r in rows),
              "acquired":all(r["valid"] for r in part(0,.7))}
    checks["stopped"] = all(abs(r["wz"])+abs(r["vx"])==0 and r["squat"]==0 for r in rows[-12:])
    if profile=="sweep":
        seq = part(1)
        err = np.mean([abs(r["squat"]-r["target"]) for r in seq])
        body = np.mean([abs(r["height"]-(.2915-.112*r["target"])) for r in seq])
        shallow, deep = [np.mean([r["height"] for r in seq if lo<=r["elapsed"]<=hi])
                         for lo,hi in ((1.35,1.6),(3.32,3.7))]
        metrics.update(squat_mae=err, body_reference_mae_m=body, shallow_m=shallow,deep_m=deep)
        checks.update(amplitude=err<.16, followed=body<.021 and deep+.02<shallow<.277,
                      held_position=max(abs(r["vx"])+abs(r["wz"]) for r in seq)==0)
    elif profile=="cadence":
        slow, fast = part(1,1.6),part(3,1.6)
        a,b = [np.mean([r["body_vx"] for r in seq]) for seq in (slow,fast)]
        err = np.mean([abs(r["vx"]-r["target_vx"]) for r in slow+fast])
        latency = [next((r["elapsed"] for r in part(i) if r["vx"]==0),1.) for i in (2,4)]
        checks.update(speed_difference=a>.045 and b>a+.028, command=err<.03,stop_latency=max(latency)<.6)
        metrics.update(slow_mps=a,fast_mps=b,speed_command_mae_mps=err,max_stop_delay_s=max(latency))
    elif profile=="reach":
        low, high, right = (part(i,.5) for i in (1,2,4))
        a,b,c = [(s[-1]["yaw"]-s[0]["yaw"])/(s[-1]["time"]-s[0]["time"]) for s in (low,high,right)]
        err = np.mean([abs(r["wz"]-r["target_wz"]) for r in low+high+right])
        checks.update(turned=a>.12 and b>a+.075 and c<-.12, command=err<.115)
        metrics.update(low_radps=a,high_radps=b,right_radps=c,turn_command_mae_radps=err)
    elif profile=="still":
        false_move = sum(r["label"] not in ("stand","acquiring","invalid") for r in rows)
        checks.update(still=false_move==0,tracking=np.mean([r["valid"] for r in rows])>.80)
        metrics.update(false_move_ticks=false_move)
    else:
        stop = part(2)
        moving = part(1)
        invalid = next((r for r in stop if not r["valid"]), None)
        delay = invalid["elapsed"] if invalid else .8
        residual = max(math.hypot(r["x"]-stop[0]["x"],r["y"]-stop[0]["y"]) for r in stop)
        checks.update(advanced=moving[-1]["x"]-moving[0]["x"]>.11,
                      revoked=delay<=.18 and all(not r["valid"] for r in part(2,.2)),
                      recovered=all(r["label"]=="stand" for r in rows[-10:]),
                      stable=residual<.065, no_rearm=all(not (r["vx"] or r["wz"] or r["squat"])
                                                        for r in part(3)))
        metrics.update(revoke_delay_s=delay,travel_after_fault_m=residual)
    return dict(**metrics, checks={k: bool(v) for k,v in checks.items()}, passed=bool(all(checks.values())))


def episode(job):
    from mini2_go1 import Gains
    out,params,group,profile,seed,method,traces = job
    dog = GestureRobot(Gains(**params),seed)
    dog.sim.start_limit_audit()
    mapper = Follow(out/"squat.npz") if method=="follow" else PoseMapper()
    stream = original if group=="legacy" else challenge
    rows = []
    for t,i,stage,u,ft,p,track,squat,vx,wz in stream(profile, seed, dog.dt):
        cmd = mapper.update(t,ft,p,track,connected=stage!="disconnect",emergency=stage=="emergency")
        state = dog.step(cmd)
        rot = dog.sim.data.xmat[dog.body].reshape(3,3)
        body_vx = float(rot[:,0]@dog.sim.data.qvel[:3])
        rows.append(dict(time=t,frame_time=ft,elapsed=u,stage_index=i,source=stage,label=cmd.label,
                         valid=cmd.valid,vx=cmd.vx,wz=cmd.wz,squat=cmd.squat,target=squat,target_vx=vx,
                         target_wz=wz,body_vx=body_vx,**state))
    if traces:
        write_trace(out/f"{group}-{method}-{profile}-{seed}.csv",rows)
    result = (evaluate if group=="legacy" else grade)(profile,rows)
    sim = dog.sim
    assert sim.audit_steps > 0
    bounded = not sim.angle_excess and not sim.rate_excess and sim.peak_effort<=1.00001
    return dict(group=group,method=method,profile=profile,seed=seed,
                strict=bool(result["passed"] and bounded),angle_ticks=sim.angle_excess,
                speed_ticks=sim.rate_excess, peak_effort=float(sim.peak_effort),
                peak_speed=float(sim.peak_rate),**result)


def summarize(records):
    groups = {}
    for k in sorted({r["profile"] for r in records}):
        subset = [r for r in records if r["profile"]==k]
        keys = [key for key in subset[0] if key not in ("group","method","profile","seed","passed",
                                                      "strict","checks","heights_m","turn_radians")]
        groups[k] = dict(n=len(subset),passed=sum(r["passed"] for r in subset),
                         strict=sum(r["strict"] for r in subset),
                         means={key:float(np.mean([r[key] for r in subset if r[key] is not None]))
                                for key in keys if any(r[key] is not None for r in subset)})
    return dict(n=len(records), passed=sum(r["passed"] for r in records),
                strict=sum(r["strict"] for r in records), by_profile=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3,choices=range(1,17))
    parser.add_argument("--samples",type=int,default=96000)
    parser.add_argument("--count",type=int,default=16)
    parser.add_argument("--fit",type=Path,default=Path("runs/mini2_go1_20261212/fit.json"))
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    if args.count<1 or args.samples<500:
        parser.error("Need at least 500 training examples and one challenge seed")
    out = args.output
    params = json.loads(args.fit.read_text(encoding="utf8"))["winner"]["parameters"]
    out.mkdir(parents=True,exist_ok=False)
    fit(out,args.samples)
    print("Fitted squat.npz",flush=True)
    jobs = [(out,params,group,profile,seed,method,args.traces)
            for group,profiles,seeds in (("legacy",PROFILES,[72013,72028,72039]),
                                         ("challenge",EXTENDED,range(95000,95000+args.count)))
            for profile in profiles for seed in seeds for method in ("base","follow")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(episode,jobs))
    summary = {"scope":"Synthetic COCO-17, paired MuJoCo physics. No RGB, hardware or human accuracy claims.",
               "body_reference":"0.2915 - 0.112 * amplitude (m), a design target for this simulator",
               "legacy":"Original gesture_go1 profiles and criteria, with joint limits monitored",
               "challenge":"Novel graded amplitudes, cadence, cue loss, timing and camera views. Fixed commands cannot follow amplitude changes.",
               "training":json.loads((out/"training.json").read_text(encoding="utf8"))}
    for group in ("legacy","challenge"):
        summary[group]={}
        for method in ("base","follow"):
            rows = [r for r in records if r["group"]==group and r["method"]==method]
            s = summarize(rows)
            summary[group][method]=s
            print(group, method, s["n"],"passed",s["passed"],"strict",s["strict"],flush=True)
    save(out/"episodes.json",records)
    save(out/"summary.json",summary)


if __name__=="__main__":
    main()
