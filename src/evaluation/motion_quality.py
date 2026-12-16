"""Per-physics-step Go1 motion diagnostics. No change to the commanded trajectory.

All measurements come from the 12-actuator simulation, not a physical dog.
The normal force of a soft MuJoCo contact is not a structural rating.
"""
import csv
import json
import math
from pathlib import Path
import numpy as np
import mujoco

from go1_limits import hardware,limits_for
from course_scene import FOOT_NAMES


def longest(mask):
    # Longest uninterrupted run of True in a one-dimensional time series.
    bounds=np.flatnonzero(np.diff(np.r_[False,np.asarray(mask,bool),False]))
    return int(np.max(bounds[1::2]-bounds[::2],initial=0))


def window_peak(series,dt,window=.02):
    integral=np.r_[0.,np.cumsum(series)]*dt
    n=min(len(series),max(1,round(window/dt)))
    return float(np.max(integral[n:]-integral[:-n],initial=0.))


def pct(v,q=95):
    return float(np.percentile(v,q)) if len(v) else 0.


class MotionProbe:
    """Side-channel recorder. Attach after settling and before the first command."""
    def __init__(self):
        self.sim=None
        self.blocks=[]
        self.n=0
        self.phases=[]
        self.cuts=[]
        self.last_frame=0
        self.bad_contact=[]
        self.wrench=np.empty(6)
        self.twist=np.empty(6)
        self.stride=4096
        self.peak_contact=0.
        self.peak_part={}

    def open(self,sim,scene=None):
        if self.sim is not None:raise ValueError("One physical run per recorder")
        self.sim=sim
        m=sim.model
        if (m.nu,m.nv,m.nq)!=(12,18,19):raise ValueError("This recorder expects a Go1 without extra actuators")
        self.dt=float(m.opt.timestep)
        self.limits=limits_for(m)
        self.trunk=m.body("trunk").id
        self.feet={m.geom(k).id:i for i,k in enumerate(FOOT_NAMES)}
        self.radius=np.array([float(m.geom_size[i,0]) for i in self.feet])
        self.mass=float(m.body_subtreemass[self.trunk])
        self.body_names=[m.body(b).name if m.body_rootid[b]==self.trunk else "" for b in m.geom_bodyid]
        self.geom_names=[m.geom(i).name or "unnamed" for i in range(m.ngeom)]
        self.t0=float(sim.data.time)
        sim.motion_probe=self

    def substep(self):
        m,d=self.sim.model,self.sim.data
        if self.n%self.stride==0:
            self.blocks.append(np.zeros((self.stride,92),np.float64))
        row=self.blocks[-1][self.n%self.stride]
        self.n+=1
        if self.n==1:self.t0=float(d.time)-self.dt
        row[0]=d.time-self.t0
        row[1:13]=d.qpos[7:]
        row[13:25]=d.qvel[6:]
        row[25:37]=d.ctrl
        row[37:49]=d.actuator_force
        row[49:61]=d.actuator_velocity
        row[61:64]=d.qpos[:3]
        row[64:70]=d.qvel[:6]
        r=d.xmat[self.trunk]
        row[70:73]=[math.atan2(r[7],r[8]),math.asin(max(-1.,min(1.,-r[6]))),math.atan2(r[3],r[0])]
        # 73:77 foot loads, 77:81 max speed on loaded contacts, 81:85 penetration
        # 85 non-foot peak, 86 summed load, 87 non-foot penetration
        # 88:91 external force, 91 non-foot force on the trunk itself
        row[88:91]=d.xfrc_applied[self.trunk,:3]
        for j,c in enumerate(d.contact):
            if c.efc_address<0:continue
            a,b=int(c.geom1),int(c.geom2)
            if not self.body_names[a]:a,b=b,a
            if not self.body_names[a] or self.body_names[b]:continue
            mujoco.mj_contactForce(m,d,j,self.wrench)
            force=max(0.,float(self.wrench[0]))
            penetration=max(0.,-float(c.dist))
            if a in self.feet:
                i=self.feet[a]
                row[73+i]+=force
                row[81+i]=max(row[81+i],penetration)
                if force>4.:
                    mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_GEOM,a,self.twist,0)
                    v=self.twist[3:]+np.cross(self.twist[:3],c.pos-d.geom_xpos[a])
                    nr=c.frame[:3]
                    slip=math.sqrt(max(0.,v@v-(v@nr)**2))
                    row[77+i]=max(row[77+i],slip)
            else:
                row[85]=max(row[85],force)
                row[86]+=force
                row[87]=max(row[87],penetration)
                if self.body_names[a]=="trunk":row[91]=max(row[91],force)
                if force>self.peak_contact:
                    self.peak_contact=force
                    self.peak_part=dict(body=self.body_names[a],surface=self.geom_names[b],
                                        penetration_mm=penetration*1000.)
                if force>0.:
                    self.bad_contact.append((self.n-1,self.body_names[a],self.geom_names[b],force,penetration*1000.))

    def capture(self,sim,phase,command=()):
        if sim is not self.sim:raise RuntimeError("Observed plant changed")
        if self.last_frame<self.n:
            self.cuts.append(self.n)
            self.phases.append(str(phase))
            self.last_frame=self.n

    def detach(self):
        if self.sim is not None and getattr(self.sim,"motion_probe",None) is self:
            del self.sim.motion_probe

    def matrix(self):
        if not self.n:raise RuntimeError("The physical run produced no samples")
        rows=np.concatenate([*self.blocks[:-1],self.blocks[-1][:(self.n-1)%self.stride+1]])
        if not np.isfinite(rows).all() or not np.allclose(rows[:,0],self.dt*np.arange(1,self.n+1),atol=1e-7,rtol=1e-9):
            raise RuntimeError("Incomplete, non-finite or reset motion trace")
        return rows

    def finish(self,directory=None,*,raw=False,outcome=None):
        self.detach()
        self.capture(self.sim,"unlabelled")
        data=self.matrix()
        dt=self.dt
        n=self.n
        phase=np.repeat(self.phases,np.diff([0,*self.cuts]))
        spec=hardware()
        name=spec["joint_order"]
        speeds=np.asarray(spec["velocity_limits_rad_s"])
        torques=np.asarray(spec["effort_limits_nm"])
        lo,hi=self.limits.T
        q=data[:,1:13]
        v=data[:,13:25]
        ctrl=data[:,25:37]
        tau=data[:,37:49]
        vratio=np.abs(v)/speeds
        tratio=np.abs(tau)/torques
        margin=np.minimum(q-lo,hi-q)
        power=tau*data[:,49:61]
        watts=np.sum(abs(power),axis=1)
        accumulated=float(watts.sum()*dt)
        distance=float(np.linalg.norm(np.diff(data[:,61:63],axis=0),axis=1).sum())
        pose=np.degrees(data[:,70:73])
        spin=np.degrees(np.linalg.norm(data[:,67:69],axis=1))
        tilt=np.degrees(np.arccos(np.clip(np.cos(data[:,70])*np.cos(data[:,71]),-1.,1.)))
        feet=data[:,73:77]
        slip=data[:,77:81]
        penetration=1000.*data[:,81:85]
        nonfoot=data[:,85]
        overall=feet.sum(axis=1)+data[:,86]

        def peak(x):
            i=int(np.argmax(x))
            return dict(value=float(x[i]),t_s=float(data[i,0]),phase=str(phase[i]))

        def joint_peak(x):
            i,j=np.unravel_index(np.argmax(x),x.shape)
            return dict(value=float(x[i,j]),joint=name[j],t_s=float(data[i,0]),phase=str(phase[i]))

        joints=[]
        for j,label in enumerate(name):
            saturated=tratio[:,j]>=.99999
            angle_bad=margin[:,j]<-1e-7
            joints.append(dict(joint=label,q_low_rad=lo[j],q_high_rad=hi[j],
                               min_rad=float(q[:,j].min()),max_rad=float(q[:,j].max()),
                               min_margin_rad=float(margin[:,j].min()),angle_excess_steps=int(angle_bad.sum()),
                               target_excess_steps=int(((ctrl[:,j]<lo[j]-1e-7)|(ctrl[:,j]>hi[j]+1e-7)).sum()),
                               speed_limit_rad_s=speeds[j],p95_speed_rad_s=pct(abs(v[:,j])),
                               peak_speed_rad_s=float(abs(v[:,j]).max()),speed_excess_steps=int((vratio[:,j]>1.00001).sum()),
                               peak_accel_rad_s2=float(np.max(np.abs(np.diff(v[:,j])),initial=0.)/dt),
                               torque_limit_Nm=torques[j],rms_torque_Nm=float(np.sqrt(np.mean(tau[:,j]**2))),
                               peak_torque_Nm=float(abs(tau[:,j]).max()),p95_torque_Nm=pct(abs(tau[:,j])),
                               cap_ms=round(float(saturated.sum())*dt*1000,4),
                               max_continuous_cap_ms=round(longest(saturated)*dt*1000,4),
                               torque_squared_integral=float(np.sum(tau[:,j]**2)*dt),
                               peak_abs_power_W=float(np.max(abs(power[:,j]))),
                               absolute_work_J=float(np.sum(abs(power[:,j]))*dt)))
        contact=[]
        for i,foot in enumerate(FOOT_NAMES):
            stance=feet[:,i]>4.
            contact.append(dict(foot=foot,contact_fraction=float(stance.mean()),radius_mm=self.radius[i]*1000,
                                peak_normal_N=float(feet[:,i].max()),peak_20ms_impulse_Ns=window_peak(feet[:,i],dt),
                                p95_slip_mps=pct(slip[stance,i]),peak_slip_mps=float(slip[:,i].max()),
                                loaded_slip_m=float(slip[:,i].sum()*dt),
                                max_penetration_mm=float(penetration[:,i].max())))
        phases={}
        for label in dict.fromkeys(self.phases):
            idx=phase==label
            phases[label]=dict(seconds=float(idx.sum()*dt),max_tilt_deg=float(tilt[idx].max()),
                               min_margin_rad=float(margin[idx].min()),peak_speed_ratio=float(vratio[idx].max()),
                               peak_torque_ratio=float(tratio[idx].max()),peak_normal_N=float(overall[idx].max()),
                               peak_nonfoot_N=float(nonfoot[idx].max()),contact_ms=float((nonfoot[idx]>0.).sum()*dt*1000),
                               absolute_work_J=float(watts[idx].sum()*dt))
        cap=(tratio>=.99999).any(axis=1)
        limits=dict(min_angle_margin_rad=float(margin.min()),angle_steps=int((margin.min(axis=1)<-1.e-7).sum()),
                    target_steps=sum(row["target_excess_steps"] for row in joints),
                    peak_speed_ratio=joint_peak(vratio),peak_torque_ratio=joint_peak(tratio),
                    speed_steps=int((vratio.max(axis=1)>1.00001).sum()),
                    torque_steps=int((tratio.max(axis=1)>1.00001).sum()),
                    cap_ms=round(float(cap.sum()*dt*1000),4),continuous_cap_ms=round(longest(cap)*dt*1000,4))
        beyond=bool(limits["angle_steps"] or limits["speed_steps"] or limits["torque_steps"] or limits["target_steps"])
        quality=dict(simulation=True,steps=n,step_ms=dt*1000.,duration_s=n*dt,mass_kg=self.mass,
                     outcome=outcome,within_limits=not beyond,limits=limits,
                     movement=dict(distance_m=distance,peak_roll_deg=peak(abs(pose[:,0])),
                         peak_pitch_deg=peak(abs(pose[:,1])),peak_tilt_deg=peak(tilt),
                         p95_roll_pitch_rate_deg_s=pct(spin),
                         p95_loaded_slip_mps=pct(slip[feet>4.]),max_horizontal_speed_mps=float(
                         np.linalg.norm(data[:,64:66],axis=1).max())),
                     work=dict(absolute_J=accumulated,peak_W=peak(watts),p95_W=pct(watts),
                         absolute_J_m=accumulated/distance if distance>.2 else None,
                         transport_proxy=accumulated/(self.mass*9.81*distance) if distance>.2 else None),
                     contact=dict(peak_summed_normal_N=peak(overall),
                         peak_20ms_normal_impulse_Ns=window_peak(overall,dt),
                         peak_nonfoot_N=peak(nonfoot) if nonfoot.any() else None,peak_part=self.peak_part,
                         nonfoot_total_Ns=float(data[:,86].sum()*dt),
                         nonfoot_20ms_Ns=window_peak(data[:,86],dt),
                         longest_nonfoot_ms=round(longest(nonfoot>0.)*dt*1000,4),
                         nonfoot_ms=round(float((nonfoot>0.).sum())*dt*1000,4),
                         trunk_peak_N=float(data[:,91].max()),
                         foot_penetration_mm=peak(penetration.max(axis=1)),
                         beyond_foot_radius=bool(np.any(penetration>1000.*self.radius))),
                     phases=phases,joints=joints,feet=contact)
        if directory is not None:
            out=Path(directory)
            out.mkdir(exist_ok=False,parents=True)
            (out/"summary.json").write_text(json.dumps(quality,ensure_ascii=False,allow_nan=False,indent=2),
                                            encoding="utf8")
            for stem,rows in (("joints",joints),("feet",contact)):
                with (out/(stem+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            with (out/"nonfoot.csv").open("w",newline="",encoding="utf-8-sig") as f:
                w=csv.writer(f)
                w.writerow(("t_s","phase","part","surface","normal_N","penetration_mm"))
                for i,*values in self.bad_contact:w.writerow([data[i,0],phase[i],*values])
            if raw:
                np.savez_compressed(out/"signals.npz",t_s=data[:,0],phase=phase,q_rad=q,dq_rad_s=v,target_rad=ctrl,
                       torque_Nm=tau,power_W=power,xyz_m=data[:,61:64],base_velocity=data[:,64:70],
                       roll_pitch_yaw_deg=pose,normal_N=feet,slip_mps=slip,penetration_mm=penetration,
                       external_force_N=data[:,88:91],nonfoot_N=data[:,86])
        return quality
