"""Go1 support timing, landing and clearance optimisation with measured shank contacts."""
from dataclasses import replace,asdict
from concurrent.futures import ProcessPoolExecutor
import argparse,json
from pathlib import Path
import numpy as np
import torch
import mujoco
from stable_baselines3 import PPO
import raistair_fit
from step_predict import Forecast,Preview,option,designs,cases,run,prior,read,save,OLD
from step_benchmark import summary,compare_rows,SOURCE,recovery_record
from course_scene import ContactSimulator


class Meter(ContactSimulator):
    def reset_contacts(self):
        self.nonfoot_impulse=0.
        self.nonfoot_peak=0.
        self.strike_counts={}
        self.work=np.zeros(6)
        self.labels={i:self.model.body(int(self.model.geom_bodyid[i])).name for i in range(self.model.ngeom)}

    def audit_substep(self):
        super().audit_substep()
        if not hasattr(self,"work"):return
        for i,ct in enumerate(self.data.contact):
            if ct.efc_address<0:continue
            a,b=int(ct.geom1),int(ct.geom2)
            if b in self.stairs:a,b=b,a
            if a not in self.stairs or b in self.feet:continue
            mujoco.mj_contactForce(self.model,self.data,i,self.work)
            force=max(0.,float(self.work[0]))
            self.nonfoot_peak=max(self.nonfoot_peak,force)
            self.nonfoot_impulse+=force*self.model.opt.timestep
            label=self.labels[b]
            self.strike_counts[label]=self.strike_counts.get(label,0)+1


class Metered(Forecast):
    def fresh(self,case,lag):
        super().fresh(case,lag)
        self.sim.__class__=Meter
        self.sim.reset_contacts()


def boot(networks):
    global actors
    torch.set_num_threads(1)
    raistair_fit.env=Metered(read(OLD))
    actors={k:PPO.load(model,device="cpu") for k,model in networks.items()}


def rollout(job):
    case,plan,key=job
    raistair_fit.actor=actors[key]
    rec=run((case,plan))
    env=raistair_fit.env
    m=env.sim
    rec.update(contacts=m.strike_counts,nonfoot_peak=m.nonfoot_peak,nonfoot_impulse=m.nonfoot_impulse,
               tail=recovery_record(env,rec["passed"]))
    return rec


def performance(rows):
    result=summary(rows)
    result["impact_p95"]=float(np.percentile([r["nonfoot_peak"] for r in rows],95.))
    result["impulse"]=float(np.mean([r["nonfoot_impulse"] for r in rows]))
    result["stable_clean"]=sum(r["strict"] and r["tail"]["stable"] and not r["body_contact"] for r in rows)
    result["trunk_touch"]=sum(bool(r["contacts"].get("trunk")) for r in rows)
    result["unsteady"]=sum(r["passed"] and not r["tail"]["stable"] for r in rows)
    return result


def value(m):
    return (m["stable"]+.24*m["strict"]+.16*m["hard_stable"]+.10*min(m["by_lag"])
            -.34*(m["fallen"]+m["tail_falls"])-.32*m["violations"]-.20*m["timeouts"]
            -.5*m["trunk_touch"]-m["n"]*(.0001*m["impact_p95"]+.003*m["impulse"]))


def base():
    return option(list(designs())[1],phases="d")


def choices():
    p=base()
    yield p
    yield replace(p,phases="asd")
    yield replace(p,lead_m=.324,ground=.92,side_gain=2.4,yaw_gain=3.8)
    yield replace(p,approach=.38,near_speed=.28,weight=.94)
    yield replace(p,footprint=.168,stride=.16,centre=.83)
    yield replace(p,init_hold=4,centre=.81,ground=.97,lean=.56)
    yield replace(p,lean=.69,slope_gain=.042,weight=.945)
    yield replace(p,retarget=.72,left_margin=.064,max_lat=.064)
    yield replace(p,retarget=.86,left_margin=.077,max_lat=.067,weight=.95)
    yield replace(p,clearance=.071,weight=.96,shift=9,retarget=.5,left_margin=.071)
    yield replace(p,retarget=.64,left_margin=.069,grip_bias=-.003)
    yield replace(p,shift_bias=.012,lean=.7,retarget=.50,left_margin=.070)
    yield replace(p,shift_bias=.014,height=.292,lean=.68,footprint=.165)
    yield replace(p,height=.294,lean=.65,extra_margin=.035,exit_lead=.022)
    yield replace(p,approach=.43,near_speed=.31,lead_m=.315,ground=.65,side_gain=2.7,init_hold=2)
    yield replace(p,approach=.32,near_speed=.22,yaw_gain=4.5,ground=.9,lead_m=.30)
    yield replace(p,footprint=.163,shift=9,height=.293,weight=.95,retarget=.38,left_margin=.073)
    yield replace(p,phases="asd",shift=9,clearance=.066,height=.29,centre=.79,init_hold=3)


def group(pool,root,name,entries,plans,network="old"):
    save(root/f"{name}_inputs.json",dict(cases=entries,options=[asdict(k) if k else None for k in plans]))
    it=iter(pool.map(rollout,((r,o,network) for o in plans for r in entries),chunksize=1))
    data=[]
    for i,o in enumerate(plans):
        rows=[next(it) for _ in entries]
        m=performance(rows)
        if i:m["paired"]=compare_rows(data[0]["rows"],rows)
        item=dict(rows=rows,stats=m)
        save(root/f"{name}_{i}.json",item)
        print(name,i,[m[k] for k in ("n","strict","stable","fallen","tail_falls","violations","body_contacts","high90")],
              round(m["impact_p95"],1),round(m["impulse"],1),round(value(m),2),flush=True)
        data.append(item)
    order=sorted(range(len(plans)),key=lambda i:value(data[i]["stats"]),reverse=True)
    save(root/f"{name}_ranking.json",dict(ranking=order,stats=[x["stats"] for x in data]))
    return order,data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=a.output
    out.mkdir(exist_ok=False,parents=True)
    proposals=list(choices())
    with ProcessPoolExecutor(a.workers,initializer=boot,initargs=({"old":SOURCE},)) as pool:
        coarse=cases(961461,[73,82,90,94],10,shift="half")
        first,_=group(pool,out,"screen",coarse,proposals)
        pilots=list(dict.fromkeys([base(),*[proposals[i] for i in first[:3]]]))
        more=[]
        for p in pilots:
            more.append(p)
            more.append(replace(p,phases="d" if p.phases!="d" else "asd"))
            more.append(replace(p,shift_bias=.009,footprint=.165,centre=.80,
                            lean=.655,down_speed=.41,extension=.17,extra_margin=.036))
            more.append(replace(p,lean=.615,ground=.96,shift=9,swing=11,weight=.91,
                         init_hold=2,retarget=.37,left_margin=.068))
        refined=list(dict.fromkeys(more))
        second,_=group(pool,out,"fine",cases(961471,[64,82,87,90],16,shift=True,wide=True),refined)
        validation=[None,*dict.fromkeys([base(),*[refined[i] for i in second[:4]]])]
        order,stats=group(pool,out,"val",cases(961481,[48,64,73,82,88,90],24,shift="half"),validation)
        best=next(i for i in order if i)
        save(out/"selection.json",dict(index=best,mode=asdict(validation[best]),
             prior=stats[0]["stats"],selected=stats[best]["stats"]))
        print("selected",best,flush=True)


if __name__=="__main__":main()
