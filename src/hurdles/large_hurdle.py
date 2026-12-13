"""Evaluate hop alternatives after an identical, observable approach prefix."""

import json

import numpy as np

from hard_course_search import BAR_HIGH, BAR_LOW, ClearanceHurdle, ROOT, decode_bar
from joint_data import TRAIN_SEED
from joint_env import SpeedGuide
from stair_preview import clone_environment


class HurdleTrials:
    def __init__(self):
        src=ROOT/"hard_bar_20261210"
        self.center=np.array(json.loads((src/"summary.json").read_text())["fixed_parameters"])
        with np.load(ROOT/"joint_bar_20261209/speed_guide.npz") as f:
            guide=SpeedGuide(f)
        self.env=ClearanceHurdle(task="bar",bank=(),speed_guide=guide,hop=decode_bar(self.center).hop)

    def catalog(self,count):
        rng=np.random.default_rng(TRAIN_SEED)
        candidates=[self.center.copy()]
        deviations=np.array([.036,1.05,1.40,1.65,.085,.12,.076,1.4,.12,.10,.26,.09])
        while len(candidates)<count:
            scale=0.55 if len(candidates)%3==1 else 1.25 if len(candidates)%3==2 else .88
            x=np.clip(self.center+scale*rng.normal(size=len(deviations))*deviations,BAR_LOW,BAR_HIGH)
            x[1:4]=np.rint(x[1:4]);x[7]=round(float(x[7]))
            candidates.append(x)
        return [p.tolist() for p in candidates]

    @staticmethod
    def configure(env, values):
        env.plan=decode_bar(values)
        env.hop=env.plan.hop
        env.margin_gain=float(values[-1])

    def simulate(self,case,delay,plans):
        env=self.env
        self.configure(env,self.center)
        env.lag=delay
        obs,_=env.reset(seed=TRAIN_SEED,options={"case":case})
        while env.layout.bar_x-env.sim.data.qpos[0]>.61:
            obs,_,done,timeout,_=env.step(obs[-24:-12])
            if done or timeout:
                raise RuntimeError("Robot failed on the unobstructed approach")
        if env.hop_start is not None:
            raise RuntimeError("A hop started before the shared observation")
        data=env.sim.data
        feet=data.geom_xpos[env.sim.feet_ids]
        xy,rotation,yaw,_=env._kinematics()
        feature=np.concatenate((
            [case.geometry.height+case.height_bias, env.layout.bar_x-xy[0], xy[1],yaw],
            rotation[2],data.qvel[:6],(feet-data.qpos[:3]).ravel(),data.qpos[7:],data.qvel[6:],
            env.sim.observation_last_action, [env.step_count*.02],
        ))
        labels=[]
        for values in plans:
            branch=clone_environment(env)
            self.configure(branch,values)
            # The switch is made before the earliest permitted trigger.
            action=obs[-24:-12]
            while True:
                next_obs,_,done,timeout,info=branch.step(action)
                if done or timeout:
                    labels.append([info["bar_landed"],info["fallen"],bool(info["bar_contacts"]),timeout])
                    break
                action=next_obs[-24:-12]
        return feature, labels
