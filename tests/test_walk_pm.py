"""Fast inference, acceptance and scene checks. No training, network or hardware."""
import unittest
from dataclasses import replace
import numpy as np
import mujoco

from foot_feedback import feet,FootFeedback,FOOT_FEATS
from mini2_go1 import simulation
from walk_gate_dec13 import paired,field_decision,stair_decision
from field_round import full_environment
from trail_endurance import load_route


class Properties(unittest.TestCase):
    def test_proprioception(self):
        # Recompute MuJoCo sensors at a common instant only for this kinematic unit check.
        sim=simulation(())
        sim.reset()
        rng=np.random.default_rng(151114)
        for _ in range(40):
            q=sim.data.qpos
            d=sim.data
            a=rng.normal(size=4)
            q[3:7]=a/np.linalg.norm(a)
            q[7:]=sim.default_pose+rng.uniform(-.19,.19,12)
            d.qvel[:]=rng.normal(0.,.6,size=18)
            mujoco.mj_forward(sim.model,d)
            p,v=feet(sim.observe(),sim.default_pose)
            mat=d.xmat[sim.model.body("trunk").id].reshape(3,3)
            names=("FR","FL","RR","RL")
            xyz=np.array([d.geom(n).xpos for n in names])
            vel=np.array([d.sensor(n+"_global_linvel").data for n in names])
            np.testing.assert_allclose(p,(xyz-q[:3])@mat,atol=6.e-7)
            np.testing.assert_allclose(v,vel@mat,atol=2.e-6)
        sim.reset()

    def test_history_reset(self):
        sim=simulation(())
        sim.reset()
        controller=FootFeedback(sim,"residual",1)
        first=controller.observe([.17,.04,.23])
        self.assertEqual(first.shape,(FOOT_FEATS,))
        self.assertTrue(np.isfinite(first).all())
        controller.commands(first,np.ones(15))
        controller.observe([.24,0.,.1])
        controller.reset()
        np.testing.assert_array_equal(first,controller.observe([.17,.04,.23]))
        self.assertEqual(len(controller.queue),1)

    def test_depth_stale_stop(self):
        env,policy=full_environment({"method":"classic"},"roots",13809313,False)
        x=env.reset()
        self.assertGreater(policy.act(x)[0],0.)
        self.assertEqual(policy.act(x),(0.,0.,0.))
        self.assertEqual(policy.act(dict(x,t=.7,depth_source_t=.1)),(0.,0.,0.))
        self.assertEqual(policy.act(dict(x,t=.8,valid=np.zeros_like(x["valid"]))),(0.,0.,0.))
        self.assertEqual(policy.act(dict(x,t=.9)),(0.,0.,0.))
        self.assertGreater(policy.act(dict(x,t=1.3))[0],0.)
        env.close()

    def test_complete_surface(self):
        env,ag=load_route({"method":"classic"},13809317,True)
        x=env.reset()
        self.assertTrue(x["valid"].any())
        self.assertEqual(len(env.scene.order),6)
        self.assertGreater(env.scene.goal[0]-.39,100.)
        self.assertTrue(env.robot.model.geom('floor').priority[0]==1)
        self.assertEqual(env.robot.model.geom('floor').friction[0],env.scene.friction)
        env.close()

    def test_motion_gates(self):
        a=[dict(ok=True),dict(ok=False),dict(ok=False)]
        b=[dict(ok=True),dict(ok=True),dict(ok=False)]
        self.assertEqual(paired(a,b,"ok"),dict(previous=1,candidate=2,gain=1,loss=0,exact_p=1.))
        m=dict(stable=6,crashed=2,over_limit=0,physical_loss=1,exited=0,collision=0)
        previous={"long":m,"classic":m,"candidate":dict(m,stable=8)}
        g=dict(nominal=previous,hard=previous,matched={"hard":{"candidate":{"w95":21},"classic":{"w95":25}}},
               faults={"candidate":{"safety_errors":0}})
        self.assertTrue(field_decision(g)["promote"])
        g["hard"]["candidate"]["crashed"]=3
        self.assertFalse(field_decision(g)["promote"])
        s=dict(stable=10,strict=11,fallen=2,tail_falls=1,violations=1,high90=2,trunk_touch=0,stable_clean=5,impulse=2.1)
        self.assertFalse(stair_decision(s,dict(s,stable=12,strict=12,fallen=3),s,s)["promote"])

    def test_outside_is_not_a_fall(self):
        from motor_env import MotorEnv,trial,episode,aggregate
        c=replace(trial(3039,0,"flat","travel",0),start_y=2.18,orientation=0.)
        row=episode(MotorEnv("rough"),c)
        self.assertTrue(row["outside"] and row["terminated"])
        self.assertFalse(row["fallen"] or row["complete"] or row["strict"])
        m=aggregate([row])
        self.assertEqual((m["terminated"],m["falls"],m["exits"]),(1,0,1))

    def test_recording_matches_a_single_baffle_prefix(self):
        from passage_view import load_pair,OFFSETS
        from inspection_env import ROOT
        cfg,frames=load_pair(ROOT/"runs/pass_equal_verified_dec13")
        self.assertEqual(cfg["timing"]["max_steps"],1005)
        a,b=cfg["results"]["0"],cfg["results"]["1"]
        self.assertEqual(a["baffle_exit"],b["baffle_exit"])
        self.assertEqual(a["case_id"],b["case_id"])
        n=round(a["baffle_exit"]["t"]/cfg["dt"])
        for q,y in zip(frames,OFFSETS):
            q[:,1]-=y
        np.testing.assert_allclose(frames[0][:n],frames[1][:n],atol=1.e-6)


if __name__=="__main__":unittest.main()
