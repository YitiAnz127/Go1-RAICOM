"""Runtime checks for outdoor controllers, independent of training dependencies."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src import ROOT
from src.resources import settings
from balance_drive import supported_grade,TrackEstimate
from balance_policy import BalanceNet,FeetHistory,History,TrailHistory
from foot_feedback import feet
from go1_terrain import source
from outdoor_capture import select
from survey_ground import record


class OutdoorTests(unittest.TestCase):
    def test_vertical_odometry_has_no_world_position_or_leaked_memory(self):
        f=TrailHistory(source(),2)
        x=np.zeros((2,33),np.float32)
        x[:,8]=-1.
        x[0,2]=-.15
        x[1,5]=.6
        x[1,:3]=np.cross(x[1,3:6],[-.01592,-.06659,-.00617])
        for _ in range(25):
            z,_=f.read(x,[.5,0.,0.])
        self.assertLess(z[0,120],-.4)
        self.assertAlmostEqual(float(z[1,120]),0.,places=6)
        before=f.memory[1].copy()
        f.clear([0])
        self.assertFalse(f.memory[0].any())
        np.testing.assert_array_equal(f.memory[1],before)
        actual,_=f.read(x,[.5,0.,0.])
        expected,_=TrailHistory(source(),1).read(x[:1],[.5,0.,0.])
        np.testing.assert_allclose(actual[0],expected[0],atol=3.e-6)

    def test_foothold_features_match_kinematics(self):
        r=np.random.default_rng(421)
        f=FeetHistory(source(),16)
        x=r.normal(size=(16,33)).astype(np.float32)
        cmd=r.normal(size=(16,3)).astype(np.float32)
        a,_=f.read(x,cmd)
        v=np.stack([feet(obs,f.pose)[1].ravel() for obs in x])
        np.testing.assert_allclose(a[:,132:144],np.clip(v*1.65,-4.,4.),atol=2e-6)
        f.advance(r.normal(size=(16,12)))
        f.clear(slice(None))
        self.assertEqual(a.shape,(16,168))
        b,_=f.read(x,cmd)
        np.testing.assert_allclose(b,FeetHistory(source(),16).read(x,cmd)[0])

    def test_actor_is_pure_numpy_and_repeatable(self):
        cfg=settings()
        for entry in cfg.get("field",{}).get("profiles",{}).values():
            for net in (entry,entry.get("mix")):
                if net is None:continue
                model=BalanceNet(ROOT/net["weights"])
                mem={1:History,2:FeetHistory,4:TrailHistory}[model.version](source())
                obs=np.zeros((1,33),np.float32)
                obs[0,8]=-1.
                f,_=mem.read(obs,[.42,0.,0.])
                a=model(f)
                self.assertEqual(a.shape,(1,12))
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(a,model(f.copy()))

    def test_continuous_grade_does_not_include_an_unseen_gap(self):
        x,y=np.meshgrid(np.linspace(.4,1.44,9),np.linspace(-.31,.31,6))
        x,y=x.ravel(),y.ravel()
        z=-.14*x+.016*y
        self.assertTrue(supported_grade(x,y,z))
        self.assertFalse(supported_grade(x,y,z-.4*(x>.8)))
        missing=(x<.71)|(x>1.17)
        self.assertFalse(supported_grade(x[missing],y[missing],z[missing]))
        self.assertFalse(supported_grade(x,abs(y),z))

    def test_turn_does_not_create_a_false_translation(self):
        # A rigidly attached velocimeter has an angular component.
        x=np.zeros(33)
        x[8]=-1.
        x[5]=.91
        x[:3]=np.cross(x[3:6],[-.01592,-.06659,-.00617])
        t=TrackEstimate()
        for _ in range(70):t.update(x)
        self.assertAlmostEqual(t.cross,0.,places=6)
        self.assertAlmostEqual(t.travel,0.,places=6)

    def test_instrumentation_is_passive(self):
        from ground_log import GroundLog
        from search_route import assemble
        config={"method":"classic"}
        env,driver=assemble(config,14161113,True)
        result=record(env,driver,"classic",.6)
        env,d=assemble(config,14161113,True)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"obs"
            log=GroundLog(env,d,out,"depth")
            observed=record(env,log,"classic",.6)
            self.assertEqual(result,observed)
            meta=log.finish("grove",14161113,observed)
            self.assertEqual(meta["frames"],6)
            self.assertEqual(meta["images"],0)
            with np.load(out/"observations.npz",allow_pickle=False) as data:
                self.assertEqual(data["depth_m"].shape,(6,12,24))
                np.testing.assert_array_equal(data["valid"],data["depth_m"]>0)
                self.assertTrue(np.all(np.diff(data["t_s"])>0))

    def test_no_motion_on_blank_depth(self):
        from search_route import assemble
        env,d=assemble({"method":"classic"},14161117,True)
        try:
            o=env.reset()
            depth,valid=env.camera.capture(9.1)
            self.assertFalse(valid.any())
            self.assertEqual(d.act(dict(o,depth=depth,valid=valid,t=9.1)),(0.,0.,0.))
            self.assertEqual(d.act(dict(o,t=9.2)),(0.,0.,0.))
        finally:env.close()

    def test_force_is_physical_and_time_bounded(self):
        from push_recovery import assemble
        env,d=assemble({"method":"classic"},18,False)
        start=env.pulses.schedule[0][0]
        r=record(env,d,"classic",start+.26)
        self.assertFalse(r["fallen"])
        self.assertEqual(env.pulses.steps,60)
        self.assertFalse(env.pulses.report()["all_recovered"])
        self.assertEqual(np.linalg.norm(env.robot.data.xfrc_applied),0.)

    def test_keyframe_gap_bound(self):
        frames=[]
        for i in range(42):
            d=.044*i
            frames.append(dict(travel_m=d,bin=int(d/.3),gyro_deg_s=4.+i%8,valid_fraction=.8))
        chosen=select(frames)
        indices=[p["selected"] for p in chosen]
        self.assertEqual(len(indices),7)
        self.assertLessEqual(max(np.diff([frames[i]["travel_m"] for i in indices])),.40)


if __name__=="__main__":
    unittest.main()
