"""Fast local checks for camera history, motor isolation and the original Go1 sensor path."""
import unittest
import numpy as np

from daily_assess import Motion, OLD, VISION, make_env
from daily_control import Passage, Tuning, controller
from daily_gait import GradeFeedback
from go1_terrain import source


class DailyTests(unittest.TestCase):
    def test_coherent_crossing_discards_isolated_legs_and_detects_people(self):
        passage=Passage(Tuning(crossing=True,coherent_crossing=True))
        valid=np.ones((12,24),bool)
        cols=np.tile(np.arange(24),12)
        def see(t,side,width):
            points=np.tile([1.2,0.,0.],(len(cols),1))
            points[:width]=[1.4,side,.56]
            points[24:24+width]=[1.4,side,.31]
            return passage.track(dict(t=t),0.,points,cols,valid)
        for i in range(5):
            self.assertFalse(see(i*.1,.54,1))
        self.assertFalse(see(.5,.10,2))
        for i,y in enumerate([.96,.85,.74,.66,.55]):
            self.assertFalse(see(.7+i*.1,y,3))
        self.assertTrue(see(1.2,.34,3))
        self.assertTrue(see(1.3,.01,1))

    def test_lost_depth_releases_specialist_but_keeps_zero_command(self):
        from src.resources import settings
        from src import ROOT
        import json
        cfg=json.loads((ROOT/settings()["daily_walk"]).read_bytes())
        env,agent=make_env(("historical18","curb","curb",9100067),cfg)
        try:
            o=env.reset()
            for _ in range(50):
                command=agent.act(o)
                o,_=env.step(command)
                if env.robot.curb_running:break
            self.assertTrue(env.robot.curb_running)
            cmd=agent.act(dict(o,valid=np.zeros_like(o["valid"])))
            self.assertEqual(cmd,(0.,0.,0.))
            self.assertIsNone(env.robot.curb_policy)
            env.step(cmd)
            self.assertFalse(env.robot.curb_running)
        finally:
            env.close()

    def test_crossing_memory_waits_for_visible_ground(self):
        passage = Passage(Tuning(crossing=True))
        valid = np.ones((12,24), dtype=bool)
        cols = np.tile(np.arange(24),12)

        def see(t, distance=None, stamp=None):
            points = np.tile([1.,0.,0.], (len(cols),1))
            if distance is not None:
                points[:2] = [1.24,distance,.43]
                points[24:26] = [1.24,distance,.32]
            obs = dict(t=t, depth_source_t=stamp if stamp is not None else t)
            return passage.track(obs, 0., points, cols, valid)

        for t, y in enumerate((.74,.72,.67,.59,.47)):
            self.assertFalse(see(.1*t,y))
        self.assertTrue(see(.5,.38))
        self.assertTrue(see(.6,.04))
        self.assertTrue(see(.7))
        self.assertTrue(see(1.5, stamp=.7))
        for n in range(7):
            self.assertTrue(see(1.6+n*.1))
        self.assertFalse(see(2.3))

    def test_no_phantom_motion_from_a_stationary_post(self):
        p = Passage(Tuning(crossing=True))
        cols = np.array([3,3,3,4,4,4])
        valid = np.ones((12,24), dtype=bool)
        for i in range(16):
            stationary = np.tile([1.45-i*.024,.32,.43], (6,1))
            self.assertFalse(p.track(dict(t=i*.1), 0., stationary, cols, valid))

    def test_untrusted_depth_never_restarts_motion(self):
        env,_ = make_env(("regular24","sidewalk","sidewalk",186701), None)
        try:
            p = controller(VISION,OLD,False,dict(crossing=True),plant=env.robot)
            obs = env.reset()
            self.assertGreater(p.act(obs)[0],0.)
            self.assertEqual(p.act(dict(obs,t=.1,depth_source_t=0.)),(0.,0.,0.))
            self.assertEqual(p.act(dict(obs,t=.6,depth_source_t=.1)),(0.,0.,0.))
            missing = dict(obs,t=.7,valid=np.zeros_like(obs["valid"]))
            self.assertEqual(p.act(missing),(0.,0.,0.))
        finally:
            env.close()

    def test_stance_lock_keeps_zero_commands_after_two_deep_frames(self):
        env,_ = make_env(("regular24","sidewalk","sidewalk",186701),None)
        try:
            profile = dict(OLD,descent_speed=.44,level_exit=True)
            p = controller(VISION,profile,True,dict(guard_drop=True,hold=.44),plant=env.robot)
            x = env.reset()
            # A depth discontinuity over both halves of the footprint.
            drop = dict(x,depth=np.full_like(x["depth"],1.35),valid=np.ones_like(x["valid"]))
            for t in (0., .1):
                self.assertEqual(p.act(dict(drop,t=t)),(0.,0.,0.))
            self.assertTrue(p.cliff_latched)
            self.assertEqual(p.act(dict(x,t=.2)),(0.,0.,0.))
            self.assertTrue(p.gait.holding)
            for _ in range(65):
                self.assertFalse(env.robot.step(0.,0.)["fallen"])
            self.assertEqual(env.robot.speed_exceeded+env.robot.position_exceeded,0)
        finally:
            env.close()

    def test_nonfinite_and_unbounded_options_are_invalid(self):
        for kwargs in (dict(turn=np.nan), dict(climb=1.2), dict(high_lift=.20),
                       dict(hold=.85), dict(gains=[1.3]*9), dict(riser_gains=[0.]*8)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                Tuning(**kwargs)

    def test_gait_is_per_robot_and_idle_commands_are_unchanged(self):
        base = source()
        a = GradeFeedback(base, [.3]*9)
        b = GradeFeedback(base, [.1]*9)
        x = np.zeros(48, dtype=np.float32)
        x[6], x[8], x[45] = -.14,-.99,.52
        expected = base.action(x)
        before = x.copy()
        np.testing.assert_array_equal(a.action(x), expected)
        a.active = True
        self.assertTrue(np.isfinite(a.action(x)).all())
        self.assertGreater(a.buffer, 0.)
        np.testing.assert_array_equal(x,before)
        np.testing.assert_array_equal(b.action(x),expected)
        x[45] = 0.
        np.testing.assert_array_equal(a.action(x),base.action(x))
        self.assertEqual(a.buffer,0.)
        with self.assertRaises(ValueError):
            GradeFeedback(base, [np.nan]*9)

    def test_read_only_motion_probe_cannot_change_rollout(self):
        spec = ("regular24","indoor","indoor",186701)
        a, pa = make_env(spec,None)
        b, pb = make_env(spec,None)
        try:
            x,y = a.reset(),b.reset()
            monitor = Motion(b.robot, margins=True)
            b.robot.step = monitor.step
            for _ in range(5):
                x,_ = a.step(pa.act(x))
                y,_ = b.step(pb.act(y))
            np.testing.assert_array_equal(a.robot.data.qpos,b.robot.data.qpos)
            np.testing.assert_array_equal(x["depth"],y["depth"])
            self.assertEqual(len(monitor.rows),25)
            self.assertGreater(monitor.nearest,0.)
        finally:
            a.close()
            b.close()


if __name__ == "__main__":
    unittest.main()
