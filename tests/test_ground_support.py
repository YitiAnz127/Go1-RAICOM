"""Verify reinspection of continuous slopes and conservative stopping in the field."""
import unittest
import numpy as np
from src import ROOT
from src.resources import settings
from field_round import full_environment
from ground_support import GroundSupport


class VerifiedRiseTests(unittest.TestCase):
    @staticmethod
    def slope():
        x,y=np.meshgrid(np.arange(.51,1.56,.075),np.arange(-.30,.31,.10))
        x=x.ravel()
        y=y.ravel()
        return x,y,.06+.18*x

    @staticmethod
    def view(watch,t,xyz,*,age=0.,invalid=False):
        x,y,z=xyz
        o=dict(t=t,depth_source_t=t-age,pitch=0.,roll=0.,bearing=0.,
               valid=np.full((12,24),not invalid,bool))
        return watch.obstructed(o,x,y,z,y,np.ones(len(x),bool),True)

    def test_stationary_recheck_needs_a_continuous_fresh_view(self):
        terrain=self.slope()
        guard=GroundSupport(wait=1.)
        for i in range(13):
            self.assertTrue(self.view(guard,i*.1,terrain))
        self.assertFalse(self.view(guard,1.3,terrain))
        self.assertEqual(guard.approvals,1)
        self.assertTrue(self.view(guard,1.4,terrain,age=.10))
        self.assertTrue(self.view(guard,1.5,terrain))
        self.assertTrue(self.view(guard,1.6,terrain,invalid=True))

    def test_walls_unseen_lanes_and_stale_frames_keep_the_stop(self):
        x,y,z=self.slope()
        wall=tuple(np.r_[p,q] for p,q in [(x,[1.04,1.04]),(y,[.08,.08]),(z,[.07,.29])])
        strips=[wall,(x[y>0.],y[y>0.],z[y>0.])]
        for cloud in strips:
            guard=GroundSupport()
            for i in range(22):self.assertTrue(self.view(guard,i*.1,cloud))
            self.assertEqual(guard.approvals,0)
        guard=GroundSupport()
        for i in range(25):self.assertTrue(self.view(guard,.2,(x,y,z)))

    def test_confirmed_gap_does_not_release(self):
        cfg=settings()['field']['profiles']['survey100']
        env,c=full_environment(cfg,'mixed',21106017,True)
        try:
            o=env.reset()
            c.drop=True
            c.latch=True
            for i in range(42):
                self.assertEqual(c.act(dict(o,t=i*.1)),(0.,0.,0.))
            self.assertTrue(c.latch)
        finally:env.close()


class ActiveFieldPolicyTests(unittest.TestCase):
    def test_friction_choice_and_drive_are_preserved_by_terrain_confirmation(self):
        cfg=settings()['field']['profiles']['survey100']
        for seed,expected in [(21106017,'loose'),(21106018,'firm')]:
            e,c=full_environment(cfg,'mixed',seed,True)
            try:
                o=e.reset()
                w=e.robot.walk
                self.assertEqual(w.observer.at,15)
                self.assertEqual(w.band,expected)
                self.assertEqual(e.robot.data.time,0.)
                self.assertEqual(w.controller.net.path.resolve(),(ROOT/cfg['weights']).resolve())
                selected=cfg['adaptation'][expected]['response']['weights']
                self.assertEqual(w.response.net.path.resolve(),(ROOT/selected).resolve())
                args=cfg['adaptation'].get('ground_support')
                if args:
                    self.assertEqual(c.track.watcher.wait,args['wait'])
                    self.assertEqual(c.track.watcher.approvals,0)
                else:
                    self.assertIsNone(c.track.watcher)
            finally:e.close()

    def test_sensor_delay_does_not_introduce_a_new_leg_command(self):
        cfg=settings()['field']['profiles']['survey100']
        base={k:v for k,v in cfg.items() if k!='adaptation'}
        e,c=full_environment(cfg,'mixed',21106017,True)
        b,d=full_environment(base,'mixed',21106017,True)
        try:
            o=e.reset()
            p=b.reset()
            self.assertEqual(e.robot.walk.band,'loose')
            for _ in range(25):
                cmd=c.act(dict(o,depth_source_t=o['t']-.1))
                original=d.act(dict(p,depth_source_t=p['t']-.1))
                self.assertFalse(c.track.synchronized)
                np.testing.assert_array_equal(cmd,original)
                o,_=e.step(cmd)
                p,_=b.step(original)
                np.testing.assert_array_equal(e.robot.data.qpos,b.robot.data.qpos)
                np.testing.assert_array_equal(e.robot.data.qvel,b.robot.data.qvel)
        finally:
            e.close()
            b.close()
