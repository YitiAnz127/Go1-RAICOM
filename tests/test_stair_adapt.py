"""Go1 stair controller compatibility and physical support checks, without any training."""
from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.util
import json
import math
from types import SimpleNamespace
import unittest

import numpy as np

from course_scene import FOOT_NAMES, SceneGeometry
from stair_actors import load, SHAPES
from stair_balance_control import Balance, clear_riser, center_turn
from stair_support import SupportController, SupportGait, leg_forward, leg_ik
from stair_walk import PACK, scene, select, run_case, StairWalk


@dataclass(frozen=True)
class Response(Balance):
    turn_center: float = 2.6
    toe_advance: float = .37
    turn_gate: float = .52


class StairNumerics(unittest.TestCase):
    def test_descent_selection_uses_registered_height_and_delay(self):
        from stair_walk import select_descent
        g=SceneGeometry(.073,.52,.13,True)
        d={"shallow_descent":{"max_rise":.075,"weights":"shallow"},
           "descent_by_delay":{"0":{"weights":"direct"},"1":{"weights":"delayed"}}}
        self.assertEqual(select_descent(d,g,(0.,0.,0.),0)["weights"],"shallow")
        self.assertEqual(select_descent(d,g,(0.,0.,.004),0)["weights"],"direct")
        self.assertEqual(select_descent(d,g,(0.,0.,-.003),1)["weights"],"delayed")
        self.assertIsNone(select_descent({},g,(0.,0.,0.),1))

    def test_support_changes_only_with_delayed_high_riser(self):
        g=SceneGeometry(.073,.52,.13,True)
        config={"approach":{"traction":.60},"delayed_ascent":{
                "min_rise":.068,"params":{"traction":.35}}}
        self.assertEqual(select(config,g,(0.,0.,0.),0).traction,.6)
        self.assertEqual(select(config,g,(0.,0.,-.006),1).traction,.6)
        self.assertEqual(select(config,g,(0.,0.,.004),1).traction,.35)
        self.assertEqual(config["approach"],{"traction":.6})

    def test_registered_descent_observations_are_causal(self):
        from descent_policy import registration,inputs
        from balance_policy import History,DESCENT_SIZE
        from stair_walk import gait
        sides=np.array([1.,-1.])
        layout=SimpleNamespace(riser=.08,stair_halves=(.55,.43,.31))
        registry=np.array([registration(layout,(0.,0.,0.),s,1) for s in sides])
        raw=np.zeros((2,33),np.float32)
        raw[:,8]=-1.
        pose=np.array([[1.05,s*.05,.52,s*math.pi/2] for s in sides])
        queued=np.zeros((2,12),np.float32)
        v,base,cmd=inputs(History(gait(),2),raw,pose,registry,queued,.61)
        self.assertEqual(v.shape,(2,DESCENT_SIZE))
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(cmd,[[.61,0.,0.]]*2,atol=1.e-6)
        queued[0]=.2
        changed,base2,_=inputs(History(gait(),2),raw,pose,registry,queued,.61)
        np.testing.assert_array_equal(changed[:,:-12],v[:,:-12])
        np.testing.assert_array_equal(base,base2)
        self.assertTrue(np.allclose(changed[0,-12:],.4))
        np.testing.assert_array_equal(changed[1],v[1])

    def test_leg_round_trip(self):
        rng = np.random.default_rng(11821)
        for lateral in (-.08, .08):
            for _ in range(40):
                q = rng.uniform((-.32, .55, -2.18), (.32, 1.13, -1.25))
                x = leg_forward(q, lateral, .213, .213)
                np.testing.assert_allclose(leg_ik(x, lateral, .213, .213), q, atol=1.e-10)

    def test_shank_projection_and_robot_geometry(self):
        import mujoco
        from course_scene import make_scene
        from stair_shin import CALF, RADIUS, segment_gap

        gap, u, ny, nz = segment_gap((0., .08), (.08, 0.), (0., 0.))
        self.assertAlmostEqual(gap, math.sqrt(.0032) - RADIUS)
        self.assertAlmostEqual(u, .5)
        self.assertAlmostEqual(ny, nz)
        self.assertLess(segment_gap((-.03, .01), (.01, -.03), (0., 0.))[0], 0.)
        model, _ = make_scene("stairs", 0, 1, SceneGeometry(.08, .51, .119, True))
        self.assertEqual((model.nq, model.nv, model.nu), (19, 18, 12))
        for leg in FOOT_NAMES:
            body = model.body(leg + "_calf").id
            capsules = [k for k in range(model.ngeom) if model.geom_bodyid[k] == body
                        and model.geom_type[k] == mujoco.mjtGeom.mjGEOM_CAPSULE]
            self.assertEqual(len(capsules), 2)
            for j, k in enumerate(capsules):
                rot = np.empty(9)
                mujoco.mju_quat2Mat(rot, model.geom_quat[k])
                offset = rot.reshape(3, 3)[:, 2] * model.geom_size[k, 1]
                endpoints = model.geom_pos[k] + np.stack((-offset, offset))
                self.assertAlmostEqual(model.geom_size[k, 0], RADIUS)
                self.assertLess(min(np.linalg.norm(endpoints - CALF[j:j + 2]),
                                    np.linalg.norm(endpoints[::-1] - CALF[j:j + 2])), 1.e-9)

    def test_actor_inputs_and_outputs(self):
        policy = load()
        for name, shape in SHAPES.items():
            y = policy(name, np.zeros(shape[0]))
            self.assertEqual(y.shape, (shape[-1],))
            self.assertTrue(np.isfinite(y).all())
            with self.assertRaises(ValueError):
                policy(name, np.full(shape[0], np.nan))

    def test_riser_response_is_local_and_never_lifts_a_support(self):
        layout = SimpleNamespace(riser=.08, stair_halves=(.52, .39, .26))
        feet = np.tile((1.05, .29, .245), (4, 1))
        velocities = {k: SimpleNamespace(data=np.array([0., 0., -.2]))
                      for k in (f"{leg}_global_linvel" for leg in FOOT_NAMES)}
        velocities["RR_global_linvel"].data[2] = 1.
        feet[3, 2] = .33
        data = SimpleNamespace(sensor=velocities.get, geom_xpos=feet)
        sim = SimpleNamespace(data=data, feet_ids=list(range(4)),
                              contact_levels=np.array([-1, 3, -1, -1]))
        cfg = Response()
        base = np.zeros(12, np.float32)
        y = clear_riser(base, cfg, sim, layout, 1, (0., 0., 0.), .12)
        self.assertLess(y[2], 0.)
        np.testing.assert_array_equal(y[3:], 0.)
        np.testing.assert_array_equal(base, 0.)
        for sign in (-1, 1):
            np.testing.assert_array_equal(
                clear_riser(base, cfg, sim, layout, sign, (0., 0., 0.), .9), base)
        feet[:, 1] *= -1.
        np.testing.assert_array_equal(clear_riser(base, cfg, sim, layout, -1, (0., 0., 0.), .12), y)

    def test_turn_is_mirrored_and_velocity_damped(self):
        plan = Response()
        kwargs = dict(to_body=np.eye(2), xy=np.array([1.05, 0.]), bias=(0., 0., 0.), error=.9)
        left = center_turn(np.zeros(3), plan, 1, v=np.zeros(2), **kwargs)
        right = center_turn(np.zeros(3), plan, -1, v=np.zeros(2), **kwargs)
        moving = center_turn(np.zeros(3), plan, 1, v=np.array((.3, 0.)), **kwargs)
        self.assertLess(left[1], 0.)
        self.assertAlmostEqual(left[1], -right[1])
        self.assertLess(moving[0], left[0])
        np.testing.assert_allclose(center_turn(np.zeros(3), replace(plan, turn_center=0.),
                                               1, v=np.zeros(2), **kwargs), 0.)

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Requires optional research packages")
    def test_training_imports_reuse_portable_solver(self):
        import stair_foothold
        import stair_support_dynamics
        self.assertIs(SupportController, stair_support_dynamics.SupportController)
        self.assertIs(SupportGait, stair_support_dynamics.SupportGait)
        self.assertIs(leg_ik, stair_foothold.leg_ik)
        self.assertIs(leg_forward, stair_foothold.leg_forward)


    def test_conditional_plan_uses_registered_geometry_and_a_margin(self):
        g = SceneGeometry(.072, .57, .12, True)
        p = dict(shift=10)
        q = dict(shift=9)
        selector = dict(margin=.08, plans=[p, q],
                        coefficients=[[0.] * 7, [0., .2, 0., 0., 0., 0., 0.]])
        profile = dict(approach=dict(selector=selector))
        self.assertEqual(select(profile, g, (0., 0., 0.), 1).shift, 10)
        self.assertEqual(select(profile, g, (0., 0., .003), 1).shift, 10)
        self.assertEqual(select(profile, replace(g, height=.09), (0., 0., 0.), 1).shift, 9)
        with self.assertRaises(ValueError):
            damaged = dict(selector, coefficients=[[float("nan")] * 7] * 2)
            select(dict(approach=dict(selector=damaged)), g, (0., 0., 0.), 1)

    def test_reproducible_full_starts(self):
        for stress in (True, False):
            entries = [scene(seed, stress) for seed in range(24)]
            self.assertEqual(entries, [scene(seed, stress) for seed in range(24)])
            self.assertEqual({e["case"]["trial"]["side"] for e in entries}, {-1, 1})
            self.assertFalse(any(e["case"]["top_start"] for e in entries))
            self.assertEqual({e["delay"] for e in entries}, {1} if stress else {0, 1})

    @unittest.skipUnless(PACK.exists(), "A frozen deployment pack has not yet been selected")
    def test_course_factory_keeps_the_estimator_separate(self):
        from course_scene import make_scene

        calls = []
        def build(*args):
            model, layout = make_scene(*args)
            calls.append(model)
            return model, layout

        env = StairWalk(scene(2, False), json.loads(PACK.read_text(encoding="utf8")), scene_factory=build)
        self.assertEqual(len(calls), 1)
        self.assertIs(env.sim.model, calls[0])
        self.assertIsNot(env.nominal.model, calls[0])
        self.assertEqual(env.sim.stair_side, -1)

    @unittest.skipUnless(PACK.exists(), "A frozen deployment pack has not yet been selected")
    def test_timed_observation_never_reports_early_success(self):
        times = []
        class Capture:
            def open(self, model):
                self.robot = model
                self.origin = model.data.time

            def capture(self, robot, phase, command):
                if robot is not self.robot:
                    raise AssertionError("Runtime replaced the physical model")
                times.append((robot.data.time - self.origin, phase, command))

        capture = Capture()
        result = run_case(137143, capture=capture, seconds=.20)
        self.assertEqual(len(times), 10)
        self.assertEqual(capture.robot.model.nu, 12)
        self.assertTrue(all(len(x[2]) == 3 and x[1] == "approach" for x in times))
        np.testing.assert_allclose([x[0] for x in times], .02 * np.arange(1, 11), atol=1.e-9)
        self.assertTrue(result["timeout"])
        self.assertFalse(result["stable"] or result["reached"])


if __name__ == "__main__":
    unittest.main()
