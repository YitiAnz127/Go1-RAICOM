"""Fast viewer tests without a window, network, hardware or training."""
import contextlib
from io import StringIO
import json
from pathlib import Path
import unittest

import numpy as np

from src import ROOT
from src.resources import check, settings
from src.viewer.catalog import BY_ID, SCENES, parse
from src.viewer.stream import Finish, Frame, Ready, Run, replay_frame


class ViewerTests(unittest.TestCase):
    def test_number_mapping(self):
        self.assertEqual(len(SCENES),19)
        self.assertEqual(set(BY_ID), set(range(19)))
        for i,s in BY_ID.items():
            self.assertEqual(parse([str(i)]).case, s.case)
        self.assertEqual(parse(["16"]).field_policy, "classic")
        self.assertEqual(parse(["18"]).field_policy, "candidate")
        self.assertEqual(parse(["--case","survey","--field-policy","candidate"]).scene.number,18)
        self.assertEqual(parse([]).case, "sidewalk")

    def test_bad_arguments_do_not_enter_a_different_scene(self):
        for tokens in (["19"],["-1"],["15","--stress"],["--case","sidewalk","17"],
                       ["--seconds","nan"],["--seconds","0"],["--seed","-2"],
                       ["--case","survey100","--surface","roots"]):
            with self.subTest(args=tokens), contextlib.redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    parse(tokens)
                self.assertEqual(exc.exception.code,2)

    def test_viewer_release_and_local_models_agree(self):
        portable = json.loads((ROOT / "runs/viewer.json").read_bytes())
        self.assertEqual(check(), len(portable["sha256"]))
        for key in ("revision", "motion", "imitation", "manual_feedback","terrain_model","terrain_profile"):
            self.assertEqual(portable[key],settings()[key])
        for key in ("motion","terrain_model","terrain_profile"):
            self.assertEqual(portable[key],settings(prior=True)[key])
        for key in ("terrain_model","manual_feedback","hardware"):
            self.assertIn(portable[key],portable["sha256"])
        for name in ("squat.npz","selection.json"):
            self.assertIn((Path(portable["imitation"]["directory"])/name).as_posix(),portable["sha256"])

    def test_terrain_stream_uses_five_ticks_per_observation(self):
        run = Run(parse(["1","--seconds","0.2"]))
        try:
            first = run.queue.get(timeout=20)
            self.assertIsInstance(first,Ready)
            frames = [run.queue.get(timeout=10) for _ in range(10)]
            self.assertTrue(all(isinstance(f,Frame) for f in frames))
            np.testing.assert_allclose([f.t for f in frames], np.arange(1,11)*.02)
            self.assertFalse(np.shares_memory(frames[0].qpos,frames[1].qpos))
            self.assertIsInstance(run.queue.get(timeout=10),Finish)
        finally:
            run.close()
        self.assertFalse(run.worker.is_alive())

    def test_cancel_while_queue_is_full(self):
        run = Run(parse(["9"]))
        try:
            self.assertIsInstance(run.queue.get(timeout=20),Ready)
            self.assertIsInstance(run.queue.get(timeout=10),Frame)
        finally:
            run.close()
        self.assertFalse(run.worker.is_alive())

    def test_comparison_freezes_one_lane_and_keeps_the_other_moving(self):
        from passage_view import load_pair
        cfg, p = load_pair(ROOT / "runs/pass_equal_verified_dec13")
        replay = cfg, p, cfg["dt"], max(map(len,p))
        first = replay_frame(replay,len(p[0]))
        later = replay_frame(replay,len(p[0])+50)
        np.testing.assert_equal(first.qpos[:19],later.qpos[:19])
        self.assertGreater(np.linalg.norm(first.qpos[19:]-later.qpos[19:]),.01)
        self.assertEqual(replay_frame(replay,100000).command, ("Fall","Stable"))
