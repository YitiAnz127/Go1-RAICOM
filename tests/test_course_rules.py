import unittest

import numpy as np

from course_rules import CourseJudge, all_feet_inside, is_top_contact


class CourseRulesTests(unittest.TestCase):
    def test_touching_a_baffle_removes_the_whole_baffle_score(self):
        judge = CourseJudge("baffle")
        judge.update(gate=1, baffle_contacts={12})
        judge.update(gate=2, crossed=True, finished=True)
        self.assertEqual(judge.score, 0)

    def test_crossing_from_entrance_to_exit_scores_twenty(self):
        judge = CourseJudge("baffle")
        judge.update(gate=1)
        judge.update(gate=2, crossed=True, finished=True)
        self.assertEqual(judge.score, 20)

    def test_crossing_from_the_side_does_not_score(self):
        judge = CourseJudge("baffle")
        judge.update(gate=2, crossed=True, finished=True)
        self.assertEqual(judge.score, 0)

    def test_second_and_top_level_foot_histories_are_counted_per_foot(self):
        judge = CourseJudge("stairs")
        judge.update(gate=1, second_feet={0, 1})
        judge.update(gate=2, top_feet={2, 3}, crossed=True, finished=True)
        self.assertEqual(judge.score, 20)

    def test_top_score_requires_all_four_feet_and_a_completed_descent(self):
        judge = CourseJudge("stairs")
        judge.update(gate=1, top_feet={0, 1})
        judge.update(top_feet={2, 3})
        self.assertEqual(judge.score, 0)
        judge.update(gate=2, crossed=True, finished=True)
        self.assertEqual(judge.score, 30)

    def test_fall_invalidates_stairs_even_after_all_four_top_contacts(self):
        judge = CourseJudge("stairs")
        judge.update(gate=1, top_feet={0, 1, 2, 3})
        judge.update(gate=2, crossed=True, finished=True, fallen=True)
        self.assertEqual(judge.score, 0)

    def test_step_contact_requires_top_position_and_upward_normal(self):
        self.assertTrue(is_top_contact(0.12, 0.119, 0.98))
        self.assertFalse(is_top_contact(0.12, 0.119, 0.0))
        self.assertFalse(is_top_contact(0.12, 0.065, 0.98))

    def test_bar_requires_a_flight_phase_and_no_contact(self):
        judge = CourseJudge("bar")
        judge.update(gate=1)
        judge.update(gate=2, crossed=True, finished=True)
        self.assertEqual(judge.score, 0)
        judge = CourseJudge("bar")
        judge.update(gate=1, airborne=True)
        judge.update(gate=2, crossed=True, finished=True)
        self.assertEqual(judge.score, 10)
        judge.update(bar_contacts={0})
        self.assertEqual(judge.score, 0)

    def test_docking_requires_all_foot_discs_inside_and_a_stable_hold(self):
        feet = np.array([[0.229, 0.1], [-0.19, 0.1], [-0.18, -0.12], [0.18, -0.12]])
        self.assertFalse(all_feet_inside(feet, np.zeros(2), (0.25, 0.35), 0.023))
        feet[0, 0] = 0.220
        self.assertTrue(all_feet_inside(feet, np.zeros(2), (0.25, 0.35), 0.023))
        judge = CourseJudge("dock", hold_ticks=3)
        for _ in range(2):
            judge.update(holding=True)
        self.assertEqual(judge.score, 0)
        judge.update(holding=False)
        judge.update(holding=True)
        self.assertEqual(judge.score, 0)
        for _ in range(2):
            judge.update(holding=True)
        self.assertEqual(judge.score, 10)


if __name__ == "__main__":
    unittest.main()
