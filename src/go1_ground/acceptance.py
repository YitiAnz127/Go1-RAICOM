"""Fixed acceptance cases and mixed-course checks."""
from dataclasses import replace
from .evaluate import SEEDS, CASES, episode_metrics
from .stress import STRESS_CASES, TEST_SEEDS, make_stress_scene, StressEnv

NEW_SEEDS = (9100007, 9100031, 9100067, 9100099)
MIXED_CASES = {"pedestrian_ridge": "pedestrian", "outage_before_edge": "edge"}
PANELS = {
    "regular24": (SEEDS, CASES),
    "historical18": (TEST_SEEDS, STRESS_CASES),
    "independent24": (NEW_SEEDS, STRESS_CASES),
    "mixed8": (NEW_SEEDS, tuple(MIXED_CASES)),
}


def mixed_scene(case, seed, heldout=True):
    scene = make_stress_scene(case, seed, heldout=heldout)
    if case == "pedestrian":
        x0 = scene.feature_x + .85
        return replace(scene, seams=((x0, x0+.16, .052),))
    if case == "edge":
        return replace(scene, feature_x=2.95, feature_end_x=2.95, goal=(3.95, scene.goal[1]),
                       loss_interval=(2.20,4.60))
    raise ValueError(f"No mixed case for {case}")


class MixedEnv(StressEnv):
    def additional_checks(self, rows):
        if self.scene.case == "pedestrian":
            x0,x1,_ = self.scene.seams[0]
            def crossed(x):
                return any(r["input_x"] < x <= r["x"] and
                           max(abs(r["input_y"]),abs(r["y"])) < self.scene.half_width for r in rows)
            return {"crossed_ridge_after_pedestrian": crossed(x0) and crossed(x1)}
        metrics = episode_metrics("depth_loss", self.scene, rows, self.origin)
        checks = {k:v for k,v in metrics["checks"].items() if k not in ("no_fall","no_collision","reached_goal")}
        t0,t1 = self.scene.loss_interval
        missing = [r for r in rows if t0 <= r["input_t"] < t1]
        checks["no_stale_valid_depth_in_outage"] = bool(missing) and all(
            r["input_valid_fraction"]==0. for r in missing)
        return checks
