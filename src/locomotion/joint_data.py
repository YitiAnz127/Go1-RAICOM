"""Fixed-seed course catalogs for direct Go1 joint training and evaluation."""

from dataclasses import asdict, dataclass

import numpy as np

from course_scene import CourseTrial, SceneGeometry, panel as old_panel

TRAIN_SEED = 20261209
STAGES = 3
CASES_PER_STAGE = 2304


@dataclass(frozen=True)
class JointCase:
    case_id: str
    stage: int
    trial: CourseTrial
    geometry: SceneGeometry | None = None
    top_start: bool = False
    height_bias: float = 0.0
    height_noise: float = 0.0
    trigger_offset: float = 0.0

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, row):
        fields = dict(row)
        fields["trial"] = CourseTrial(**row["trial"])
        if row["geometry"] is not None:
            fields["geometry"] = SceneGeometry(**row["geometry"])
        return cls(**fields)


def training_cases(task, case_count=CASES_PER_STAGE):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_SEED, int(task == "bar")]))
    cases = []
    for stage in range(STAGES):
        if task == "stairs":
            heights = ((0.024, 0.032, 0.041), (0.032, 0.043, 0.054, 0.064),
                       (0.036, 0.048, 0.054, 0.064, 0.076, 0.087))[stage]
        else:
            heights = ((0.014, 0.022, 0.032), (0.023, 0.033, 0.042, 0.051),
                       (0.024, 0.038, 0.047, 0.055, 0.063, 0.072))[stage]
        for i in range(case_count):
            height = float(rng.choice(heights))
            side = int(rng.choice((-1, 1)))
            kind = "stairs" if task == "stairs" else str(rng.choice(("bar_start", "bar_finish")))
            turn = task == "stairs" and rng.random() < (0.32, 0.65, 0.75)[stage]
            outer = float(rng.choice(((0.58, 0.63), (0.54, 0.59, 0.64), (0.51, 0.56, 0.61))[stage]))
            tread = float(rng.choice((0.11, 0.13, 0.15)))
            if task == "bar":
                bar_x = float(rng.choice((0.69, 0.75, 0.84) if kind == "bar_start" else (0.88, 0.94, 1.05)))
            else:
                bar_x = 0.0
            cases.append(JointCase(
                case_id=f"{task}-{stage}-{i:04d}", stage=stage,
                trial=CourseTrial(
                    kind, stage, side, float(rng.uniform(0.53 - 0.045 * stage, 1.07 + 0.04 * stage)),
                    float(rng.uniform(0, 0.55 + 0.24 * stage)), float(rng.uniform(-0.11, 0.11)),
                    float(rng.uniform(-0.17 - 0.04 * stage, 0.17 + 0.04 * stage)),
                ),
                geometry=SceneGeometry(height, outer, tread, turn, bar_x),
                top_start=bool(turn and rng.random() < (0.37, 0.35, 0.19)[stage]),
                height_bias=float(rng.uniform(-0.006 - 0.003 * stage, 0.006 + 0.003 * stage)),
                height_noise=float(0.003 + 0.003 * stage),
                trigger_offset=float(rng.choice((-0.038, -0.020, 0.0, 0.020, 0.038))) if task == "bar" else 0.0,
            ))
    return cases


def previous_cases(task, split="test"):
    return [
        JointCase(f"previous-{split}-{i}", 2, trial)
        for i, trial in enumerate(old_panel(split))
        if trial.kind == "stairs" and task == "stairs" or trial.kind.startswith("bar") and task == "bar"
    ]


def new_cases(task, split):
    """Evaluation geometries and disturbances drawn independently of the training catalog."""
    panel_seed = {"validation": 840113, "test": 840127}
    rng = np.random.default_rng(panel_seed[split])
    cases = []
    heights = (0.034, 0.052, 0.074) if task == "stairs" else (0.027, 0.045, 0.066)
    repeats = 4 if split == "validation" else 8
    for level, height in enumerate(heights):
        for i in range(repeats):
            side = (-1, 1)[i % 2]
            kind = "stairs" if task == "stairs" else ("bar_start", "bar_finish")[i % 2]
            turn = task == "stairs" and (level > 0 or i % 4 == 3)
            bar_x = 0.0 if task == "stairs" else (0.72, 0.98)[i % 2]
            cases.append(JointCase(
                case_id=f"fresh-{split}-{level}-{i:02d}", stage=level,
                trial=CourseTrial(
                    kind, level, side, float(rng.uniform(0.43, 1.15)), float(rng.uniform(0.0, 0.95)),
                    float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.23, 0.23)),
                ),
                geometry=SceneGeometry(height, (0.535, 0.605)[i % 2], (0.125, 0.145)[i % 2], turn, bar_x),
                height_bias=float(rng.uniform(-0.010, 0.010)),
            ))
    return cases
