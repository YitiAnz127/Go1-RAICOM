"""Motion-only scoring adapted from RAICOM pages 8 and 10."""

from dataclasses import dataclass, field

import numpy as np

ALL_FEET = frozenset(range(4))
MAX_POINTS = {"baffle": 20, "stairs": 30, "bar": 10, "dock": 10}


def all_feet_inside(feet_xy, center, half_size, radius):
    feet = np.asarray(feet_xy)
    return bool(feet.shape == (4, 2) and np.all(np.asarray(half_size) - np.abs(feet - center) >= radius))


def is_top_contact(top_z, contact_z, upward_normal):
    # MuJoCo can report the contact midpoint slightly inside either geometry.
    return bool(upward_normal >= 0.85 and abs(top_z - contact_z) <= 0.012)


@dataclass
class CourseJudge:
    kind: str
    hold_ticks: int = 25
    gates: int = 0
    second_feet: set = field(default_factory=set)
    top_feet: set = field(default_factory=set)
    baffle_contacts: set = field(default_factory=set)
    bar_contacts: set = field(default_factory=set)
    airborne: bool = False
    crossed: bool = False
    finished: bool = False
    fallen: bool = False
    holding_ticks: int = 0

    def update(
        self, *, gate=0, second_feet=(), top_feet=(), baffle_contacts=(),
        bar_contacts=(), airborne=False, crossed=False, finished=False,
        fallen=False, holding=False,
    ):
        if gate == self.gates + 1:
            self.gates = gate
        self.second_feet.update(second_feet)
        self.top_feet.update(top_feet)
        self.baffle_contacts.update(baffle_contacts)
        self.bar_contacts.update(bar_contacts)
        self.airborne |= airborne
        self.crossed |= crossed
        self.finished |= finished
        self.fallen |= fallen
        self.holding_ticks = self.holding_ticks + 1 if holding else 0

    @property
    def score(self):
        if self.fallen:
            return 0
        if self.kind == "dock":
            return 10 if self.holding_ticks >= self.hold_ticks else 0
        if not (self.gates >= 2 and self.crossed and self.finished):
            return 0
        if self.kind == "baffle":
            return 20 if not self.baffle_contacts else 0
        if self.kind == "bar":
            return 10 if self.airborne and not self.bar_contacts else 0
        if self.top_feet == ALL_FEET:
            return 30
        return 20 if self.second_feet | self.top_feet == ALL_FEET else 0
