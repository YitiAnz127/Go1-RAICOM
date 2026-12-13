"""Versioned physical command envelope shared by training and simulation replays."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def hardware():
    return json.loads((Path(__file__).resolve().parents[2] / "go1_hardware.json").read_text(encoding="utf-8"))


def limits_for(model):
    spec = hardware()
    order = [model.joint(int(i)).name for i in model.actuator_trnid[:, 0]]
    if order != spec["joint_order"]:
        raise ValueError(f"Go1 actuator order mismatch: {order}")
    if not np.allclose(model.actuator_forcerange[:, 1], spec["effort_limits_nm"]):
        raise ValueError("Expected the Go1 effort limits")
    return np.asarray(spec["training_command_limits_rad"])
