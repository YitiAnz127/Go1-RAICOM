"""Calibrated support action after sustained traversing stall and elevated body pitch."""
from dataclasses import dataclass
from pathlib import Path
import json
from .policy import DEFAULT_MODEL
from .recovery_control import Controller as RecoveryController


@dataclass(frozen=True)
class SupportSettings:
    speed: float = .51
    extra_lift: float = .022
    yaw_gain: float = 1.

    def __post_init__(self):
        if not (.22 <= self.speed <= .56 and 0 <= self.extra_lift <= .035 and 0 <= self.yaw_gain <= 1.2):
            raise ValueError("Support command outside the calibrated search range")


class Controller(RecoveryController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=None, support=None):
        model_path = Path(model_path or DEFAULT_MODEL)
        sidecar = model_path.with_suffix(".controller.json")
        cfg = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        super().__init__(model_path, mode, settings, float(cfg.get("stability",1) if stability is None else stability))
        self.support = support or SupportSettings(**cfg.get("support",{}))

    def act(self, obs):
        action = super().act(obs)
        if self.last_reason == "recover_brace":
            return self.support.speed, self.support.yaw_gain * action[1], self.support.extra_lift
        return action
