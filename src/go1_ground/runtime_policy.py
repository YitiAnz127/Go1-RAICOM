"""Select the controller specified by an ONNX model's configuration."""
import json
from pathlib import Path

from .policy import Controller, DEFAULT_MODEL


def load_policy(path=None, mode="learned"):
    path = Path(path or DEFAULT_MODEL)
    sidecar = path.with_suffix(".controller.json")
    config = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    variant = config.get("variant", "original")
    if mode != "learned" or variant == "original":
        return Controller(path, mode=mode)
    stability = float(config.get("stability", 1.0))
    if variant == "crossing_release":
        from .crossing_release import Controller as Selected
    elif variant == "scaled_temporal":
        from .scaled_temporal import Controller as Selected
    elif variant == "scale":
        from .scale_control import Controller as Selected
    elif variant == "finish":
        from .finish_control import Controller as Selected
    elif variant == "recovery":
        from .recovery_control import Controller as Selected
    elif variant == "stable":
        from .stable_control import StableController as Selected
    else:
        raise ValueError(f"Unknown controller variant {variant!r}")
    return Selected(path, mode=mode, stability=stability)
