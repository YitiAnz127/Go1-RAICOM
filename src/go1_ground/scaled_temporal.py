"""Combine scale_control perception fusion and the optional temporal cruise correction."""
from pathlib import Path

from .policy import DEFAULT_MODEL
from .scale_control import configure_session
from .temporal_control import Controller as TemporalController


class Controller(TemporalController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=None,
                 fusion=None, alpha=None, **kwargs):
        path = Path(model_path or DEFAULT_MODEL)
        super().__init__(path, mode, settings, stability=stability, alpha=alpha, **kwargs)
        configure_session(self, path, fusion)
