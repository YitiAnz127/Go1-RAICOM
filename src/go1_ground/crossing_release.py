"""Recovered-depth clearance check shared with the local corridor controller."""
from .corridor_upgrade import Controller as CorridorController
from .reacquire import ReacquireMixin


class Controller(ReacquireMixin,CorridorController):
    pass
