"""One bounded stream per scene. Physics runs off the Qt thread, GL stays on it."""
from dataclasses import dataclass
from queue import Queue, Empty, Full
from threading import Event, Thread
import traceback
import numpy as np

from src.viewer.catalog import MANUAL


@dataclass
class Ready:
    model: object
    goal: object = None
    scene: object = None
    replay: object = None


@dataclass
class Frame:
    t: float
    qpos: np.ndarray
    speed: float
    action: str
    mocap: object = None
    command: tuple = ()
    envelope: tuple = ()


@dataclass
class Finish:
    message: str
    error: str = ""


class Cancelled(Exception):
    pass


class Run:
    def __init__(self, args):
        self.args = args
        self.command = (0.,0.,0.)
        self.queue = Queue(maxsize=2 if args.case in MANUAL else 12)
        self.stop = Event()
        self.worker = Thread(target=self._simulate, name="Go1-" + args.case, daemon=True)
        self.origin = None
        self.worker.start()

    def _send(self, payload):
        while not self.stop.is_set():
            try:
                self.queue.put(payload, timeout=.04)
                return
            except Full:
                pass
        raise Cancelled()

    def _simulate(self):
        try:
            from src.viewer.runner import run
            if not self.stop.is_set():
                self._send(Finish(run(self.args, self)))
        except Cancelled:
            pass
        except Exception as exc:
            if not self.stop.is_set():
                try:
                    self._send(Finish(str(exc) or type(exc).__name__, traceback.format_exc()))
                except Cancelled:
                    pass

    def open(self, robot, scene=None):
        from src.viewer.scenery import display_model
        if self.stop.is_set():
            raise Cancelled()
        model = display_model(robot, scene, self.args.case)
        self._send(Ready(model, getattr(scene, "goal", None), scene))

    def capture(self, robot, action, command=()):
        d = robot.data
        if self.origin is None:
            self.origin = d.time - .02
        mocap = (d.mocap_pos.copy(), d.mocap_quat.copy()) if len(d.mocap_pos) else None
        rate=getattr(robot,"peak_rate",getattr(robot,"max_speed",None))
        effort=getattr(robot,"peak_effort",getattr(robot,"max_effort",None))
        guards=getattr(robot,"command_limits",None)
        envelope=()
        if rate is not None and effort is not None and guards is not None:
            margin=min(np.min(d.qpos[7:19]-guards[:,0]),np.min(guards[:,1]-d.qpos[7:19]))
            envelope=(float(rate),float(effort),float(margin))
        self._send(Frame(round(d.time-self.origin, 8), d.qpos.copy(),
                         float(np.linalg.norm(d.qvel[:2])), action, mocap, command,envelope))

    def replay(self, path, seconds):
        from passage_view import build, load_pair
        config, poses = load_pair(path)
        dt = float(config["dt"])
        count = max(1, min(int(seconds/dt), max(map(len,poses))))
        self._send(Ready(build(config, styled=True), replay=(config, poses, dt, count)))

    def request_stop(self):
        self.command = (0.,0.,0.)
        self.stop.set()

    def close(self):
        self.request_stop()
        self.worker.join()
        while True:
            try:
                self.queue.get_nowait()
            except Empty:
                break


def replay_frame(replay, index):
    from passage_view import describe
    config, poses, dt, count = replay
    i = max(0, min(index, count-1))
    t = dt*(i+1)
    positions = [p[min(i, len(p)-1)] for p in poses]
    phases = tuple(describe(config["results"][str(j)], t) for j in (0,1))
    return Frame(t, np.concatenate(positions), 0., "replay", command=phases)
