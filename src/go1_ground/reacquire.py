"""Confirm clearance of the intended walking corridor after prolonged loss of depth."""
import math
import json
from pathlib import Path
from .policy import DEFAULT_MODEL
import numpy as np

from .policy import project
from .scaled_temporal import Controller as SemanticController


class ReacquireMixin:
    def __init__(self,model_path=None,*args,clear_time=None,**kwargs):
        path=Path(model_path or DEFAULT_MODEL)
        super().__init__(path,*args,**kwargs)
        config=path.with_suffix(".controller.json")
        default=json.loads(config.read_text(encoding="utf-8")).get("clear_time",.43) if config.is_file() else .43
        self.clear_time=float(default if clear_time is None else clear_time)
        if not .3<=self.clear_time<=1.5:raise ValueError("Invalid post-outage clearance confirmation time")
        self.lost_since = None
        self.reacquiring = False
        self.clear_since_reacquire = None

    def act(self,obs):
        action=super().act(obs)
        t=float(obs["t"])
        depth=np.asarray(obs["depth"])
        valid=np.asarray(obs["valid"],bool) & np.isfinite(depth) & (depth>0)
        if self.mode!="learned":
            return action
        if not valid.any():
            if self.lost_since is None:
                self.lost_since=t
            if t-self.lost_since>=.65:
                self.reacquiring=True
            self.clear_since_reacquire=None
            return action
        self.lost_since=None
        if not self.reacquiring:
            return action
        if self.last_reason in ("downward_edge","missing_depth"):
            self.clear_since_reacquire=None
            return action
        timed=self._capture_pose_for_reacquire(obs)
        x,y,z=project(depth,valid,*timed).T
        bearing=np.clip(obs["bearing"],-.65,.65)
        c,s=math.cos(bearing),math.sin(bearing)
        forward=x*c+y*s
        lateral=-x*s+y*c
        occupancy=(forward>.30)&(forward<1.65)&(np.abs(lateral)<.44)&(z>.20)&(z<1.5)
        enough=valid[-5:,6:18].mean()>=.50
        if enough and np.count_nonzero(occupancy)<2 and self.last_reason!="crossing_person":
            if self.clear_since_reacquire is None:self.clear_since_reacquire=t
            if t-self.clear_since_reacquire>=self.clear_time:
                self.reacquiring=False
                return action
        else:
            self.clear_since_reacquire=None
        self.last_reason="reacquire_clearance"
        return (0.,0.,0.)

    def _capture_pose_for_reacquire(self,obs):
        history=np.asarray(self.attitudes)
        stamp=float(obs.get("depth_source_t",obs["t"]))
        if history.size and history[0,0]<=stamp<=history[-1,0]:
            return (np.interp(stamp,history[:,0],history[:,1]), np.interp(stamp,history[:,0],history[:,2]))
        return obs["roll"],obs["pitch"]


class Controller(ReacquireMixin,SemanticController):
    pass
