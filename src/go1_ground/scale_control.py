"""Use the extra perception head selectively while preserving stable responses to familiar observations."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .finish_control import Controller as FinishController
from .policy import DEFAULT_MODEL


class CorrectionSession:
    def __init__(self, candidate, reference, weight, margin, heads):
        self.candidate=candidate
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.reference=ort.InferenceSession(str(reference),opts,providers=["CPUExecutionProvider"])
        self.weight=float(weight)
        self.margin=float(margin)
        self.mask=np.asarray(heads,dtype=np.float32).reshape(1,4,1)
        if not (0<=self.weight<=1 and 0<=self.margin<1 and np.isin(self.mask,[0.,1.]).all()):
            raise ValueError("Invalid perception correction configuration")

    def run(self, outputs, feed):
        incumbent=self.reference.run(outputs,feed)[0]
        if self.weight==0:return [incumbent]
        estimate=self.candidate.run(outputs,feed)[0]
        difference=estimate-incumbent
        if self.margin:
            gate=np.clip((np.abs(difference)-self.margin)/.16,0.,1.)
        else:
            gate=1.
        return [incumbent+self.weight*self.mask*gate*difference]


def configure_session(controller, path, overrides):
    config_path=path.with_suffix(".controller.json")
    config=json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    fusion=dict(config.get("fusion",{}))
    fusion.update(overrides or {})
    weight=fusion.get("weight",1.);margin=fusion.get("margin",0.);heads=fusion.get("heads",[1,1,1,1])
    if controller.mode=="learned" and not (weight==1. and margin==0. and list(heads)==[1,1,1,1]):
        reference=path.parent/fusion.get("reference","reference.onnx")
        controller.session=CorrectionSession(controller.session,reference,weight,margin,heads)


class Controller(FinishController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=None, fusion=None):
        path=Path(model_path or DEFAULT_MODEL)
        super().__init__(path,mode,settings,stability)
        configure_session(self,path,fusion)
