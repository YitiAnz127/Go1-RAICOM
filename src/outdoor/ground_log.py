"""Record the actual walking run. Side-channel only; never changes the policy."""
from pathlib import Path
import hashlib
import json
import math
import struct
import zlib

import mujoco
import numpy as np

from outdoor_fit import save
from outdoor_capture import select,stats


def png(path,image):
    """Write RGB keyframes without adding imaging packages to the viewer."""
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError("Expected uint8 RGB")
    def chunk(tag,data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data))
    height,width,_=image.shape
    scan=b"".join(b"\0"+line.tobytes() for line in image)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+
                     chunk(b"IHDR",struct.pack(">2I5B",width,height,8,2,0,0,0))+
                     chunk(b"IDAT",zlib.compress(scan,4))+chunk(b"IEND",b""))


class GroundLog:
    """10 Hz sensing log with retrospectively selected 30 cm keyframes."""
    def __init__(self,env,driver,out,mode="rgb"):
        self.path=Path(out)
        self.path.mkdir(parents=True,exist_ok=False)
        self.mode=mode
        self.env=env
        self.driver=driver
        self.frames=[]
        self.qpos=[]
        self.mocap=[]
        self.depth=[]
        self.valid=[]
        self.travel=0.
        self.last_pose=None

    @property
    def last_reason(self):
        return self.driver.last_reason

    def act(self,o):
        action=self.driver.act(o)
        e=self.env
        d=e.robot.data
        cam=e.camera.cam_id
        # Distance by speed integration, not reset at corners. World pose is
        # saved separately as a reference for evaluating odometry and coverage.
        if self.frames:
            prev=self.frames[-1]
            self.travel+=.5*(o["t"]-prev["t_s"])*(prev["speed_mps"]+o["speed"])
        self.qpos.append(d.qpos.copy())
        self.mocap.append((d.mocap_pos.copy(),d.mocap_quat.copy()) if len(d.mocap_pos) else None)
        self.depth.append(o["depth"].astype(np.float32))
        self.valid.append(o["valid"].astype(bool))
        t=float(o["t"])
        sample=dict(index=len(self.frames),t_s=t,source_s=float(o.get("depth_source_t",t)),
                    travel_m=float(self.travel),bin=int(self.travel/.30),
                    speed_mps=float(o["speed"]),gyro_deg_s=float(np.degrees(np.linalg.norm(d.qvel[3:6]))),
                    valid_fraction=float(np.mean(o["valid"])),roll=float(o["roll"]),pitch=float(o["pitch"]),
                    command=list(map(float,action)),behavior=self.last_reason,
                    camera_world_position_m=d.cam_xpos[cam].tolist(),
                    camera_world_rotation=d.cam_xmat[cam].tolist())
        self.frames.append(sample)
        return action

    def images(self,indices):
        model=self.env.robot.model
        visual=mujoco.MjData(model)
        opt=mujoco.MjvOption()
        opt.geomgroup[:]=0
        opt.geomgroup[5]=1
        cam=self.env.camera.cam_id
        with mujoco.Renderer(model,width=464,height=272) as render:
            for i in indices:
                f=self.frames[i]
                visual.qpos[:]=self.qpos[i]
                visual.time=f["t_s"]
                if self.mocap[i] is not None:
                    visual.mocap_pos[:],visual.mocap_quat[:]=self.mocap[i]
                mujoco.mj_fwdPosition(model,visual)
                # Preserve the camera pose actually used at the last MuJoCo
                # sensor stage, which need not equal the integrated qpos pose.
                visual.cam_xpos[cam]=f["camera_world_position_m"]
                visual.cam_xmat[cam]=f["camera_world_rotation"]
                render.update_scene(visual,camera=cam,scene_option=opt)
                f["rgb"]=f"ground_{i:05d}.png"
                png(self.path/f["rgb"],render.render())

    def finish(self,task,seed,result):
        if not self.frames:raise ValueError("Empty run")
        raw=self.path/"observations.npz"
        np.savez_compressed(raw,depth_m=np.stack(self.depth),valid=np.stack(self.valid),
                            qpos=np.stack(self.qpos),t_s=np.array([f["t_s"] for f in self.frames]),
                            source_s=np.array([f["source_s"] for f in self.frames]))
        error=None
        try:
            pairs=select(self.frames)
        except ValueError as exc:
            error=str(exc)
            pairs=[]
        chosen=[p["selected"] for p in pairs]
        reference=[p["reference"] for p in pairs]
        if self.mode=="rgb" and chosen:
            try:self.images(chosen)
            except Exception as exc:error="RGB: "+str(exc)
        save(self.path/"frames.json",dict(frames=self.frames,pairs=pairs))
        summary=dict(scene=task,seed=seed,mode=self.mode,simulation=True,
                     scope="Sparse axial depth in metres, IMU and selected synthetic RGB. World poses for audit only.",
                     rgb_size=[464,272] if self.mode=="rgb" else None,depth_size=[24,12],
                     frames=len(self.frames),images=sum("rgb" in r and (self.path/r["rgb"]).exists() for r in self.frames),
                     bins=len(chosen),duration_s=self.frames[-1]["t_s"],distance_m=self.travel,
                     spacing_limit_m=.4,error=error,reference=stats(self.frames,reference) if chosen else None,
                     selected=stats(self.frames,chosen) if chosen else None,
                     completely_blind=sum(not r["valid_fraction"] for r in self.frames),
                     unusable_keys=sum(self.frames[i]["valid_fraction"]<.14 for i in chosen),
                     observations_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),outcome=result)
        save(self.path/"summary.json",summary)
        if error:raise RuntimeError(f"Capture incomplete; see {self.path/'summary.json'}")
        return summary
