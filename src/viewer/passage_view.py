"""Side-by-side replay of two server-verified MuJoCo trajectories on one Go1 course."""
import copy
import json
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np
from course_scene import baffle_layout, stair_layout, SceneGeometry, add_box
from inspection_env import VENDOR

OFFSETS=(1.25,-1.25)
COLORS=(".84 .39 .14 1",".05 .52 .55 1")


def build(metadata, *, styled=False):
    assets=VENDOR/"assets/go1"
    root=ET.parse(assets/"walk.xml").getroot()
    # Poses are already integrated. Only use forward kinematics during display.
    for tag in ("sensor","actuator","keyframe"):
        for item in root.findall(tag):root.remove(item)
    world=root.find("worldbody")
    body=world.find("body")
    twin=copy.deepcopy(body)
    world.append(twin)
    for part in twin.iter():
        if "name" in part.attrib:part.set("name","second_"+part.get("name"))
    entry=metadata["episode"]
    walk=entry["walk"]
    trial=entry["stairs"]["case"]
    for i,(dy,rig) in enumerate(zip(OFFSETS,(body,twin))):
        # The coloured band and strip are visual annotations only.
        tag=add_box(rig,f"band_{i}",(0.,0.,.064),(.125,.049,.005),COLORS[i],contact=False)
        tag.set("group","0")
        chamber=ET.Element("worldbody")
        baffle_layout(chamber,walk["level"],walk["side"])
        stair_layout(chamber,trial["trial"]["level"],trial["trial"]["side"],SceneGeometry(**trial["geometry"]))
        for g in chamber.findall("geom"):
            x,y,z=map(float,g.get("pos").split())
            if g.get("name","").startswith("baffle"):x+=metadata["offset"]
            g.set("pos",f"{x} {y+dy} {z}")
            g.set("name",f"lane_{i}_"+g.get("name"))
            g.set("rgba",(".50 .52 .54 1" if "baffle" in g.get("name") else ".22 .28 .32 1"))
            world.append(g)
        add_box(world,f"trackmark_{i}",(-1.85,dy-.82,.001), (1.22,.021,.001),COLORS[i],contact=False)
    if styled:
        from src.viewer.scenery import decorate
        decorate(root, None, "passage")
    meshes={m.get("file"):(assets/"assets"/m.get("file")).read_bytes() for m in root.findall("asset/mesh")}
    model=mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"),assets=meshes)
    if model.nq!=38:raise ValueError("Go1 display pose layout changed")
    return model


def load_pair(path):
    path=Path(path)
    cfg=json.loads((path/"passage.json").read_text(encoding="utf8"))
    f=path/"paired_poses.npz"
    if hashlib.sha256(f.read_bytes()).hexdigest()!=cfg["poses_sha"]:
        raise ValueError("Unexpected trajectory SHA-256")
    arrays=[]
    with np.load(f,allow_pickle=False) as z:
        for j,dy in enumerate(OFFSETS):
            q=z[f"q{j}"].astype(np.float64)
            entry=cfg["results"][str(j)]
            if q.ndim!=2 or q.shape[1]!=19 or not np.isfinite(q).all() or len(q)*10!=entry["substeps"]:
                raise ValueError("Invalid simulation trace")
            if not np.allclose(np.linalg.norm(q[:,3:7],axis=1),1.,atol=1.e-5):
                raise ValueError("Invalid body orientation")
            q[:,1]+=dy
            arrays.append(q)
    return cfg,arrays


def describe(r,t):
    if t>=r["total_s"]-1.e-5:
        if r["stable"]:return "Stable"
        if r["fall"]:return "Fall"
        if r["limits"]:return "Joint limit"
        return "Incomplete"
    if t<=r["baffle_exit"]["t"]:return "Slalom"
    if t<=r["at_stairs"]["t"]:return "Align"
    if r.get("tail") and t>r["total_s"]-1.:return "Settle"
    return "Stairs"


def check_replay(folder, *, seconds=40.):
    config,poses=load_pair(folder)
    dt=float(config["dt"])
    count=max(1,min(int(seconds/dt),max(map(len,poses))))
    m=build(config)
    d=mujoco.MjData(m)
    def paint(i):
        d.qpos[:19]=poses[0][min(i,len(poses[0])-1)]
        d.qpos[19:]=poses[1][min(i,len(poses[1])-1)]
        d.time=(i+1)*dt
        mujoco.mj_forward(m,d)
    paint(0)
    print("Go1 同场 9 cm 三级台阶仿真回放 | 橙色 A 直接切换，青色 B 减速对齐。结束后保留末帧。",flush=True)
    for i in range(count):
        paint(i)
        if not np.isfinite(d.xpos).all():raise ValueError("Broken kinematics")
    print(json.dumps(dict(frames=count,case=config["results"]["0"]["case_id"],
                          stable=[r["stable"] for r in config["results"].values()])))
