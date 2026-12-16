"""Rendering and damped camera tracking for a read-only MuJoCo display copy."""
import math
import numpy as np
import mujoco


VIEWS = ("跟随视角", "侧面观察", "俯视路线", "前方视角")
PAIR_VIEWS = ("双机全景", "跟随 A", "跟随 B", "俯视对照")


class Camera:
    def __init__(self, ready):
        self.ready = ready
        self.model = ready.model
        self.data = mujoco.MjData(self.model)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = (1, 1, 1, 0, 1, 1)
        self.opt.sitegroup[:] = 0
        self.obstacles = [i for i in range(self.model.ngeom)
                          if self.model.geom(i).name.startswith(("hazard_", "trim_hazard_"))]
        self.renderer = None
        self.last_t = None
        self.frame = None
        self.preset(0)

    def preset(self, index):
        self.index = index
        if self.ready.replay:
            choice = [(90,-54,7.25), (113,-28,2.05), (113,-28,2.05), (90,-89.8,6.8)]
        else:
            case = getattr(self.ready.scene, "case", "")
            follow = {"pedestrian": (76,-17,3.4), "threshold": (62,-22,2.65),
                      "steps":(121,-32,2.65),"hurdle":(86,-16,2.40),
                      "indoor": (60,-26,2.55), "edge": (111,-26,2.25)}.get(case)
            if case in ("sidewalk", "indoor"):
                near = next((b for b in getattr(self.ready.scene, "boxes", ()) if b.name.startswith("hazard_")), None)
                if near:
                    # Watch from across the lane, clear of the first post or chair.
                    az, elev, dist = follow or (111,-20,1.95)
                    follow = (-az if near.y < 0 else az, elev, dist)
            choice = [follow or (111,-20,1.95), (90,-11,1.54), (90,-80,3.7), (154,-18,1.72)]
            if case=="circuit":
                choice=[(-67,-48,2.78),(-90,-26,2.25),(-90,-89.8,6.42),(148,-32,2.4)]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = choice[index]
        self.last_t = None

    def rotate(self, dx, dy):
        self.cam.azimuth = (self.cam.azimuth - dx * .35) % 360.
        self.cam.elevation = float(np.clip(self.cam.elevation - dy*.26, -89.8, -4.))

    def zoom(self, steps):
        self.cam.distance = float(np.clip(self.cam.distance * math.exp(-.135*steps), .68, 14.))

    def update(self, frame):
        self.frame = frame
        d = self.data
        d.qpos[:] = frame.qpos
        if frame.mocap:
            d.mocap_pos[:], d.mocap_quat[:] = frame.mocap
        d.time = frame.t
        # Only positions and transforms are needed. mj_forward would also
        # evaluate contact constraints, costly for the dense 100 m field.
        mujoco.mj_fwdPosition(self.model, d)
        if self.index==2 and getattr(self.ready.scene,"case",None)=="circuit":
            self.cam.lookat[:]=(.30,1.48,0.)
        elif self.ready.replay and self.index in (0,3):
            self.cam.lookat[:] = (-.78, 0., .17)
        else:
            i = 19 if self.ready.replay and self.index == 2 else 0
            target = frame.qpos[i:i+3].copy()
            target[2] -= .075
            if not self.ready.replay and self.ready.scene is not None:
                case = self.ready.scene.case
                lead = {"pedestrian": .72, "indoor": .53, "threshold": .57,"steps":.135,"circuit":0.,
                        "hurdle":.24}.get(case, .35)
                target[0] += (lead,.11,.52,.19)[self.index]
                if self.index == 0 and case == "pedestrian":
                    target[2] += .52
            dt = frame.t - self.last_t if self.last_t is not None else -1.
            if dt < 0 or dt > .24:
                self.cam.lookat[:] = target
            elif dt > 0:
                smooth = 1 - np.exp(-dt / np.array([.095,.14,.22]))
                self.cam.lookat[:] += smooth * (target - self.cam.lookat)
        self.last_t = frame.t

    def clear_sightline(self):
        """Fade a foreground post only while it intersects the camera-to-dog corridor."""
        if not self.obstacles:
            return
        az, elev = np.deg2rad([self.cam.azimuth,self.cam.elevation])
        eye = self.cam.lookat - self.cam.distance * np.array(
            [np.cos(az)*np.cos(elev), np.sin(az)*np.cos(elev), np.sin(elev)])
        target = self.data.qpos[:3]
        v = eye - target
        ids = self.obstacles
        delta = self.data.geom_xpos[ids] - target
        depth = (delta[:,:2] @ v[:2]) / max(.0001, v[:2] @ v[:2])
        lateral = np.abs(delta[:,:2] - depth[:,None]*v[:2])
        size = self.model.geom_size[ids]
        gap = (lateral - size[:,:2]).max(axis=1)
        height = np.abs(delta[:,2]-depth*v[2]) - size[:,2]
        fade = np.clip((.32-gap)/.16,0,1) * np.clip((.35-height)/.2,0,1)
        fade *= np.clip(depth*16,0,1) * np.clip((1.1-depth)*8,0,1)
        self.model.geom_rgba[ids,3] = 1.-.79*fade

    def draw(self, width, height, *, resize=True):
        if not self.renderer or (resize and (width,height) != (self.renderer.width,self.renderer.height)):
            self.close()
            self.renderer = mujoco.Renderer(self.model, height=height, width=width,
                                             max_geom=max(512,self.model.ngeom+64))
        self.clear_sightline()
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.opt)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
