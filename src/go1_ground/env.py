"""Observation and step methods shared by the Go1 environments."""

import math
import numpy as np


class WalkEnv:
    def _observe(self):
        data = self.robot.data
        rot = data.xmat[self.body].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        xy = data.xpos[self.body, :2]
        vec = np.asarray(self.scene.goal[:2]) - xy
        angle = math.atan2(vec[1], vec[0]) - yaw
        depth, valid = self.camera.capture(self.t)
        return dict(
            depth=depth,
            valid=valid,
            pitch=math.asin(float(np.clip(-rot[2, 0], -1, 1))),
            roll=math.atan2(rot[2, 1], rot[2, 2]),
            bearing=math.atan2(math.sin(angle), math.cos(angle)),
            distance=float(np.linalg.norm(vec)),
            speed=float(np.linalg.norm(data.qvel[:2])),
            yaw_rate=float(rot[2] @ data.qvel[3:6]),
            t=self.t,
        )

    def step(self, action):
        robot = self.robot
        target_t = robot.data.time + self.dt
        front_x = self._front_x()
        collision = fallen = False
        work_j = 0.0
        while robot.data.time < target_t - 1e-8:
            before = robot.data.time
            state = robot.step(*action)
            work_j += float(state["energy_j"])
            delta = float(robot.data.time - before)
            if not 0 < delta < 0.2:
                raise ValueError("Invalid locomotion period")
            self.t += delta
            front_x = max(front_x, self._front_x())
            collision |= bool(state["collision"])
            fallen |= bool(state["fallen"])
            if fallen or collision:
                break
        obs = self._observe()
        xy = robot.data.xpos[self.body, :2]
        rot = robot.data.xmat[self.body].reshape(3, 3)
        info = dict(
            x=float(xy[0]),
            y=float(xy[1]),
            yaw=math.atan2(rot[1, 0], rot[0, 0]),
            t=self.t,
            speed=obs["speed"],
            work_j=work_j,
            collision=collision,
            fallen=fallen,
            reached=obs["distance"] <= 0.39,
            distance=obs["distance"],
            front_x=self._front_x(),
            max_front_x=front_x,
            valid_fraction=float(np.mean(obs["valid"])),
        )
        return obs, info

    def close(self):
        if hasattr(self.robot, "close"):
            self.robot.close()
