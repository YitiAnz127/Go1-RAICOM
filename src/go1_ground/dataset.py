"""Shared camera pose and labels. The caller supplies the Go1 joint pose."""
import numpy as np
HEADS = ("free", "lift", "drop", "person")


def camera_pose(data, xy, z, angles):
    roll, pitch, yaw = angles
    sr, sp, sy = np.sin(np.array(angles) / 2)
    cr, cp, cy = np.cos(np.array(angles) / 2)
    data.qpos[:3] = (*xy, z)
    data.qpos[3:7] = (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )
