"""Mini2 speed profiles, furniture maps and scoring copied from the original project.

Source: the project's earlier Mini2 locomotion/evaluate.py benchmark.
No robot model or weight is imported from Mini2.
"""

import math
import numpy as np


# cx, cy, half-width, half-depth in metres. The first stool obstructs the direct route.
FURNITURE = ((1.20, 0.0, 0.18, 0.23), (1.95, 0.76, 0.19, 0.22), (2.55, -0.25, 0.22, 0.18))
START = (0.0, 0.0, 0.0)
GOAL = (3.45, 0.05)
COURSES = {
    "furniture": (FURNITURE, GOAL),
    "furniture_left": (
        ((0.98, 0.08, 0.23, 0.26), (1.70, -0.74, 0.22, 0.16), (2.50, 0.38, 0.21, 0.24)),
        (3.35, 0.58),
    ),
}
EVALUATION_SEEDS = (31091, 67003, 99173)
GOAL_TOLERANCE = 0.22
FOOTPRINT_MARGIN = 0.43
COMMANDS = {
    "straight": ((8.0, 0.13, 0.0),),
    "turns": ((2.0, 0.10, 0.0), (4.0, 0.10, 0.50), (4.0, 0.10, -0.50)),
    "speed_changes": ((3.0, 0.07, 0.0), (4.0, 0.18, 0.0), (3.0, 0.10, 0.0)),
}
# Stable, forward-moving command episodes must track both quantities.
TRACKING_LIMITS = {"vx_mae_m_s": 0.065, "wz_mae_rad_s": 0.27}


def ray_range(origin, direction, obstacles, limit, padding=0.0):
    """Distance to first axis-aligned rectangle hit along a unit direction."""
    nearest = limit
    for cx, cy, hx, hy in obstacles:
        entry, leave = 0.0, nearest
        for p, v, c, h in zip(origin, direction, (cx, cy), (hx, hy)):
            low, high = c - h - padding, c + h + padding
            if abs(v) < 1e-10:
                if p < low or p > high:
                    leave = -1.0
                    break
            else:
                a, b = (low - p) / v, (high - p) / v
                entry, leave = max(entry, min(a, b)), min(leave, max(a, b))
        if entry <= leave:
            nearest = min(nearest, entry)
    return nearest


def furniture_path(obstacles, start=START[:2], goal=GOAL):
    """Shortest visible-corner route on the mapped floor, inflated for the body."""
    from heapq import heappop, heappush

    points = [tuple(start), tuple(goal)]
    for cx, cy, hx, hy in obstacles:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                points.append((cx + sx * (hx + FOOTPRINT_MARGIN), cy + sy * (hy + FOOTPRINT_MARGIN)))
    queue = [(0.0, 0, (0,))]
    visited = set()
    while queue:
        distance, current, path = heappop(queue)
        if current == 1:
            return [points[i] for i in path]
        if current in visited:
            continue
        visited.add(current)
        for i, other in enumerate(points):
            if i in visited:
                continue
            delta = np.subtract(other, points[current])
            length = float(np.linalg.norm(delta))
            free = ray_range(points[current], delta / length, obstacles, length, FOOTPRINT_MARGIN - 1e-4)
            if free >= length:
                heappush(queue, (distance + length, i, path + (i,)))
    raise RuntimeError("No footprint-clear route to the furniture goal")


def course_command(position, yaw, waypoint, obstacles):
    """Ideal planar range fan computed from obstacle geometry and measured base pose."""
    delta = np.subtract(waypoint, position)
    bearing = math.atan2(delta[1], delta[0]) - yaw
    error = math.atan2(math.sin(bearing), math.cos(bearing))
    bearings = np.radians((-25.0, -12.0, 0.0, 12.0, 25.0)) + yaw
    ranges = [ray_range(position, (math.cos(a), math.sin(a)), obstacles, 3.0) for a in bearings]
    speed = min(0.15, 0.6 * float(np.linalg.norm(delta)))
    speed *= max(0.0, 1.0 - abs(error) / 1.15) * np.clip((min(ranges[1:4]) - 0.21) / 0.28, 0.0, 1.0)
    return (float(speed), float(np.clip(1.6 * error, -0.67, 0.67))), min(ranges)


def score_commands(rows, dt, horizon):
    a = np.asarray([r[:11] for r in rows], dtype=float)
    vx_mae = float(np.mean(abs(a[:, 2] - a[:, 4])))
    wz_mae = float(np.mean(abs(a[:, 3] - a[:, 6])))
    distance = float(a[:, 10].sum())
    segments_measured = []
    for j in np.unique(a[:, 1]):
        s = a[a[:, 1] == j]
        segments_measured.append(
            dict(
                segment=int(j),
                seconds=len(s) * dt,
                commanded_vx=float(s[:, 2].mean()),
                observed_vx=float(s[:, 4].mean()),
                commanded_wz=float(s[:, 3].mean()),
                observed_wz=float(s[:, 6].mean()),
            )
        )
    # Signed segment checks prevent a straight-line or wrong-direction gait from passing turns.
    direction_ok = all(
        abs(s["commanded_wz"]) < 0.25
        or s["commanded_wz"] * s["observed_wz"] >= 0.25 * s["commanded_wz"] ** 2
        for s in segments_measured
    )
    progress_ok = float(a[:, 4].sum()) >= 0.5 * float(a[:, 2].sum())
    command_ok = (
        len(rows) == horizon
        and progress_ok
        and direction_ok
        and vx_mae <= TRACKING_LIMITS["vx_mae_m_s"]
        and wz_mae <= TRACKING_LIMITS["wz_mae_rad_s"]
    )
    return {
        "vx_mae_m_s": vx_mae,
        "wz_mae_rad_s": wz_mae,
        "distance_m": distance,
        "segment_means": segments_measured,
        "direction_ok": bool(direction_ok),
        "progress_ok": bool(progress_ok),
        "command_ok": bool(command_ok),
    }
