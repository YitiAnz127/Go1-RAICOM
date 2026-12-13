"""Short-range obstacle memory from camera returns and local odometry."""

from heapq import heappop, heappush
import math

import numpy as np


class LocalAvoidance:
    def __init__(self):
        self.cells = {}
        self.last_t = None
        self.yaw = 0.0
        self.last_w = 0.0

    def apply(self, obs, points, action):
        """Refine normal walking commands; hazard-stop decisions precede this method."""
        t, w = float(obs["t"]), float(obs["yaw_rate"])
        if self.last_t is not None:
            dt = t - self.last_t
            if dt <= 0 or dt > 0.5:
                self.cells.clear()
                self.yaw = 0.0
            else:
                self.yaw += 0.5 * (w + self.last_w) * dt
        self.last_w, self.last_t = w, t
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rot = np.array([[c, -s], [s, c]])
        bearing = float(obs["bearing"])
        goal = float(obs["distance"]) * np.array([math.cos(bearing), math.sin(bearing)])
        # Origin is the fixed local goal, so translation follows its relative vector.
        pos = -rot @ goal
        x, y, z = points.T
        close = (x > 0.16) & (x < 2.35)
        upright = close & (z > 0.235 + 0.025 * np.minimum(x, 2.0)) & (z < 1.15)
        self.cells = {k: v for k, v in self.cells.items() if t - v < 10.0}
        for cell in np.unique(
            np.rint((points[upright, :2] @ rot.T + pos) / 0.065).astype(int), axis=0
        ):
            self.cells[tuple(cell)] = t
        if not self.cells:
            return action
        hits = (np.asarray(list(self.cells), float) * 0.065 - pos) @ rot
        unit = goal / max(float(obs["distance"]), 0.01)
        along = hits @ unit
        across = np.abs(hits[:, 0] * unit[1] - hits[:, 1] * unit[0])
        if not np.any((along > -0.08) & (along < min(obs["distance"], 2.0)) & (across < 0.60)):
            return action
        # Keep the immediate camera-observed drop outside the steering corridor.
        drops = close & (z < -0.09)
        if np.any(drops):
            hits = np.vstack((hits, points[drops, :2]))
        angle = self._heading(hits, goal)
        if angle is None:
            return (0.0, 0.0, 0.0)
        vx = min(0.33, max(0.13, 0.72 * obs["distance"])) * max(0.14, 1 - 0.84 * abs(angle))
        if abs(angle) > 0.95:
            vx = 0.0
        return (float(vx), float(np.clip(1.75 * angle, -0.79, 0.79)), action[2])

    @staticmethod
    def _heading(hits, goal):
        # Bounded local grid; each observation remains in the goal-relative frame.
        cell, half = 0.10, 40
        size = 2 * half + 1
        location = np.rint(hits / cell).astype(int) + half
        location = location[(location >= 0).all(axis=1) & (location < size).all(axis=1)]
        clearance = np.full((size, size), 0.68)
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                distance = math.hypot(dx, dy) * cell
                if distance > 0.68:
                    continue
                xy = location + [dx, dy]
                xy = xy[(xy >= 0).all(axis=1) & (xy < size).all(axis=1)]
                clearance[xy[:, 0], xy[:, 1]] = np.minimum(clearance[xy[:, 0], xy[:, 1]], distance)
        cost = 1 + 4 * np.maximum(0.58 - clearance, 0) / 0.22
        target = np.clip(np.rint(goal / cell).astype(int), -half + 1, half - 1) + half
        target = tuple(target)
        start = (half, half)
        queue = [(0.0, 0.0, start)]
        parents = {start: None}
        scores = {start: 0.0}
        while queue:
            _, g, here = heappop(queue)
            if math.dist(here, target) <= 2:
                target = here
                break
            if g > scores[here]:
                continue
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nxt = (here[0] + dx, here[1] + dy)
                if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                    continue
                if clearance[nxt] < 0.33:
                    continue
                if (
                    dx
                    and dy
                    and min(clearance[here[0] + dx, here[1]], clearance[here[0], here[1] + dy])
                    < 0.33
                ):
                    continue
                ng = g + (0.5 * (cost[nxt] + cost[here])) * math.hypot(dx, dy)
                if ng >= scores.get(nxt, math.inf):
                    continue
                scores[nxt] = ng
                parents[nxt] = here
                heappush(queue, (ng + math.dist(nxt, target), ng, nxt))
        if target not in parents:
            return None
        path = []
        while target is not None:
            path.append(target)
            target = parents[target]
        # Look ahead by approximately half a metre to suppress grid-angle chatter.
        path.reverse()
        carrot = next((p for p in path if math.dist(p, start) >= 5.0), path[-1])
        return math.atan2(carrot[1] - half, carrot[0] - half)
