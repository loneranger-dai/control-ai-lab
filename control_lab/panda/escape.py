"""Receding, observation-driven bypass for temporary QP stalls."""
import numpy as np
import mujoco

from .advanced import _bounded_velocity
from .motion import inverse_kinematics
from .whole_body import LinkSpheres


class EscapePlanner:
    def __init__(self, scene, *, catch_window=True):
        self.scene = scene
        self.events = []
        self.spheres = LinkSpheres(scene)
        self.scratch = mujoco.MjData(scene.model)
        self.best = float("inf")
        self.last_progress = 0.
        self.last_block = -10.
        self.last_start = 0.
        self.last_time = 0.
        self.waypoint = None
        self.last_target = None
        self.rejoining = False
        self.catch_window = catch_window

    def observe_constraint(self, correction):
        if correction > .045:
            self.last_block = self.last_time

    def reset_goal(self):
        self.waypoint = None
        self.best = float("inf")
        self.last_block = -10.
        self.last_start = self.last_time
        self.rejoining = False

    def _candidate(self, position, goal, observation):
        # Advance toward the far side below the crossing. Rank alternative
        # lateral offsets using the observed moving sphere and held joint pose.
        y = goal[1]
        low_z = max(.278, min(position[2], goal[2]) - .120)
        radius = self.scene.obstacle.radius
        options = [np.array([np.clip(goal[0] + dx, .35, .68), y, low_z])
                   for dx in (0., -.095, .095)]
        candidates = []
        for target in options:
            try:
                joints = inverse_kinematics(self.scene, target)
            except ValueError:
                continue
            self.scratch.qpos[:] = self.scene.data.qpos
            self.scratch.qpos[self.scene.qpos] = joints
            mujoco.mj_kinematics(self.scene.model, self.scratch)
            points = self.scratch.site_xpos[self.spheres.ids]
            now = np.linalg.norm(points - observation.position, axis=1)
            lookahead = observation.position + .5 * observation.velocity
            soon = np.linalg.norm(points - lookahead, axis=1)
            gap = np.minimum(now, soon) - self.spheres.radii - radius
            if float(np.min(gap)) > .004:
                score = min(float(np.min(gap)), .09) - .50 * abs(target[0] - goal[0])
                candidates.append((score, target))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def velocity(self, time_s, position, goal, observation, nominal):
        self.last_time = time_s
        if self.last_target is None or np.linalg.norm(goal - self.last_target) > 1e-6:
            self.last_target = goal.copy()
            self.reset_goal()
        error = float(np.linalg.norm(goal - position))
        if error < self.best - .012:
            self.best, self.last_progress = error, time_s

        # Once avoidance opens a short final approach, use that window. The
        # downstream QP still filters every rate against all envelopes.
        if self.catch_window and error < .070 and goal[2] > .30 and (self.last_block >= 0. or self.events):
            if not self.rejoining:
                self.events.append({"t_s": time_s, "goal_error_m": error, "kind": "rejoin",
                                    "waypoint_m": goal.tolist()})
            self.rejoining = True
            self.waypoint = None
            return _bounded_velocity(6.5 * (goal - position), .29)
        self.rejoining = False

        if self.waypoint is not None:
            if np.linalg.norm(self.waypoint - position) < .028 or time_s - self.last_start > 1.65:
                self.waypoint = None
                self.last_progress = time_s
                self.best = error
            else:
                return _bounded_velocity(4.0 * (self.waypoint - position), .29)

        if (time_s - self.last_progress > .54 and time_s - self.last_block < .24
                and time_s - self.last_start > .74 and goal[2] > .30):
            target = self._candidate(position, goal, observation)
            self.last_start = time_s
            if target is not None:
                self.events.append({"t_s": time_s, "goal_error_m": error, "kind": "bypass",
                                    "waypoint_m": target.tolist()})
                self.waypoint = target
                return _bounded_velocity(4.0 * (target - position), .29)
        if self.events:
            # A faster rejoin limits repeated stalls after the safe intermediate point.
            return _bounded_velocity(4.0 * (goal - position), .27) + .3 * (
                nominal - _bounded_velocity(2.3 * (goal - position), .17))
        return nominal
