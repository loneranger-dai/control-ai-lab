"""Discrete swept TCP clearance and pre-commit physics guard."""
import mujoco
import numpy as np

from .scene import Obstacle

TOOL_RADIUS = 0.035
WARN = 0.10
MINIMUM = 0.04


class Paused(Exception):
    pass


def segment_clearance(start, finish, obstacle):
    segment = finish - start
    magnitude = float(segment @ segment)
    center = np.asarray(obstacle.center)
    closest = start
    if magnitude:
        fraction = np.clip((center - start) @ segment / magnitude, 0, 1)
        closest = start + fraction * segment
    return float(np.linalg.norm(center - closest) - obstacle.radius - TOOL_RADIUS)


def speed_scale(clearance):
    if clearance <= MINIMUM:
        return 0.0
    return min(1.0, 0.2 + 0.8 * (clearance - MINIMUM) / (WARN - MINIMUM))


def cbf_velocity(position, velocity, center, obstacle_velocity, radius, *, alpha=4.0, buffer_m=0.0):
    """Project onto 2(p-c)·(v-v_c) + alpha*h >= 0."""
    offset = np.subtract(position, center)
    normal = 2 * offset
    h = float(offset @ offset - (radius + TOOL_RADIUS + MINIMUM + buffer_m)**2)
    deficit = -alpha * h - normal @ (velocity - obstacle_velocity)
    if deficit <= 0:
        return np.asarray(velocity, dtype=float).copy()
    norm_squared = float(normal @ normal)
    if norm_squared < 1e-12:
        raise Paused("球心处无法计算 CBF 退让方向")
    return velocity + (deficit / norm_squared) * normal


def moving_swept_clearance(start, end, obstacle, t0, t1):
    # At a reversal both paths remain piecewise linear over this physics step.
    breakpoint = (np.floor(t0 / obstacle.leg_s) + 1) * obstacle.leg_s
    segments = (t0, breakpoint, t1) if t0 < breakpoint < t1 else (t0, t1)
    distances = []
    for a, b in zip(segments, segments[1:]):
        rel_a = start + (end - start) * ((a - t0) / (t1 - t0)) - obstacle.sample(a)[0]
        rel_b = start + (end - start) * ((b - t0) / (t1 - t0)) - obstacle.sample(b)[0]
        delta = rel_b - rel_a
        magnitude = float(delta @ delta)
        fraction = np.clip(-(rel_a @ delta) / magnitude, 0., 1.) if magnitude else 0.
        distances.append(float(np.linalg.norm(rel_a + fraction * delta) - obstacle.radius - TOOL_RADIUS))
    return min(distances)


class ClearanceGuard:
    def __init__(self, scene, *, predict_motion=True):
        self.scene = scene
        self.predict_motion = predict_motion
        self.scratch = mujoco.MjData(scene.model)
        # mjSTATE_INTEGRATION includes controls and solver warm start.
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.buffer = np.empty(mujoco.mj_stateSize(scene.model, self.spec))
        self.events = []
        self.minimum = float("inf")
        self.rejected_clearance = None
        self.current = self.measure()
        self.stopped = False
        self.observe(self.current)
        if self.current > MINIMUM:
            self.minimum = self.current

    def measure(self):
        tcp = self.scene.data.site_xpos[self.scene.tcp]
        if self.scene.obstacle_mocap is not None:
            center, _ = self.scene.obstacle.sample(self.scene.data.time)
            return float(np.linalg.norm(tcp - center) - self.scene.obstacle.radius - TOOL_RADIUS)
        return segment_clearance(tcp, tcp, self.scene.obstacle)

    @property
    def scale(self):
        return 0.0 if self.stopped else speed_scale(self.current)

    def observe(self, distance):
        status = "STOP" if distance <= MINIMUM else "SLOW" if distance < WARN else "CLEAR"
        if not self.events or self.events[-1]["state"] != status:
            self.events.append({"state": status, "t_s": float(self.scene.data.time),
                                "clearance_m": distance, "scale": speed_scale(distance)})
        self.stopped |= status == "STOP"

    def step(self, commands):
        if self.stopped:
            raise Paused("末端净距达到停止阈值，需复位后再运行")
        scene = self.scene
        model, live = scene.model, scene.data
        mujoco.mj_getState(model, live, self.buffer, self.spec)
        mujoco.mj_setState(model, self.scratch, self.buffer, self.spec)
        self.scratch.ctrl[:] = commands
        mujoco.mj_step(model, self.scratch)
        if scene.obstacle_mocap is not None:
            self.scratch.mocap_pos[scene.obstacle_mocap] = scene.obstacle.sample(self.scratch.time)[0]
        mujoco.mj_kinematics(model, self.scratch)
        start, end = live.site_xpos[scene.tcp], self.scratch.site_xpos[scene.tcp]
        if scene.obstacle_mocap is None:
            swept = segment_clearance(start, end, scene.obstacle)
        elif self.predict_motion:
            swept = moving_swept_clearance(start, end, scene.obstacle, live.time, self.scratch.time)
        else:
            frozen = Obstacle(tuple(live.mocap_pos[scene.obstacle_mocap]), scene.obstacle.radius)
            swept = segment_clearance(start, end, frozen)
        if not np.isfinite(swept):
            self.stopped = True
            raise Paused("试算净距无效")
        if swept <= MINIMUM:
            self.rejected_clearance = swept
            self.observe(swept)
            raise Paused("预判末端净距达到停止阈值，已保留上一安全状态")
        mujoco.mj_getState(model, self.scratch, self.buffer, self.spec)
        mujoco.mj_setState(model, live, self.buffer, self.spec)
        mujoco.mj_forward(model, live)
        self.minimum = min(self.minimum, swept)
        self.current = self.measure()
        self.observe(self.current)

    def report(self):
        return {
            "clearance_events": self.events,
            "current_clearance_m": self.current,
            "min_accepted_clearance_m": self.minimum if np.isfinite(self.minimum) else None,
            "rejected_clearance_m": self.rejected_clearance,
            "speed_scale": self.scale,
        }
