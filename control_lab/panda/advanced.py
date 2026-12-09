"""Headless Panda experiments for moving-obstacle CBF and Cartesian impedance."""
from dataclasses import asdict, dataclass
from math import isfinite

import mujoco
import numpy as np

from .clearance import ClearanceGuard, Paused, cbf_velocity
from .motion import inverse_kinematics, joint_bounds, tcp_jacobians, tcp_joint_rate, tcp_rotation_error
from .scene import MovingObstacle, build_scene

CBF_START = (0.51, 0.20, 0.42)
CBF_GOAL = (0.51, -0.19, 0.42)
HOVER = (0.51, 0.04, 0.44)


def _place_arm(scene, start, *, position_servo):
    joints = inverse_kinematics(scene, start)
    scene.data.qpos[scene.qpos] = joints
    if position_servo:
        scene.data.ctrl[scene.actuators] = joints
    mujoco.mj_forward(scene.model, scene.data)
    return joints


def frame_sample(scene):
    data = scene.data
    return {"time_s": float(data.time), "tcp_m": data.site_xpos[scene.tcp].tolist(),
            "qpos": data.qpos.tolist()}


def _bounded_velocity(velocity, limit):
    return velocity * min(1., limit / max(1e-12, np.linalg.norm(velocity)))


def _nominal_velocity(position, goal, center):
    direct = goal - position
    velocity = _bounded_velocity(2.2 * direct, 0.15)
    offset = position - center
    distance = np.linalg.norm(offset)
    if distance > 1e-9 and direct @ offset < 0:
        # A continuous left-side preference breaks head-on symmetry.
        normal = offset / distance
        left = np.array([-1., 0., 0.])
        tangent = left - (left @ normal) * normal
        near = float(np.clip((0.24 - distance) / 0.12, 0., 1.))
        velocity += 0.055 * near**2 * (3 - 2 * near) * tangent
    return velocity


def run_cbf(obstacle=MovingObstacle(), *, progress=None, cancelled=None):
    scene = build_scene(obstacle)
    commands = scene.data.ctrl.copy()
    commands[scene.actuators] = _place_arm(scene, CBF_START, position_servo=True)
    guard = ClearanceGuard(scene)
    goal = np.array(CBF_GOAL)
    bounds = joint_bounds(scene)
    trace = []
    corrections = []
    status, reason = "timed_out", "未在 12 秒内到达"
    buffer_m = 0.024

    def result(state, message):
        return {"experiment": "panda-cbf", "status": state, "reason": message,
                "parameters": {"obstacle": asdict(obstacle), "start_m": CBF_START,
                               "goal_m": CBF_GOAL, "cbf_buffer_m": buffer_m, "control_dt_s": 0.01},
                "samples": trace, "correction_count": int(np.count_nonzero(np.array(corrections) > 1e-6)),
                "max_correction_m_s": max(corrections, default=0.),
                "goal_error_m": float(np.linalg.norm(scene.data.site_xpos[scene.tcp] - goal)),
                **guard.report()}

    for tick in range(1201):
        position = scene.data.site_xpos[scene.tcp].copy()
        center, speed = obstacle.sample(scene.data.time)
        nominal = _nominal_velocity(position, goal, center)
        try:
            if guard.stopped:
                raise Paused("初始 TCP 净距不足")
            safe = cbf_velocity(position, nominal, center, speed, obstacle.radius, buffer_m=buffer_m)
            correction = float(np.linalg.norm(safe - nominal))
            corrections.append(correction)
            trace.append({**frame_sample(scene), "obstacle_m": center.tolist(),
                          "clearance_m": guard.current, "cbf_correction_m_s": correction,
                          "nominal_velocity_m_s": nominal.tolist(), "safe_velocity_m_s": safe.tolist()})
            if tick % 10 == 0 and progress:
                progress(result("running", ""))
            if cancelled and cancelled():
                status, reason = "cancelled", "用户取消"
                break
            if np.linalg.norm(position - goal) < 0.010:
                status, reason = "completed", "TCP 已到达目标"
                break
            if tick == 1200:
                break
            if np.linalg.norm(safe) > 0.38:
                raise Paused("所需 CBF 退让速度超出控制范围")
            joint_speed = tcp_joint_rate(scene, safe)
            commands[scene.actuators] = np.clip(commands[scene.actuators] + 0.01 * joint_speed,
                                               bounds[:, 0] + 0.004, bounds[:, 1] - 0.004)
            for _ in range(5):
                guard.step(commands)
        except Paused as exc:
            status, reason = "paused", str(exc)
            trace.append({**frame_sample(scene), "obstacle_m": obstacle.sample(scene.data.time)[0].tolist(),
                          "clearance_m": guard.current, "cbf_correction_m_s": 0.})
            break
    return result(status, reason)


@dataclass(frozen=True)
class ImpedanceSettings:
    low_kp: float = 140.
    high_kp: float = 520.
    low_kd: float = 25.
    high_kd: float = 48.
    pulse_n: float = 8.
    pulse_start_s: float = 0.50
    pulse_duration_s: float = 0.20

    def __post_init__(self):
        if (not all(isfinite(value) for value in asdict(self).values())
                or not 30 <= self.low_kp < self.high_kp <= 800
                or not 8 <= min(self.low_kd, self.high_kd) <= max(self.low_kd, self.high_kd) <= 90
                or not 0 < self.pulse_n <= 12 or not 0 <= self.pulse_start_s <= 1
                or not 0.02 <= self.pulse_duration_s <= 0.50):
            raise ValueError("阻抗增益或脉冲参数超出实验范围")


def _impedance_run(kp, kd, settings, on_sample=None, cancelled=None):
    scene = build_scene(torque_mode=True)
    model, data = scene.model, scene.data
    initial_joints = _place_arm(scene, HOVER, position_servo=False)
    reference = data.site_xpos[scene.tcp].copy()
    hand = model.site_bodyid[scene.tcp]
    torque_range = model.actuator_forcerange[scene.actuators]
    moment = np.zeros(3)
    dt = model.opt.timestep
    samples = []

    for tick in range(round(4.0 / dt) + 1):
        elapsed = tick * dt
        pos = data.site_xpos[scene.tcp].copy()
        shift = pos - reference
        push = settings.pulse_n if settings.pulse_start_s <= elapsed < (
            settings.pulse_start_s + settings.pulse_duration_s) else 0.0
        if tick % 5 == 0:
            row = {**frame_sample(scene), "push_n": push,
                   "displacement_m": float(shift[1]), "error_norm_m": float(np.linalg.norm(shift))}
            samples.append(row)
            if on_sample and tick % 50 == 0:
                on_sample(samples)
        if cancelled and cancelled():
            break
        if tick == round(4.0 / dt):
            break
        linear, angular = tcp_jacobians(scene)
        velocity = data.qvel[scene.dofs]
        force = -kp * shift - kd * (linear @ velocity)
        orientation = 42.0 * tcp_rotation_error(scene) - 8.0 * (angular @ velocity)
        jacobian = np.vstack((linear, angular))
        null = np.eye(7) - jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.012**2 * np.eye(6), jacobian)
        posture = -5 * (data.qpos[scene.qpos] - initial_joints) - 1.5 * velocity
        command = linear.T @ force + angular.T @ orientation + null @ posture
        data.ctrl[scene.actuators] = np.clip(command, torque_range[:, 0], torque_range[:, 1])
        data.qfrc_applied[:] = 0
        mujoco.mj_applyFT(model, data, np.array([0., push, 0.]), moment, pos, hand, data.qfrc_applied)
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    return {"kp_n_m": kp, "kd_n_s_m": kd, "samples": samples, "reference_tcp_m": reference.tolist(),
            "peak_yield_m": max(abs(sample["displacement_m"]) for sample in samples),
            "final_error_m": samples[-1]["error_norm_m"]}


def run_impedance(settings=ImpedanceSettings(), *, progress=None, cancelled=None):
    runs = []
    for label, kp, kd in (("low", settings.low_kp, settings.low_kd), ("high", settings.high_kp, settings.high_kd)):
        def publish(samples):
            progress({"experiment": "panda-impedance", "status": "running", "runs":
                      [*runs, {"group": label, "samples": samples}]})

        run = _impedance_run(kp, kd, settings, publish if progress else None, cancelled)
        runs.append({"group": label, **run})
        if cancelled and cancelled():
            return {"experiment": "panda-impedance", "status": "cancelled",
                    "parameters": asdict(settings), "runs": runs}
    return {"experiment": "panda-impedance", "status": "completed",
            "parameters": asdict(settings), "runs": runs}
