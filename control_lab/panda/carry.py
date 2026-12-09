"""Contact grasping and QP-CBF obstacle avoidance throughout the Panda task."""
from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np

from .advanced import _bounded_velocity
from .escape import EscapePlanner
from .motion import joint_bounds, tcp_jacobians, tcp_joint_rate
from .perception import Estimate, RGBDPerception
from .runner import Cancelled, Runner, TASK_STEPS
from .scene import CUBE_START, HALF_CUBE, MovingObstacle, TARGET, build_scene
from .whole_body import (DEFAULT_POLICY, DT, JOINT_MARGIN, VELOCITY_LIMIT, ContactMonitor, LinkSpheres,
                        _physical_step, _qp_nominal_velocity, _rms, whole_body_rate)


@dataclass(frozen=True)
class CarryObstacle(MovingObstacle):
    start: tuple = (.77, -.025, .378)
    end: tuple = (.36, -.025, .378)
    speed: float = .20
    activation_s: float | None = None

    def sample(self, time_s):
        if self.activation_s is None or time_s < self.activation_s:
            return np.asarray(self.start), np.zeros(3)
        return super().sample(time_s - self.activation_s)


class CarryFailure(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class PayloadSpheres(LinkSpheres):
    def __init__(self, scene):
        super().__init__(scene)
        self.hand = scene.model.body("hand").id
        self.offset = None
        self.arm_radii = self.radii

    def attach(self, scene):
        data = scene.data
        self.offset = data.xmat[self.hand].reshape(3, 3).T @ (data.xpos[scene.cube] - data.xpos[self.hand])
        self.radii = np.r_[self.arm_radii, np.sqrt(3.) * HALF_CUBE]

    def detach(self):
        self.offset = None
        self.radii = self.arm_radii

    def payload_center(self, scene):
        data = scene.data
        return data.xpos[self.hand] + data.xmat[self.hand].reshape(3, 3) @ self.offset

    def kinematics(self, scene):
        points, derivatives = super().kinematics(scene)
        if self.offset is None:
            return points, derivatives
        point = self.payload_center(scene)
        mujoco.mj_jac(scene.model, scene.data, self._jac_p, self._jac_r, point, self.hand)
        return np.vstack((points, point)), np.concatenate((derivatives, self._jac_p[:, scene.dofs][None, ...]))


class CarryRunner(Runner):
    def __init__(self, scene, *, visual, noise_std, seed, progress=None, cancelled=None):
        super().__init__(scene, cancelled=cancelled, progress=progress, use_tcp_guard=False)
        self.perception = (RGBDPerception(scene, radius=scene.obstacle.radius, noise_std=noise_std,
                                         seed=seed) if visual else None)
        self.monitor = ContactMonitor(scene)
        self.payload_geom = scene.model.geom("cube_geom").id
        self.spheres = PayloadSpheres(scene)
        # Payload placement uses the slower bypass/rejoin approach.
        self.escape = EscapePlanner(scene, catch_window=False)
        self.clearance = self.monitor.sample(scene)
        self.payload_minimum = float("inf")
        self.observation = None
        self.position_errors = []
        self.velocity_errors = []
        self.payload_cycles = 0
        self.corrections = 0
        self.carry_corrections = 0
        self.qp_failures = 0
        self.maximum_slip = 0.
        self.phase = "approach"
        self.phase_times = {}
        self.estimator = "rgbd_perception" if visual else "ground_truth"

    def _advance(self):
        _physical_step(self.scene, self.commands)
        self.clearance = self.monitor.sample(self.scene)
        if self.monitor.collision:
            raise CarryFailure("collision", f"球体碰撞 {self.monitor.closest}")
        separation = mujoco.mj_geomDistance(self.scene.model, self.data, self.payload_geom, self.monitor.ball,
                                            2., None)
        if separation <= 0:
            self.payload_minimum = min(self.payload_minimum, separation)
            raise CarryFailure("collision", "球体碰撞方块")
        if self.spheres.offset is not None:
            self.payload_minimum = min(self.payload_minimum, separation)
            slip = float(np.linalg.norm(self.data.xpos[self.scene.cube] - self.spheres.payload_center(self.scene)))
            self.maximum_slip = max(self.maximum_slip, slip)
            if slip > .023:
                raise CarryFailure("grasp_failed", f"抓持期间方块滑移 {1000 * slip:.1f} mm")

    def sample(self):
        return {**super().sample(), "clearance_m": self.clearance, "phase": self.phase,
                "obstacle_m": self.data.mocap_pos[self.scene.obstacle_mocap].tolist(),
                "cube_m": self.data.xpos[self.scene.cube].tolist(), "payload_active": self.spheres.offset is not None,
                "obstacle_estimate_m": self.observation.position.tolist()
                if self.perception and self.observation is not None else None}

    def _control(self, target):
        scene = self.scene
        now = float(self.data.time)
        truth, velocity = scene.obstacle.sample(now)
        observed = self.perception.estimate(now) if self.perception else Estimate(truth, velocity, 0.)
        self.observation = observed
        qpos = self.data.qpos[scene.qpos]
        if observed is None:
            self.commands[scene.actuators] = qpos
        else:
            if self.perception:
                self.position_errors.append(1000 * np.linalg.norm(observed.position - truth))
                self.velocity_errors.append(np.linalg.norm(observed.velocity - velocity))
            position = self.data.site_xpos[scene.tcp].copy()
            direction = _qp_nominal_velocity(position, target, observed, DEFAULT_POLICY, scene.obstacle.radius)
            if self.phase == "move" and target[2] > .30:
                direction = self.escape.velocity(now, position, target, observed, direction)
            if target[2] < .245:
                direction = _bounded_velocity(3.8 * (target - position), .10)
            else:
                direction = _bounded_velocity(direction + 1.4 * (target - position), .18)
            nominal = tcp_joint_rate(scene, direction)
            joint_limits = joint_bounds(scene)
            lo = np.clip((joint_limits[:, 0] + JOINT_MARGIN - qpos) / DT, -VELOCITY_LIMIT, VELOCITY_LIMIT)
            hi = np.clip((joint_limits[:, 1] - JOINT_MARGIN - qpos) / DT, -VELOCITY_LIMIT, VELOCITY_LIMIT)
            rate, _, solved = whole_body_rate(scene, self.spheres, nominal, observed, scene.obstacle.radius,
                                              lo, hi, DEFAULT_POLICY, visual=self.perception is not None)
            correction = float(np.linalg.norm(rate - nominal))
            self.escape.observe_constraint(correction)
            self.corrections += correction > 1e-5
            self.qp_failures += not solved
            if self.spheres.offset is not None:
                self.payload_cycles += 1
                self.carry_corrections += correction > 1e-5
            self.commands[scene.actuators] = np.clip(self.commands[scene.actuators] + DT * rate,
                                                   joint_limits[:, 0] + JOINT_MARGIN,
                                                   joint_limits[:, 1] - JOINT_MARGIN)
        for _ in range(5):
            self.step()

    def pose(self, target):
        target = np.asarray(target, dtype=float)
        for _ in range(700):
            tcp = self.data.site_xpos[self.scene.tcp]
            speed = tcp_jacobians(self.scene)[0] @ self.data.qvel[self.scene.dofs]
            if np.linalg.norm(tcp - target) < .0037 and np.linalg.norm(speed) < .022:
                return
            self._control(target)
        miss = 1000 * np.linalg.norm(self.data.site_xpos[self.scene.tcp] - target)
        raise CarryFailure("timed_out", f"{self.phase} 未收敛，末端偏差 {miss:.1f} mm")

    def wait(self, seconds):
        target = self.data.site_xpos[self.scene.tcp].copy()
        for _ in range(round(seconds / DT)):
            self._control(target)

    def _begin(self, phase):
        self.phase = phase
        self.phase_times[phase] = float(self.data.time)
        self.escape.reset_goal()

    def pick_place(self):
        x, y, z = CUBE_START
        tx, ty, tz = TARGET
        high = z + .12
        self._begin("approach")
        self.pose((x, y, high))
        self.pose((x, y, z))
        self.events.append("approach")
        self._begin("close")
        self.grip = 0
        self.wait(.58)
        if self.finger_contacts() != self.scene.fingers:
            raise CarryFailure("grasp_failed", "闭合结束时未确认双指接触")
        self.spheres.attach(self.scene)
        self.events.append("close")
        self._begin("lift")
        self.pose((x, y, high))
        self.events.append("lift")
        self._begin("move")
        self.scene.obstacle = replace(self.scene.obstacle, activation_s=float(self.data.time) + .08)
        self.pose((tx, ty, high))
        self.pose((tx, ty, tz + .004))
        self.events.append("move")
        self._begin("release")
        self.spheres.detach()
        self.grip = 255
        self.wait(.52)
        self.events.append("release")
        self._begin("retreat")
        self.pose((tx, ty, high))
        self.wait(.55)
        self.events.append("retreat")

    def report(self):
        return {**super().report(), "experiment": "panda-dynamic-pick-place", "phase": self.phase,
                "phase_times_s": self.phase_times,
                "parameters": {"obstacle": asdict(self.scene.obstacle), "perception": self.estimator},
                "min_full_body_clearance_m": self.monitor.minimum, "current_clearance_m": self.clearance,
                "min_payload_clearance_m": self.payload_minimum if np.isfinite(self.payload_minimum) else None,
                "closest_link": self.monitor.closest, "time_s": float(self.data.time),
                "collision_free": not self.monitor.collision,
                "payload_protected_cycles": self.payload_cycles, "correction_count": self.corrections,
                "carrying_corrections": self.carry_corrections, "max_grasp_slip_m": self.maximum_slip,
                "escape_events": self.escape.events, "qp_failures": self.qp_failures,
                "position_rmse_mm": _rms(self.position_errors), "velocity_rmse_m_s": _rms(self.velocity_errors),
                "rgbd_frames": self.perception.frames if self.perception else None,
                "rgbd_detections": self.perception.detections if self.perception else None}


def dynamic_pick_place(obstacle=CarryObstacle(), *, visual=True, noise_std=.004, seed=0,
                       cancelled=None, progress=None):
    runner = CarryRunner(build_scene(obstacle), visual=visual, noise_std=noise_std, seed=seed,
                         progress=progress, cancelled=cancelled)
    try:
        runner.pick_place()
    except CarryFailure as exc:
        status, reason = exc.status, str(exc)
    except Cancelled:
        status, reason = "cancelled", "用户取消"
    else:
        completed = (tuple(runner.events) == TASK_STEPS and runner.peak_lift > .05
                     and runner.settled >= .5 and runner.bilateral_grasp)
        status = "completed" if completed else "grasp_failed"
        reason = "方块在目标区稳定放置" if completed else "放置或抓持未达到验收条件"
    finally:
        if runner.perception:
            runner.perception.close()
    runner.samples.append(runner.sample())
    return {**runner.report(), "status": status, "reason": reason,
            "collision_free": status != "collision" and not runner.monitor.collision,
            "target_completed": status == "completed"}
