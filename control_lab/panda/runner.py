"""Headless and interactive runs share the same fixed-step controller."""
from contextlib import nullcontext
from dataclasses import asdict
from time import monotonic, sleep

import mujoco
import numpy as np

from .clearance import ClearanceGuard, Paused
from .motion import inverse_kinematics, validate_joints
from .scene import BLOCKING_OBSTACLE, CUBE_START, TARGET, TARGET_HALF_WIDTH, build_scene

TASK_STEPS = ("approach", "close", "lift", "move", "release", "retreat")


class Cancelled(Exception):
    pass


class Runner:
    def __init__(self, scene, viewer=None, cancelled=None, progress=None, *, use_tcp_guard=True):
        self.scene = scene
        self.viewer = viewer
        self.cancelled = cancelled
        self.progress = progress
        self.grip = float(scene.data.ctrl[scene.model.actuator("actuator8").id])
        self.gripper_id = scene.model.actuator("actuator8").id
        self.commands = scene.data.ctrl.copy()
        self.guard = ClearanceGuard(scene) if scene.obstacle and use_tcp_guard else None
        self.events = []
        self.peak_lift = 0.0
        self.bilateral_grasp = False
        self.settled = 0.0
        self.samples = []
        self._display_deadline = monotonic()

    @property
    def data(self):
        return self.scene.data

    def _refresh_viewer(self):
        if self.viewer and round(self.data.time / self.scene.model.opt.timestep) % 10 == 0:
            self.viewer.sync()
            self._display_deadline += 0.02
            sleep(max(0, self._display_deadline - monotonic()))

    def _advance(self):
        if self.guard:
            self.guard.step(self.commands)
        else:
            self.data.ctrl[:] = self.commands
            mujoco.mj_step(self.scene.model, self.data)
            mujoco.mj_kinematics(self.scene.model, self.data)

    def finger_contacts(self):
        scene = self.scene
        fingers = set()
        for contact in self.data.contact:
            bodies = {int(scene.model.geom_bodyid[i]) for i in contact.geom if i >= 0}
            if scene.cube in bodies:
                fingers.update(bodies & scene.fingers)
        return fingers

    def sample(self):
        return {"time_s": float(self.data.time),
                "tcp_m": self.data.site_xpos[self.scene.tcp].tolist(),
                "qpos": self.data.qpos.tolist(),
                "clearance_m": self.guard.current if self.guard else None}

    def step(self):
        scene = self.scene
        if (self.viewer and not self.viewer.is_running()) or (self.cancelled and self.cancelled()):
            raise Cancelled
        with self.viewer.lock() if self.viewer else nullcontext():
            self.commands[self.gripper_id] = self.grip
            self._advance()
        cube = self.data.xpos[scene.cube]
        self.peak_lift = max(self.peak_lift, float(cube[2] - CUBE_START[2]))
        self.bilateral_grasp |= self.finger_contacts() == scene.fingers
        inside = np.all(np.abs(cube[:2] - TARGET[:2]) <= TARGET_HALF_WIDTH - 0.018)
        stable = inside and abs(cube[2] - TARGET[2]) < 0.005 and self.grip == 255
        self.settled = self.settled + scene.model.opt.timestep if stable else 0.0
        if not self.samples or round(self.data.time / scene.model.opt.timestep) % 25 == 0:
            self.samples.append(self.sample())
            if self.progress:
                self.progress({"status": "running", **self.report()})
        self._refresh_viewer()

    def wait(self, seconds):
        for _ in range(round(seconds / self.scene.model.opt.timestep)):
            self.step()

    def move(self, target, seconds=1.2):
        target = validate_joints(self.scene, target)
        start = self.data.ctrl[self.scene.actuators].copy()
        total = round(seconds / self.scene.model.opt.timestep)
        step = 0
        portion = 0.0
        while portion < 1:
            scale = self.guard.scale if self.guard else 1.0
            portion = min(1, portion + scale / total)
            if step % 5 == 0 or portion >= 1:
                blend = portion * portion * (3 - 2 * portion)
                self.commands[self.scene.actuators] = start + blend * (target - start)
            self.step()
            step += 1
        self.wait(0.32)

    def pose(self, position):
        self.move(inverse_kinematics(self.scene, position))

    def pick_place(self):
        x, y, z = self.data.xpos[self.scene.cube].copy()
        tx, ty, tz = TARGET
        high = z + 0.12
        self.pose((x, y, high))
        self.pose((x, y, z))
        self.events.append("approach")
        self.grip = 0
        self.wait(0.55)
        self.events.append("close")
        self.pose((x, y, high))
        self.events.append("lift")
        self.pose((tx, ty, high))
        self.pose((tx, ty, tz + 0.004))
        self.events.append("move")
        self.grip = 255
        self.wait(0.48)
        self.events.append("release")
        self.pose((tx, ty, high))
        self.wait(0.52)
        self.events.append("retreat")

    def report(self):
        return {"experiment": "panda-static", "samples": self.samples,
                "parameters": {"obstacle": asdict(self.scene.obstacle) if self.scene.obstacle else None},
                "events": self.events, "bilateral_grasp": bool(self.bilateral_grasp),
                "cube_lift_m": self.peak_lift, "target_dwell_s": self.settled,
                "cube_final_m": self.data.xpos[self.scene.cube].tolist(),
                "tcp_m": self.data.site_xpos[self.scene.tcp].tolist(),
                **(self.guard.report() if self.guard else {})}


def demo(name, *, viewer=False, obstacle=None, cancelled=None, progress=None, hold_viewer=False):
    if name == "clearance" and obstacle is None:
        obstacle = BLOCKING_OBSTACLE
    scene = build_scene(obstacle)
    if name == "load":
        return {"scene_ok": True, "arm_joints": len(scene.qpos), "finger_joints": len(scene.fingers)}
    window = nullcontext()
    if viewer:
        from mujoco.viewer import launch_passive
        window = launch_passive(scene.model, scene.data)
    with window as active:
        runner = Runner(scene, active, cancelled, progress)
        try:
            if name == "joints":
                goal = scene.data.qpos[scene.qpos].copy()
                goal[[0, 1, 3, 5]] += [0.22, 0.15, -0.10, 0.10]
                runner.move(goal)
                runner.wait(0.4)
                return {"max_joint_error_rad": float(np.max(np.abs(scene.data.qpos[scene.qpos] - goal)))}
            if name == "ik":
                goal = np.array([0.51, 0.15, 0.34])
                runner.pose(goal)
                runner.wait(0.55)
                return {"tcp_error_m": float(np.linalg.norm(scene.data.site_xpos[scene.tcp] - goal))}
            if name not in ("pick-place", "clearance"):
                raise ValueError("未知 Panda 演示")
            runner.pick_place()
        except Cancelled:
            return {"status": "cancelled", **runner.report()}
        except Paused as exc:
            result = {"status": "paused", "reason": str(exc), **runner.report()}
        else:
            result = runner.report()
            result["status"] = ("completed" if result["cube_lift_m"] >= 0.05
                                and result["target_dwell_s"] >= 0.5 and result["bilateral_grasp"]
                                else "grasp_failed")
        if progress:
            progress(result)
        if active and hold_viewer:
            while active.is_running() and not (cancelled and cancelled()):
                active.sync()
                sleep(0.02)
        return result
