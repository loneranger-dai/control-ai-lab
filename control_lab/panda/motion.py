"""Bounded differential IK and Panda command validation."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import GRASP_ROTATION


def tcp_jacobians(scene):
    pos = np.zeros((3, scene.model.nv))
    rot = np.zeros_like(pos)
    mujoco.mj_jacSite(scene.model, scene.data, pos, rot, scene.tcp)
    return pos[:, scene.dofs], rot[:, scene.dofs]


def tcp_rotation_error(scene, target=GRASP_ROTATION):
    actual = scene.data.site_xmat[scene.tcp].reshape(3, 3)
    return Rotation.from_matrix(target @ actual.T).as_rotvec()


def tcp_joint_rate(scene, tcp_velocity):
    pos, rot = tcp_jacobians(scene)
    jac = np.vstack((pos, 0.4 * rot))
    twist = np.r_[tcp_velocity, 0.4 * 4 * tcp_rotation_error(scene)]
    q_dot = jac.T @ np.linalg.solve(jac @ jac.T + 0.025**2 * np.eye(6), twist)
    return q_dot * min(1., 1.5 / max(1e-12, np.max(np.abs(q_dot))))


def joint_bounds(scene):
    ids = scene.model.actuator_trnid[scene.actuators, 0]
    return scene.model.jnt_range[ids]


def validate_joints(scene, target):
    goal = np.asarray(target, dtype=float)
    bounds = joint_bounds(scene)
    if (goal.shape != (7,) or not np.all(np.isfinite(goal))
            or np.any(goal < bounds[:, 0]) or np.any(goal > bounds[:, 1])):
        raise ValueError("七关节目标超出允许范围")
    return goal


def inverse_kinematics(scene, position, rotation=GRASP_ROTATION):
    position = np.asarray(position, dtype=float)
    if (position.shape != (3,) or not np.all(np.isfinite(position))
            or np.linalg.norm(position) > 0.93 or position[2] < 0.15):
        raise ValueError("目标超出 Panda 工作空间")
    model = scene.model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = scene.data.qpos
    bounds = joint_bounds(scene)
    lower, upper = bounds[:, 0] + 0.002, bounds[:, 1] - 0.002
    jac_p = np.zeros((3, model.nv))
    jac_r = np.zeros_like(jac_p)
    for _ in range(240):
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        residual_p = position - scratch.site_xpos[scene.tcp]
        current_rotation = scratch.site_xmat[scene.tcp].reshape(3, 3)
        residual_r = Rotation.from_matrix(rotation @ current_rotation.T).as_rotvec()
        if np.linalg.norm(residual_p) < 0.0006 and np.linalg.norm(residual_r) < 0.004:
            return scratch.qpos[scene.qpos].copy()
        mujoco.mj_jacSite(model, scratch, jac_p, jac_r, scene.tcp)
        jacobian = np.vstack((jac_p[:, scene.dofs], 0.4 * jac_r[:, scene.dofs]))
        residual = np.r_[residual_p, 0.4 * residual_r]
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.025**2 * np.eye(6), residual)
        delta *= min(1.0, 0.045 / max(1e-12, np.max(np.abs(delta))))
        scratch.qpos[scene.qpos] = np.clip(scratch.qpos[scene.qpos] + delta, lower, upper)
    raise ValueError(f"IK 未收敛：位置偏差 {np.linalg.norm(residual_p):.4f} m，姿态偏差 {np.linalg.norm(residual_r):.4f} rad")
