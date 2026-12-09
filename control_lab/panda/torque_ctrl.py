"""Computed-torque tracking on native Panda motors with a relative-degree-two CBF."""
from dataclasses import asdict
from time import perf_counter

import mujoco
import numpy as np

from .advanced import CBF_GOAL, CBF_START, _place_arm, frame_sample
from .motion import inverse_kinematics, tcp_jacobians
from .scene import MovingObstacle, build_scene
from .whole_body import ContactMonitor, LinkSpheres, _physical_step, project_joint_velocity

TORQUE_LIMITS = np.array([87., 87., 87., 87., 12., 12., 12.])
OBSTACLE = MovingObstacle((.86, -.03, .462), (.39, -.03, .462), .145)
CONTROL_DT = .01


def torque_scene(obstacle=OBSTACLE):
    return build_scene(obstacle, native_motor_limits=TORQUE_LIMITS)


def model_with_mass_scale(scale, obstacle):
    if not np.isfinite(scale) or not .5 <= scale <= 1.5:
        raise ValueError("动力学质量缩放须为 0.5–1.5")
    reference = torque_scene(obstacle)
    model = reference.model
    for body_id in range(model.body("link1").id, model.body("cube").id):
        model.body_mass[body_id] *= scale
        model.body_inertia[body_id] *= scale
    mujoco.mj_setConst(model, reference.data)
    return reference


def arm_dynamics(reference, qpos, qvel):
    model, data = reference.model, reference.data
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, mass, data.qM)
    ids = reference.dofs
    # qfrc_bias is h(q,dq). The nominal inverse dynamics also offsets
    # modeled passive joint damping, which MuJoCo applies separately.
    bias = (data.qfrc_bias - data.qfrc_passive)[ids]
    return mass[np.ix_(ids, ids)], bias


def reference_at(start, goal, t, duration=3.05):
    s = float(np.clip(t / duration, 0, 1))
    displacement = goal - start
    position = start + (10 * s**3 - 15 * s**4 + 6 * s**5) * displacement
    velocity = ((30 * s**2 - 60 * s**3 + 30 * s**4) / duration) * displacement
    acceleration = ((60 * s - 180 * s**2 + 120 * s**3) / duration**2) * displacement
    return position, velocity, acceleration


def hocbf_torque(scene, spheres, mass, bias, nominal, center, obstacle_velocity):
    points, derivative = spheres.kinematics(scene)
    relative = points - center
    distance = np.maximum(np.linalg.norm(relative, axis=1), 1e-8)
    tool_velocity = derivative @ scene.data.qvel[scene.dofs]
    relative_velocity = tool_velocity - obstacle_velocity
    radius = spheres.radii + scene.obstacle.radius + .022
    h = np.square(distance) - np.square(radius)
    h_dot = 2 * np.einsum("ij,ij->i", relative, relative_velocity)
    jac_dot_qdot = np.zeros_like(relative)
    jdot = np.empty((3, scene.model.nv))
    jdot_r = np.empty_like(jdot)
    for index, site in enumerate(spheres.ids):
        body = int(scene.model.site_bodyid[site])
        mujoco.mj_jacDot(scene.model, scene.data, jdot, jdot_r, points[index], body)
        jac_dot_qdot[index] = jdot @ scene.data.qvel
    normal = relative / distance[:, None]
    projected_jac = np.einsum("ij,ijk->ik", normal, derivative)
    wrench_map = np.linalg.solve(mass, projected_jac.T).T
    omega = 7.
    # h_DD + 2*omega*h_D + omega**2*h >= 0, using a locally linear
    # moving sphere and the arm's model acceleration M^-1(tau-bias).
    natural = np.sum(relative_velocity**2, axis=1) / distance
    natural += np.einsum("ij,ij->i", normal, jac_dot_qdot)
    target = -(natural + (2 * omega * h_dot + omega**2 * h) / (2 * distance))
    target += wrench_map @ bias
    matrix = wrench_map * TORQUE_LIMITS
    possible = target > -np.abs(matrix).sum(axis=1) + 1e-10
    matrix, target = matrix[possible], target[possible]
    then = perf_counter()
    scaled, slack, solved = project_joint_velocity(nominal / TORQUE_LIMITS, matrix, target,
                                                  -np.ones(7), np.ones(7), 140., normalize_rows=True)
    qp_time = 1000 * (perf_counter() - then)
    return scaled * TORQUE_LIMITS, {
        "qp_ms": qp_time, "qp_rows": int(possible.sum()), "qp_active": int(np.sum(matrix @ scaled + slack - target < 5e-5)),
        "qp_slack": float(slack.max()) if slack.size else 0., "qp_solved": bool(solved),
    }


def run_torque(scale=1.0, obstacle=OBSTACLE):
    scene = torque_scene(obstacle)
    reference = model_with_mass_scale(scale, obstacle)
    qi = _place_arm(scene, CBF_START, position_servo=False)
    qf = inverse_kinematics(scene, CBF_GOAL)
    joints = scene.qpos
    speeds = scene.dofs
    command = scene.data.ctrl.copy()
    spheres, monitor = LinkSpheres(scene), ContactMonitor(scene)
    clearance = monitor.sample(scene)
    samples = []
    corrections = 0
    peak = np.zeros(7)
    physics_per_control = round(CONTROL_DT / scene.model.opt.timestep)
    for _ in range(round(6.20 / CONTROL_DT) + 1):
        data = scene.data
        time = float(data.time)
        q_target, v_target, a_target = reference_at(qi, qf, time)
        error = q_target - data.qpos[joints]
        accel = a_target + 92. * error + 19. * (v_target - data.qvel[speeds])
        mass, bias = arm_dynamics(reference, data.qpos, data.qvel)
        nominal = mass @ accel + bias
        center, ball_velocity = obstacle.sample(time)
        torque, diagnostics = hocbf_torque(scene, spheres, mass, bias, nominal, center, ball_velocity)
        corrections += np.linalg.norm(torque - np.clip(nominal, -TORQUE_LIMITS, TORQUE_LIMITS)) > 1e-5
        singular = np.linalg.svd(tcp_jacobians(scene)[0], compute_uv=False)
        samples.append({**frame_sample(scene), **diagnostics,
                        "joint_target_rad": q_target.tolist(), "joint_position_rad": data.qpos[joints].tolist(),
                        "state_error": float(np.linalg.norm(error)), "clearance_m": clearance, "obstacle_m": center.tolist(),
                        "jacobian_condition": float(singular[0] / singular[-1]),
                        "manipulability": float(np.prod(singular)), "torque_nm": torque.tolist()})
        if monitor.collision or time >= 6.20 - 1e-8:
            break
        command[scene.actuators] = torque
        for _ in range(physics_per_control):
            _physical_step(scene, command)
            peak = np.maximum(peak, np.abs(data.actuator_force[scene.actuators]))
            clearance = monitor.sample(scene)
            if monitor.collision:
                break
    error = float(np.linalg.norm(scene.data.qpos[joints] - qf))
    return {"mass_scale": scale, "status": "collision" if monitor.collision else "completed" if error < .10 else "timed_out",
            "collision_free": not monitor.collision, "time_s": float(scene.data.time),
            "joint_error_rmse_rad": float(np.sqrt(np.mean([row["state_error"]**2 for row in samples]))),
            "terminal_error_rad": error, "peak_torques_nm": peak.tolist(),
            "min_full_body_clearance_m": monitor.minimum, "closest_link": monitor.closest,
            "cbf_corrections": int(corrections), "qp_failures": sum(not s["qp_solved"] for s in samples), "samples": samples}


def torque_comparison():
    return {"experiment": "panda-torque-control",
            "parameters": {"obstacle": asdict(OBSTACLE), "torque_limit_nm": TORQUE_LIMITS.tolist(),
                           "control_dt_s": CONTROL_DT},
            "runs": [run_torque(scale) for scale in (1., .8, 1.2)]}
