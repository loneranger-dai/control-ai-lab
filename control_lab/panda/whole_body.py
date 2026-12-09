"""Multi-link joint-velocity QP and a common, independently scored Panda trial."""
from dataclasses import asdict, dataclass
from time import perf_counter

import mujoco
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from .advanced import CBF_GOAL, CBF_START, _bounded_velocity, _nominal_velocity, _place_arm, frame_sample
from .clearance import ClearanceGuard, Paused, cbf_velocity, speed_scale
from .motion import joint_bounds, tcp_jacobians, tcp_joint_rate
from .perception import Estimate, RGBDPerception
from .scene import ARM_ENVELOPES, MovingObstacle

METHODS = ("v1_hard_stop", "v2_tcp_cbf", "v3_ground_truth", "v3_rgbd")
DT = .01
VELOCITY_LIMIT = 1.35
HORIZON = 8.
JOINT_MARGIN = .018
GOAL_TOLERANCE = .012


@dataclass(frozen=True)
class QPPolicy:
    standoff_m: float = .030
    alpha: float = 4.8
    slip_weight: float = 650.
    tangent_speed: float = .065
    vision_extra_m: float = .010
    upward_bias: float = 0.
    palm_wings: bool = False


DEFAULT_POLICY = QPPolicy(standoff_m=.032, alpha=4., tangent_speed=.12,
                          vision_extra_m=.012, upward_bias=-.50, palm_wings=True)


class LinkSpheres:
    def __init__(self, scene, *, palm_wings=True):
        model = scene.model
        sites = [entry for entry in ARM_ENVELOPES if palm_wings or entry[0] not in ("palm_left", "palm_right")]
        self.ids = np.array([model.site("tcp" if name == "tcp" else f"cbf_{name}").id
                             for name, _, _, _ in sites])
        self.radii = np.array([radius for _, _, _, radius in sites])
        self._jac_p = np.zeros((3, model.nv))
        self._jac_r = np.zeros_like(self._jac_p)

    def kinematics(self, scene):
        points = scene.data.site_xpos[self.ids]
        derivative = np.empty((len(points), 3, len(scene.dofs)))
        for index, site in enumerate(self.ids):
            mujoco.mj_jacSite(scene.model, scene.data, self._jac_p, self._jac_r, int(site))
            derivative[index] = self._jac_p[:, scene.dofs]
        return points, derivative


def project_joint_velocity(nominal, matrix, rhs, lower, upper, weight, *, normalize_rows=False):
    """Minimize joint-velocity correction plus independent quadratic barrier slacks."""
    n = len(nominal)
    m = len(rhs)
    clipped = np.clip(nominal, lower, upper)
    relaxed = np.maximum(rhs - matrix @ clipped, 0.)
    if not np.any(relaxed > 1e-9):
        return clipped, relaxed, True
    # This starting point is feasible by construction. Slacks never relax joint limits.
    full_matrix = np.column_stack((matrix, np.eye(m)))
    bounds = Bounds(np.r_[lower, np.zeros(m)], np.r_[upper, np.full(m, np.inf)])
    if normalize_rows:
        # Scale each entire inequality, including its slack coefficient.
        # Feasibility is checked below in the original physical units.
        row_norm = np.linalg.norm(full_matrix, axis=1)
        constraint = LinearConstraint(full_matrix / row_norm[:, None], rhs / row_norm, np.inf)
    else:
        constraint = LinearConstraint(full_matrix, rhs, np.inf)

    def objective(value):
        error = value[:n] - nominal
        return .5 * (error @ error + weight * (value[n:] @ value[n:]))

    def gradient(value):
        return np.r_[value[:n] - nominal, weight * value[n:]]

    result = minimize(objective, np.r_[clipped, relaxed + 1e-8], jac=gradient,
                      bounds=bounds, constraints=constraint,
                      method="SLSQP", options={"ftol": 1e-8, "maxiter": 35})
    if (result.success and np.all(np.isfinite(result.x))
            and np.min(full_matrix @ result.x - rhs) >= -1e-6):
        return result.x[:n], result.x[n:], True
    # Fail closed on a numerical error instead of falling back to unfiltered motion.
    hold = np.clip(np.zeros(n), lower, upper)
    return hold, np.maximum(rhs - matrix @ hold, 0.), False


def whole_body_rate(scene, spheres, nominal, estimate, radius, lower, upper, policy, *, visual=False, diagnostics=None):
    points, derivatives = spheres.kinematics(scene)
    relative = points - estimate.position
    distance = np.linalg.norm(relative, axis=1)
    normals = relative / np.maximum(distance[:, None], 1e-7)
    safety = spheres.radii + radius + policy.standoff_m
    if visual:
        safety = safety + policy.vision_extra_m + .04 * estimate.age_s
    barrier = distance**2 - safety**2
    matrix = np.einsum("ij,ijk->ik", normals, derivatives)
    rhs = normals @ estimate.velocity - policy.alpha * barrier / (2 * np.maximum(distance, 1e-7))
    started = perf_counter() if diagnostics is not None else None
    rate, slack, solved = project_joint_velocity(nominal, matrix, rhs, lower, upper, policy.slip_weight)
    if diagnostics is not None:
        diagnostics.update(qp_ms=1000 * (perf_counter() - started),
                           qp_rows=len(rhs), qp_active=int(np.sum(matrix @ rate + slack - rhs < 5e-5)),
                           qp_slack=float(slack.max()), qp_solved=bool(solved))
    return rate, slack, solved


def robot_collision_geoms(model):
    base = model.body("link0").id
    robot = {base}
    for body in range(base + 1, model.nbody):
        if int(model.body_parentid[body]) in robot:
            robot.add(body)
    return np.array([index for index, body in enumerate(model.geom_bodyid)
                     if int(body) in robot and (model.geom_contype[index] or model.geom_conaffinity[index])])


class ContactMonitor:
    """Independent distance/contact checker for every Panda collision geometry."""
    def __init__(self, scene):
        model = scene.model
        self.geoms = robot_collision_geoms(model)
        self.robot = frozenset(self.geoms.tolist())
        self.ball = model.geom("obstacle").id
        self.minimum = float("inf")
        self.closest = None
        self.minimum_time = None
        self.collision = False
        self._fromto = np.empty(6)

    def sample(self, scene):
        model, data = scene.model, scene.data
        # The bound only prunes exact queries that cannot improve this tick's minimum.
        offset = data.geom_xpos[self.geoms] - data.geom_xpos[self.ball]
        lower = np.linalg.norm(offset, axis=1) - model.geom_rbound[self.geoms] - scene.obstacle.radius
        best, nearest = 2., None
        for order in np.argsort(lower):
            if lower[order] >= best:
                break
            index = int(self.geoms[order])
            distance = mujoco.mj_geomDistance(model, data, index, self.ball, best, self._fromto)
            if distance < best:
                best, nearest = distance, index
        # Also retain signed penetrating contacts from the physics collision pipeline.
        for contact in data.contact:
            a, b = map(int, contact.geom)
            other = b if a == self.ball else a if b == self.ball else -1
            if other in self.robot and contact.dist < best:
                best, nearest = float(contact.dist), other
        if best < self.minimum:
            self.minimum = float(best)
            self.minimum_time = float(data.time)
            self.closest = model.body(int(model.geom_bodyid[nearest])).name if nearest is not None else None
        self.collision |= best <= 0
        return float(best)


def _qp_nominal_velocity(position, target, observation, policy, radius):
    delta = target - position
    speed = _bounded_velocity(2.3 * delta, .17)
    offset = position - observation.position
    distance = float(np.linalg.norm(offset))
    if distance < 1e-7:
        return speed
    normal = offset / distance
    left = np.array([-1., 0., policy.upward_bias])
    left /= np.linalg.norm(left)
    tangent = left - (left @ normal) * normal
    near = np.clip((.28 + radius - distance) / .18, 0., 1.)
    facing = np.clip(-(delta @ normal) / .045, 0., 1.)
    return speed + policy.tangent_speed * near**2 * (3 - 2 * near) * facing * tangent


def _physical_step(scene, command):
    model, data = scene.model, scene.data
    data.ctrl[:] = command
    mujoco.mj_step(model, data)
    data.mocap_pos[scene.obstacle_mocap] = scene.obstacle.sample(data.time)[0]
    mujoco.mj_forward(model, data)


def _rms(errors):
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else None


def run_trial(scene, method, *, noise_std=0., seed=0, policy=DEFAULT_POLICY, progress=None, cancelled=None,
              keep_samples=True, occlusions=(), visual_margin=True, escape=None, record_diagnostics=False):
    if method not in METHODS or scene.obstacle_mocap is None:
        raise ValueError("需要受支持的控制方式及移动障碍物")
    started = perf_counter()
    visual = method == "v3_rgbd"
    use_qp = method.startswith("v3_")
    obstacle = scene.obstacle
    commands = scene.data.ctrl.copy()
    commands[scene.actuators] = _place_arm(scene, CBF_START, position_servo=True)
    monitor = ContactMonitor(scene)
    clearance = monitor.sample(scene)
    bounds = joint_bounds(scene)
    goal = np.array(CBF_GOAL)
    spheres = LinkSpheres(scene, palm_wings=policy.palm_wings) if use_qp else None
    guard = None if use_qp else ClearanceGuard(scene, predict_motion=method == "v2_tcp_cbf")
    perception = (RGBDPerception(scene, radius=obstacle.radius, noise_std=noise_std, seed=seed,
                                occlusions=occlusions) if visual else None)
    maximum_slack = 0.
    maximum_joint_speed = 0.
    correction_count = 0
    qp_failures = 0
    halted_at = None
    horizon_stalled = False
    status = "timed_out"
    reason = "到达仿真时限"
    trace = []
    position_errors, velocity_errors = [], []
    rollout_error = float(np.linalg.norm(scene.data.site_xpos[scene.tcp] - goal))
    recent_best = rollout_error
    last_progress = 0.

    def result(state, explanation):
        return {"experiment": "panda-wholebody", "method": method, "status": state, "reason": explanation,
                "parameters": {"obstacle": asdict(obstacle), "start_m": CBF_START, "goal_m": CBF_GOAL,
                               "depth_noise_std_m": noise_std, "seed": seed, "policy": asdict(policy),
                               "control_dt_s": DT, "physics_dt_s": scene.model.opt.timestep,
                               "occlusions_s": occlusions, "visual_margin": visual_margin},
                "task_completed": state == "completed", "collision_free": not monitor.collision,
                "deadlock": state in ("timed_out", "paused") and (halted_at is not None or horizon_stalled),
                "hard_stop_s": halted_at, "goal_error_m": rollout_error, "min_full_body_clearance_m": monitor.minimum,
                "min_accepted_clearance_m": monitor.minimum, "current_clearance_m": clearance,
                "closest_link": monitor.closest, "closest_time_s": monitor.minimum_time,
                "time_s": float(scene.data.time), "wall_s": perf_counter() - started,
                "correction_count": int(correction_count), "max_slack_m_s": maximum_slack,
                "max_actual_joint_speed_rad_s": maximum_joint_speed, "qp_failures": qp_failures,
                "position_rmse_mm": _rms(position_errors), "velocity_rmse_m_s": _rms(velocity_errors),
                "rgbd_frames": perception.frames if perception else None,
                "rgbd_detections": perception.detections if perception else None,
                "rgbd_dropped_frames": perception.dropped_frames if perception else None,
                "escape_events": escape.events if escape else [],
                "monitored_geoms": len(monitor.geoms), "samples": trace}

    try:
        for tick in range(round(HORIZON / DT) + 1):
            data = scene.data
            time_s = float(data.time)
            position = data.site_xpos[scene.tcp].copy()
            rollout_error = float(np.linalg.norm(position - goal))
            # Truth is for the named baselines and post-hoc scoring only.
            true_position, true_velocity = obstacle.sample(time_s)
            observation = perception.estimate(time_s) if perception else Estimate(true_position, true_velocity, 0.)
            if perception and observation is not None:
                position_errors.append(1000 * float(np.linalg.norm(observation.position - true_position)))
                velocity_errors.append(float(np.linalg.norm(observation.velocity - true_velocity)))
            diagnostics = {} if record_diagnostics and keep_samples else None
            if keep_samples and (record_diagnostics or tick % 5 == 0 or monitor.collision):
                trace.append({**frame_sample(scene), "obstacle_m": true_position.tolist(),
                              "obstacle_estimate_m": observation.position.tolist() if perception and observation else None,
                              "clearance_m": clearance, "goal_error_m": rollout_error})
                if diagnostics is not None:
                    singular = np.linalg.svd(tcp_jacobians(scene)[0], compute_uv=False)
                    trace[-1].update(jacobian_condition=float(singular[0] / max(1e-12, singular[-1])),
                                     manipulability=float(np.prod(singular)),
                                     torque_nm=data.actuator_force[scene.actuators].tolist())
            if progress and tick % 10 == 0:
                progress(result("running", ""))
            if cancelled and cancelled():
                status, reason = "cancelled", "用户取消"
                break
            if monitor.collision:
                status, reason = "collision", f"动态球接触 {monitor.closest}"
                break
            if rollout_error < GOAL_TOLERANCE:
                status, reason = "completed", "末端到达目标"
                break
            if rollout_error < recent_best - .008:
                recent_best, last_progress = rollout_error, time_s
            horizon_stalled = time_s - last_progress > 1.5
            if tick == round(HORIZON / DT):
                if halted_at is not None:
                    status, reason = "paused", "硬停止后保持现场，障碍持续运动"
                elif horizon_stalled:
                    reason = "连续 1.5 s 未取得有效进展"
                break

            qpos = data.qpos[scene.qpos]
            rates_lo = np.maximum(-VELOCITY_LIMIT, (bounds[:, 0] + JOINT_MARGIN - qpos) / DT)
            rates_hi = np.minimum(VELOCITY_LIMIT, (bounds[:, 1] - JOINT_MARGIN - qpos) / DT)
            # Keep recovery feasible if a real joint is momentarily outside the tightened interval.
            rates_lo = np.clip(rates_lo, -VELOCITY_LIMIT, VELOCITY_LIMIT)
            rates_hi = np.clip(rates_hi, -VELOCITY_LIMIT, VELOCITY_LIMIT)
            if halted_at is not None or observation is None:
                commands[scene.actuators] = qpos
            else:
                if use_qp:
                    desired = _qp_nominal_velocity(position, goal, observation, policy, obstacle.radius)
                    if escape:
                        desired = escape.velocity(time_s, position, goal, observation, desired)
                    nominal = tcp_joint_rate(scene, desired)
                    rate, slack, solved = whole_body_rate(scene, spheres, nominal, observation, obstacle.radius,
                                                          rates_lo, rates_hi, policy, visual=visual and visual_margin,
                                                          diagnostics=diagnostics)
                    if diagnostics is not None:
                        trace[-1].update(diagnostics)
                    correction_count += np.linalg.norm(rate - nominal) > 1e-5
                    qp_failures += not solved
                    maximum_slack = max(maximum_slack, float(np.max(slack)))
                    if escape:
                        escape.observe_constraint(np.linalg.norm(rate - nominal))
                else:
                    desired = _bounded_velocity(2.3 * (goal - position), .17)
                    if method == "v2_tcp_cbf":
                        nominal = _nominal_velocity(position, goal, observation.position)
                        desired = cbf_velocity(position, nominal, observation.position,
                                               observation.velocity, obstacle.radius, buffer_m=.024)
                        correction_count += np.linalg.norm(desired - nominal) > 1e-5
                    else:
                        desired *= speed_scale(guard.current)
                    rate = np.clip(tcp_joint_rate(scene, desired), rates_lo, rates_hi)
                commands[scene.actuators] = np.clip(commands[scene.actuators] + DT * rate,
                                                   bounds[:, 0] + JOINT_MARGIN, bounds[:, 1] - JOINT_MARGIN)

            for _ in range(5):
                if guard is not None and halted_at is None:
                    try:
                        guard.step(commands)
                    except Paused:
                        halted_at = float(data.time)
                        commands[scene.actuators] = data.qpos[scene.qpos]
                        _physical_step(scene, commands)
                else:
                    _physical_step(scene, commands)
                maximum_joint_speed = max(maximum_joint_speed, float(np.max(np.abs(data.qvel[scene.dofs]))))
                clearance = monitor.sample(scene)
                if monitor.collision:
                    break
    finally:
        if perception:
            perception.close()
    return result(status, reason)
