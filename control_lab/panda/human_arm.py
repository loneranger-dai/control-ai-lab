"""Two rigid human-arm links and a hand, with a six-sphere QP envelope."""
from dataclasses import asdict, dataclass
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .advanced import CBF_GOAL, CBF_START, _place_arm, frame_sample
from .motion import joint_bounds, tcp_jacobians, tcp_joint_rate
from .perception import Estimate
from .scene import build_scene
from .whole_body import DEFAULT_POLICY, DT, JOINT_MARGIN, VELOCITY_LIMIT, LinkSpheres
from .whole_body import _qp_nominal_velocity, project_joint_velocity, robot_collision_geoms


@dataclass(frozen=True)
class ArmMotion:
    mode: str = "sine"
    shoulder_xyz: tuple = (.845, .015, .475)
    shoulder_mid: float = .82
    shoulder_amplitude: float = .85
    elbow_mid: float = -.27
    elbow_amplitude: float = .44
    frequency_hz: float = .285
    phase: float = -.98
    upper_m: float = .17
    lower_m: float = .16

    def __post_init__(self):
        values = [*self.shoulder_xyz, self.shoulder_mid, self.shoulder_amplitude, self.elbow_mid,
                  self.elbow_amplitude, self.frequency_hz, self.phase, self.upper_m, self.lower_m]
        if (self.mode not in ("sine", "sweep") or len(self.shoulder_xyz) != 3
                or not np.isfinite(values).all() or not .03 <= self.frequency_hz <= .8
                or not .08 <= min(self.upper_m, self.lower_m) <= max(self.upper_m, self.lower_m) <= .26):
            raise ValueError("拟人臂运动或尺寸无效")

    def angles(self, t):
        omega = 2 * np.pi * self.frequency_hz
        phase = omega * t + self.phase

        def profile(angle):
            if self.mode == "sine":
                return np.sin(angle), np.cos(angle) * omega
            cycle = (angle / (2 * np.pi)) % 1
            return 1 - 4 * abs(cycle - .5), 4 * self.frequency_hz * (1 if cycle < .5 else -1)

        shoulder, shoulder_rate = profile(phase)
        elbow, elbow_rate = profile(phase + .58)
        return (self.shoulder_mid - self.shoulder_amplitude * shoulder,
                self.elbow_mid + self.elbow_amplitude * elbow,
                -self.shoulder_amplitude * shoulder_rate,
                self.elbow_amplitude * elbow_rate)

    def kinematics(self, t):
        shoulder, elbow, sd, ed = self.angles(t)
        joint = np.asarray(self.shoulder_xyz, dtype=float)
        first = np.array([-np.cos(shoulder), np.sin(shoulder), 0.])
        second_angle = shoulder + elbow
        second = np.array([-np.cos(second_angle), np.sin(second_angle), 0.])
        first_v = sd * np.array([np.sin(shoulder), np.cos(shoulder), 0.])
        second_v = (sd + ed) * np.array([np.sin(second_angle), np.cos(second_angle), 0.])
        bend = joint + self.upper_m * first
        bend_v = self.upper_m * first_v
        wrist = bend + self.lower_m * second
        wrist_v = bend_v + self.lower_m * second_v
        hand = wrist + .035 * second
        hand_v = wrist_v + .035 * second_v
        points = np.vstack((joint, joint + .5 * self.upper_m * first, bend,
                            bend + .37 * self.lower_m * second, bend + .74 * self.lower_m * second, hand))
        velocities = np.vstack((np.zeros(3), .5 * bend_v, bend_v,
                                bend_v + .37 * self.lower_m * second_v,
                                bend_v + .74 * self.lower_m * second_v, hand_v))
        # The two axial capsules have larger analytic coverage at the sphere sample gaps.
        ru = np.hypot(.036, self.upper_m / 4)
        rf = np.hypot(.032, .23 * self.lower_m + .0175)
        return points, velocities, np.array([ru, ru, max(ru, rf), rf, rf, max(.057, rf)]), joint, bend, wrist, hand


NAMES = ("human_upper", "human_forearm", "human_hand")


def human_scene(motion=ArmMotion()):
    def append(world):
        for index, (name, length, radius, tint) in enumerate(zip(
            NAMES, (motion.upper_m, motion.lower_m, 0), (.036, .032, .044),
            (".95 .52 .25 1", ".97 .62 .33 1", ".95 .43 .25 1")
        )):
            body = ET.SubElement(world, "body", name=name, mocap="true",
                                 pos=f"1.1 {index * .25:.2f} .48")
            geom_size = f"{radius} {length / 2}" if length else str(radius)
            ET.SubElement(body, "geom", name=name, type="capsule" if length else "sphere",
                          size=geom_size, rgba=tint)
    scene = build_scene(augment_world=append)
    place_human(scene, motion, 0.)
    return scene


def place_human(scene, motion, time_s):
    _, _, _, shoulder, elbow, wrist, hand = motion.kinematics(time_s)
    for name, start, end in zip(NAMES, (shoulder, elbow, hand), (elbow, wrist, hand)):
        mocap = int(scene.model.body(name).mocapid[0])
        scene.data.mocap_pos[mocap] = (start + end) / 2
        if name != "human_hand":
            axis = (end - start) / np.linalg.norm(end - start)
            # Both links are horizontal, so a fixed 90-degree rotation maps +Z to their axis.
            rotation = Rotation.from_rotvec(.5 * np.pi * np.cross([0., 0., 1.], axis))
            scene.data.mocap_quat[mocap] = rotation.as_quat(scalar_first=True)
    mujoco.mj_forward(scene.model, scene.data)


class HumanDistances:
    def __init__(self, scene):
        self.robot = robot_collision_geoms(scene.model)
        self.human = np.array([scene.model.geom(name).id for name in NAMES])
        self.minimum = float("inf")
        self.closest = None

    def read(self, scene):
        model, data = scene.model, scene.data
        relative = data.geom_xpos[self.robot, None] - data.geom_xpos[self.human]
        lower = np.linalg.norm(relative, axis=2) - model.geom_rbound[self.robot, None] - model.geom_rbound[self.human]
        best = 2.
        for linear in np.argsort(lower, axis=None):
            i, j = np.unravel_index(linear, lower.shape)
            if lower[i, j] >= best:
                break
            g, h = int(self.robot[i]), int(self.human[j])
            distance = mujoco.mj_geomDistance(model, data, g, h, best, None)
            if distance < best:
                best = distance
                if best < self.minimum:
                    self.minimum = best
                    self.closest = (model.body(int(model.geom_bodyid[g])).name, model.geom(h).name)
        return float(best)


def multi_sphere_rate(points, derivative, robot_radii, centers, velocities, radii, nominal, lower, upper):
    delta = points[:, None] - centers
    distance = np.maximum(np.linalg.norm(delta, axis=2), 1e-8)
    normals = delta / distance[..., None]
    matrix = np.einsum("ijk,ikl->ijl", normals, derivative).reshape(-1, len(nominal))
    safe = robot_radii[:, None] + radii + DEFAULT_POLICY.standoff_m
    rhs = (np.einsum("ijk,jk->ij", normals, velocities)
           - DEFAULT_POLICY.alpha * (distance**2 - safe**2) / (2 * distance)).ravel()
    # Remove only constraints satisfied by every rate in the joint velocity box.
    worst = np.minimum(matrix * lower, matrix * upper).sum(axis=1)
    use = rhs > worst + 1e-9
    rows, boundary = matrix[use], rhs[use]
    started = perf_counter()
    rate, slack, solved = project_joint_velocity(nominal, rows, boundary, lower, upper, DEFAULT_POLICY.slip_weight)
    elapsed = 1000 * (perf_counter() - started)
    active = int(np.count_nonzero(rows @ rate + slack - boundary < 5e-5))
    return rate, {"qp_ms": elapsed, "qp_rows": int(use.sum()), "qp_active": active,
                  "qp_slack": float(slack.max()) if slack.size else 0.,
                  "converged": bool(solved), "pairs": int(rhs.size)}


def run_human_arm(motion=ArmMotion(), *, view_duration=8.):
    scene = human_scene(motion)
    commands = scene.data.ctrl.copy()
    commands[scene.actuators] = _place_arm(scene, CBF_START, position_servo=True)
    distance = HumanDistances(scene)
    spheres = LinkSpheres(scene)
    bounds = joint_bounds(scene)
    goal = np.array(CBF_GOAL)
    trace, diagnostics = [], []
    clearance = distance.read(scene)
    status = "timed_out"
    for tick in range(round(view_duration / DT) + 1):
        t = float(scene.data.time)
        position = scene.data.site_xpos[scene.tcp].copy()
        error = float(np.linalg.norm(position - goal))
        final = clearance <= 0 or error < .012 or tick == round(view_duration / DT)
        if final:
            status = "collision" if clearance <= 0 else "completed" if error < .012 else "timed_out"
        centers, velocities, radii, *_ = motion.kinematics(t)
        nearest = int(np.argmin(np.linalg.norm(centers - position, axis=1) - radii))
        nominal = tcp_joint_rate(scene, _qp_nominal_velocity(
            position, goal, Estimate(centers[nearest], velocities[nearest], 0.), DEFAULT_POLICY, radii[nearest]))
        q = scene.data.qpos[scene.qpos]
        lo = np.clip((bounds[:, 0] + JOINT_MARGIN - q) / DT, -VELOCITY_LIMIT, VELOCITY_LIMIT)
        hi = np.clip((bounds[:, 1] - JOINT_MARGIN - q) / DT, -VELOCITY_LIMIT, VELOCITY_LIMIT)
        points, jac = spheres.kinematics(scene)
        if not final:
            rate, details = multi_sphere_rate(points, jac, spheres.radii, centers, velocities, radii, nominal, lo, hi)
            diagnostics.append(details)
        else:
            details = {}
        singular = np.linalg.svd(tcp_jacobians(scene)[0], compute_uv=False)
        trace.append({**frame_sample(scene), **details, "state_error": error, "clearance_m": clearance,
                      "human_points_m": centers.tolist(), "jacobian_condition": float(singular[0] / singular[-1]),
                      "manipulability": float(np.prod(singular)), "torque_nm": scene.data.actuator_force[scene.actuators].tolist()})
        if final:
            break
        commands[scene.actuators] = np.clip(commands[scene.actuators] + DT * rate,
                                           bounds[:, 0] + JOINT_MARGIN, bounds[:, 1] - JOINT_MARGIN)
        scene.data.ctrl[:] = commands
        for _ in range(5):
            mujoco.mj_step(scene.model, scene.data)
            place_human(scene, motion, scene.data.time)
            clearance = distance.read(scene)
            if clearance <= 0:
                break
    clock = [row["qp_ms"] for row in diagnostics]
    return {"experiment": "panda-human-arm", "status": status, "parameters": asdict(motion),
            "time_s": float(scene.data.time), "goal_error_m": error, "min_full_body_clearance_m": distance.minimum,
            "closest_pair": distance.closest, "qp_median_ms": float(np.median(clock)) if clock else None,
            "qp_p95_ms": float(np.quantile(clock, .95)) if clock else None,
            "qp_max_active": max((row["qp_active"] for row in diagnostics), default=0),
            "qp_max_rows": max((row["qp_rows"] for row in diagnostics), default=0),
            "qp_failed": sum(not row["converged"] for row in diagnostics), "samples": trace}
