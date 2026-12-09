"""Nonlinear MuJoCo cart-pole with energy swing-up, LQR and constrained MPC."""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.linalg import block_diag, solve_discrete_are
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.signal import cont2discrete

ASSET = Path(__file__).resolve().parents[1] / "assets" / "cartpole.xml"
DT = .02
WEIGHTS = np.diag([8., 85., 3., 5.])
EFFORT = .20


@dataclass(frozen=True)
class CartpoleConfig:
    rail_m: float = .296
    force_n: float = 10.
    duration_s: float = 6.
    initial_state: tuple = (.215, -.10, .38, .15)
    disturbance_n_m: float = 0.

    def __post_init__(self):
        if (len(self.initial_state) != 4
                or not np.isfinite([self.rail_m, self.force_n, self.duration_s,
                                    self.disturbance_n_m, *self.initial_state]).all()
                or not .12 <= self.rail_m <= 2.30 or not .5 <= self.force_n <= 13
                or not 1 <= self.duration_s <= 25 or abs(self.initial_state[0]) >= self.rail_m):
            raise ValueError("倒立摆轨道、力上限或初始状态无效")


def make_model():
    model = mujoco.MjModel.from_xml_path(str(ASSET))
    return model, mujoco.MjData(model)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def state_of(data):
    return np.array([data.qpos[0], wrap(data.qpos[1]), data.qvel[0], data.qvel[1]])


def local_dynamics(model):
    """Differentiate the actual plant at the upright equilibrium and ZOH it."""
    scratch = mujoco.MjData(model)

    def derivative(x, u):
        scratch.qpos[:] = x[:2]
        scratch.qvel[:] = x[2:]
        scratch.ctrl[0] = u
        mujoco.mj_forward(model, scratch)
        return np.r_[scratch.qvel, scratch.qacc]

    h = 1e-5
    zeros = np.zeros(4)
    matrix = np.column_stack([(derivative(delta, 0.) - derivative(-delta, 0.)) / (2 * h)
                              for delta in np.eye(4) * h])
    force = ((derivative(zeros, h) - derivative(zeros, -h)) / (2 * h))[:, None]
    a, b, *_ = cont2discrete((matrix, force, np.eye(4), np.zeros((4, 1))), DT)
    terminal = solve_discrete_are(a, b, WEIGHTS, [[EFFORT]])
    gain = (b.T @ terminal @ a / (EFFORT + (b.T @ terminal @ b)[0, 0]))[0]
    return a, b[:, 0], gain, terminal


class TrackMPC:
    def __init__(self, a, b, terminal, rail, force, horizon=36):
        self.force = force
        self.boundary = rail - .014
        self.guess = np.zeros(horizon)
        self.states = np.vstack([np.linalg.matrix_power(a, i + 1) for i in range(horizon)])
        control = np.zeros((4 * horizon, horizon))
        for i in range(horizon):
            for j in range(i + 1):
                control[4 * i:4 * (i + 1), j] = np.linalg.matrix_power(a, i - j) @ b
        weights = block_diag(*([WEIGHTS] * (horizon - 1)), terminal)
        # Keep both the effort curvature and the stopping tolerance visible
        # when the terminal state weight magnifies the condensed Hessian.
        scale = float(np.max(np.diag(control.T @ weights @ control)) + EFFORT) / 1000.
        self.hessian = (control.T @ weights @ control + EFFORT * np.eye(horizon)) / scale
        self.state_gradient = control.T @ weights @ self.states / scale
        self.track_control = control[::4]
        self.bounds = Bounds(-force, force)

    def command(self, state):
        track = self.states[::4] @ state
        gradient = self.state_gradient @ state
        k = self.hessian

        def objective(u):
            return .5 * (u @ k @ u) + gradient @ u

        begin = perf_counter()
        result = minimize(objective, self.guess, jac=lambda u: k @ u + gradient, method="SLSQP",
                          bounds=self.bounds, constraints=LinearConstraint(
                              self.track_control, -self.boundary - track, self.boundary - track),
                          options={"maxiter": 42, "ftol": 5e-9})
        elapsed = 1000 * (perf_counter() - begin)
        planned = track + self.track_control @ result.x
        valid = bool(result.success and np.max(np.abs(planned)) <= self.boundary + 1e-6
                     and np.max(np.abs(result.x)) <= self.force + 1e-8)
        if valid:
            self.guess[:] = np.r_[result.x[1:], result.x[-1]]
            action = result.x[0]
        else:
            self.guess[:] = 0
            action = np.clip(-12 * state[0] - 10 * state[2], -self.force, self.force)
        return float(action), {"qp_solved": valid, "qp_ms": elapsed, "qp_slack": 0.,
                               "qp_rows": 2 * len(planned),
                               "qp_active": int(np.sum(np.abs(planned) >= self.boundary - 1e-4)),
                               "predicted_peak_x_m": float(np.max(np.abs(planned)))}


def swing_force(model, data, state):
    moment = np.empty((2, 2))
    mujoco.mj_fullM(model, moment, data.qM)
    pole = model.body("pole")
    reference = float(pole.mass[0] * pole.ipos[2] * -model.opt.gravity[2])
    energy = .5 * moment[1, 1] * state[3]**2 + reference * np.cos(state[1])
    acceleration = 2.65 * ((energy - reference) / reference) * state[3] * np.cos(state[1]) - 1.35 * state[0] - 1.5 * state[2]
    bias = data.qfrc_bias - data.qfrc_passive
    # Eliminate the unactuated hinge acceleration by the Schur complement.
    ratio = moment[0, 1] / moment[1, 1]
    force = (moment[0, 0] - ratio * moment[1, 0]) * acceleration + bias[0] - ratio * bias[1]
    return float(force), float(energy / reference)


def run_cartpole(controller, config=CartpoleConfig()):
    if controller not in ("swingup", "lqr", "mpc"):
        raise ValueError("未知倒立摆控制器")
    model, data = make_model()
    a, b, gain, terminal = local_dynamics(model)
    solver = TrackMPC(a, b, terminal, config.rail_m, config.force_n) if controller == "mpc" else None
    data.qpos[:] = config.initial_state[:2]
    data.qvel[:] = config.initial_state[2:]
    mujoco.mj_forward(model, data)
    phase = "energy" if controller == "swingup" else controller
    switches, samples = [], []
    peak = abs(data.qpos[0])
    breaches = 0
    for tick in range(round(config.duration_s / DT) + 1):
        state = state_of(data)
        time = float(data.time)
        _, energy = swing_force(model, data, state)
        if controller == "swingup":
            if phase == "energy" and abs(state[1]) < .34 and abs(state[3]) < 1.25 and abs(state[0]) < .70:
                phase = "lqr"
                switches.append(time)
            elif phase == "lqr" and abs(state[1]) > .58:
                phase = "energy"
        details = {}
        if phase == "energy":
            action, _ = swing_force(model, data, state)
        elif solver:
            action, details = solver.command(state)
        else:
            action = -gain @ state
        force = float(np.clip(action, -config.force_n, config.force_n))
        push = config.disturbance_n_m if .65 <= tick * DT < .75 else 0.
        samples.append({"time_s": time, "phase": phase, "state": state.tolist(), "x_m": float(state[0]),
                        "angle_rad": float(state[1]), "state_error": float(np.linalg.norm(state)),
                        "force_n": force, "disturbance_nm": push, "energy_ratio": energy, **details})
        if tick == round(config.duration_s / DT):
            break
        data.ctrl[0] = force
        data.qfrc_applied[1] = push
        for _ in range(round(DT / model.opt.timestep)):
            mujoco.mj_step(model, data)
            peak = max(peak, abs(data.qpos[0]))
            breaches += abs(data.qpos[0]) > config.rail_m + 1e-8
        mujoco.mj_forward(model, data)
    tail = samples[-1]
    times = [row["qp_ms"] for row in samples if "qp_ms" in row]
    stable = abs(tail["angle_rad"]) < .035 and abs(tail["x_m"]) < .035 and abs(tail["state"][3]) < .12
    return {"controller": controller, "status": "completed" if stable else "not_settled",
            "config": asdict(config), "samples": samples, "peak_x_m": float(peak),
            "rail_violations": int(breaches), "peak_force_n": max(abs(row["force_n"]) for row in samples),
            "terminal_angle_rad": tail["angle_rad"], "terminal_x_m": tail["x_m"],
            "switch_times_s": switches, "qp_failures": sum(not row.get("qp_solved", True) for row in samples),
            "qp_median_ms": float(np.median(times)) if times else None,
            "qp_p95_ms": float(np.quantile(times, .95)) if times else None}


def experiment(scenario):
    if scenario == "compare":
        config = CartpoleConfig()
        runs = [run_cartpole(method, config) for method in ("lqr", "mpc")]
    elif scenario == "swingup":
        config = CartpoleConfig(rail_m=1.8, force_n=13., duration_s=14., initial_state=(0., np.pi - .075, 0., 0.))
        runs = [run_cartpole("swingup", config)]
    elif scenario == "disturbance":
        config = CartpoleConfig(rail_m=.50, initial_state=(0., .035, 0., 0.), disturbance_n_m=.22, duration_s=4.)
        runs = [run_cartpole("lqr", config)]
    else:
        raise ValueError("未知倒立摆工况")
    return {"experiment": f"cartpole-{scenario}", "scenario": scenario, "runs": runs}
