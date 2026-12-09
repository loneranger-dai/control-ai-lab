"""Sampled PID control of a mass–spring–damper plant (SI units)."""
from dataclasses import asdict, dataclass, replace
from math import isfinite

import control
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete


@dataclass(frozen=True)
class AxisConfig:
    mass: float = 1.0
    damping: float = 4.0
    stiffness: float = 20.0
    target: float = 0.1
    dt: float = 0.01
    duration: float = 12.0
    force_limit: float = 8.0
    pulse: float = 0.0
    pulse_start: float = 4.0
    pulse_duration: float = 0.5


@dataclass(frozen=True)
class Gains:
    kp: float = 60.0
    ki: float = 65.0
    kd: float = 8.0


@dataclass(frozen=True)
class MeasurementNoise:
    std_m: float = 0.002
    seed: int = 42

    def __post_init__(self):
        if not isfinite(self.std_m) or not 0 <= self.std_m <= 0.05:
            raise ValueError("位移噪声标准差须在 0–0.05 m 内")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("噪声种子须为无符号 32 位整数")


def plant(config: AxisConfig):
    return control.tf([1], [config.mass, config.damping, config.stiffness])


def _settling_time(position, times, target, start):
    eligible = times >= start
    outside = np.flatnonzero(eligible & (np.abs(position - target) > 0.02 * abs(target)))
    if not np.any(eligible):
        return None
    index = int(outside[-1] + 1) if len(outside) else int(np.searchsorted(times, start))
    return None if index == len(times) else float(times[index] - start)


def _validate_axis(config, gains):
    for value in (*asdict(config).values(), *asdict(gains).values()):
        if isinstance(value, bool) or not isfinite(value):
            raise ValueError("参数必须为有限数值")
    if min(config.mass, config.stiffness, config.dt, config.duration, config.force_limit) <= 0:
        raise ValueError("质量、刚度、步长、时长和限幅须为正")
    if min(config.damping, config.pulse_start, config.pulse_duration, *asdict(gains).values()) < 0:
        raise ValueError("阻尼、扰动时间和 PID 增益须为非负")
    if config.target == 0 or not 1 <= config.duration / config.dt <= 100_000:
        raise ValueError("目标须非零，且仿真须包含 1 至 100000 步")


def _discrete_plant(c):
    a = np.array([[0, 1], [-c.stiffness / c.mass, -c.damping / c.mass]])
    b = np.array([[0], [1 / c.mass]])
    ad, bd, measurement, _, _ = cont2discrete((a, b, np.array([[1., 0]]), np.zeros((1, 1))), c.dt)
    return ad, bd[:, 0], measurement


def frequency_analysis(config=AxisConfig(), gains=Gains()):
    """Linearized sampled-data loop around the unsaturated, noise-free PID."""
    _validate_axis(config, gains)
    ad, bd, _ = _discrete_plant(config)
    if gains.ki:
        a = np.eye(3)
        a[:2, :2] = ad
        a[2, 0] = config.dt
        b = np.r_[bd, 0.]
        c = np.array([gains.kp + gains.ki * config.dt, gains.kd, gains.ki])
    else:
        a, b, c = ad, bd, np.array([gains.kp, gains.kd])
    loop = control.ss(a, b[:, None], c[None, :], [[0.]], config.dt)
    closed = control.ss(a - np.outer(b, c), b[:, None], c[None, :], [[0.]], config.dt)
    gm, pm, _, w_phase, w_gain, _ = control.stability_margins(loop)
    nyquist = np.pi / config.dt
    # The discrete margin search excludes z=-1. Check the Nyquist endpoint,
    # where a negative real response can put a closed-loop pole at -1.
    endpoint = float(np.real(loop(-1)))
    if endpoint < 0:
        endpoint_gm = -1 / endpoint
        if not np.isfinite(gm) or abs(np.log(endpoint_gm)) < abs(np.log(gm)):
            gm, w_phase = endpoint_gm, nyquist
    omega = np.geomspace(nyquist / 100_000, nyquist, 480)
    response = control.frequency_response(loop, omega)
    return {
        "config": asdict(config), "gains": asdict(gains), "omega_rad_s": omega.tolist(),
        "magnitude_db": (20 * np.log10(np.maximum(response.magnitude, 1e-30))).tolist(),
        "phase_deg": np.rad2deg(np.unwrap(response.phase)).tolist(),
        "closed_loop_poles": [[float(p.real), float(p.imag)] for p in control.poles(closed)],
        "gain_margin": float(gm) if np.isfinite(gm) else None,
        "gain_margin_db": float(20 * np.log10(gm)) if np.isfinite(gm) and gm > 0 else None,
        "phase_margin_deg": float(pm) if np.isfinite(pm) else None,
        "phase_cross_rad_s": float(w_phase) if np.isfinite(w_phase) else None,
        "gain_cross_rad_s": float(w_gain) if np.isfinite(w_gain) else None,
    }


def _lqg_gains(ad, bd, measurement, noise):
    q = np.diag([2200., 24.])
    r = np.array([[0.10]])
    input_column = bd[:, None]
    cost = solve_discrete_are(ad, input_column, q, r)
    feedback = np.linalg.solve(r + input_column.T @ cost @ input_column, input_column.T @ cost @ ad)[0]
    process_covariance = np.diag([2e-10, 8e-6])
    measurement_variance = max(noise.std_m**2, 1e-12)
    covariance = solve_discrete_are(ad.T, measurement.T, process_covariance, [[measurement_variance]])
    innovation_variance = (measurement @ covariance @ measurement.T)[0, 0] + measurement_variance
    correction = (covariance @ measurement.T)[:, 0] / innovation_variance
    return feedback, correction


def simulate(config: AxisConfig, gains: Gains = Gains(), *, noise: MeasurementNoise | None = None) -> dict:
    return _simulate(config, gains, noise, use_lqg=False)


def simulate_lqg(config: AxisConfig, noise: MeasurementNoise = MeasurementNoise()) -> dict:
    return _simulate(config, Gains(), noise, use_lqg=True)


def _simulate(c, gains, noise, *, use_lqg):
    _validate_axis(c, gains)
    ad, bd, measurement = _discrete_plant(c)
    times = np.arange(round(c.duration / c.dt) + 1) * c.dt
    position = np.zeros(len(times))
    forces = np.zeros(len(times) - 1)
    integrals = np.zeros(len(times) - 1)
    external = np.where((times[:-1] >= c.pulse_start) &
                        (times[:-1] < c.pulse_start + c.pulse_duration), c.pulse, 0)
    state = np.zeros(2)
    integral_force = 0.0
    errors = np.random.default_rng(noise.seed).normal(0, noise.std_m, len(times)) if noise else np.zeros(len(times))
    estimate = np.zeros(2)
    measured = np.zeros(len(times))
    if use_lqg:
        feedback, correction = _lqg_gains(ad, bd, measurement, noise)
    for i, disturbance in enumerate(external):
        measured[i] = state[0] + errors[i]
        if use_lqg:
            estimate += correction * (measured[i] - estimate[0])
            command = c.stiffness * c.target - feedback @ (estimate - [c.target, 0])
        else:
            error = c.target - measured[i]
            derivative = ((measured[i] - measured[i - 1]) / c.dt
                          if noise and noise.std_m and i else state[1])
            pd = gains.kp * error - gains.kd * derivative
            delta = gains.ki * error * c.dt
            proposed = pd + integral_force + delta
            if not ((proposed > c.force_limit and delta > 0) or
                    (proposed < -c.force_limit and delta < 0)):
                integral_force += delta
            integrals[i] = integral_force
            command = pd + integral_force
        forces[i] = np.clip(command, -c.force_limit, c.force_limit)
        if use_lqg:
            estimate = ad @ estimate + bd * forces[i]
        state = ad @ state + bd * (forces[i] + disturbance)
        position[i + 1] = state[0]

    relative = position / c.target - 1
    poles = plant(c).poles()
    result = {
        "config": asdict(c), "gains": asdict(gains),
        "plant_poles": [[float(p.real), float(p.imag)] for p in poles],
        "time_s": times.tolist(), "position_m": position.tolist(),
        "force_n": forces.tolist(), "external_n": external.tolist(),
        "integral_force_n": integrals.tolist(),
        "metrics": {
            "overshoot_pct": float(max(0, relative.max()) * 100),
            "settling_s": _settling_time(position, times, c.target, 0.0),
            "tail_mean_abs_error_m": float(np.abs(position[times >= times[-1] - 1] - c.target).mean()),
            "saturation_fraction": float(np.mean(np.abs(forces) >= c.force_limit)),
            "recovery_s": _settling_time(position, times, c.target, c.pulse_start + c.pulse_duration) if c.pulse else None,
        },
    }
    if noise:
        measured[-1] = position[-1] + errors[-1]
        force_rate = np.diff(forces) / c.dt
        result["noise"] = asdict(noise)
        result["measurement_m"] = measured.tolist()
        result["metrics"].update(
            tracking_rmse_m=float(np.sqrt(np.mean((position - c.target)**2))),
            force_rate_rms_n_s=float(np.sqrt(np.mean(force_rate**2))) if force_rate.size else 0.0,
            absolute_mechanical_work_j=float(np.sum(np.abs(forces * np.diff(position)))),
        )
    if use_lqg:
        result.pop("gains")
        result.pop("integral_force_n")
        result["lqg"] = {"feedback": feedback.tolist(), "kalman_correction": correction.tolist(),
                         "feedforward_n": c.stiffness * c.target}
    return result


def compare_noise(config=AxisConfig(), gains=Gains(kd=16), noise=MeasurementNoise()):
    """Repeat both controllers on the same mass and exactly the same noise realization."""
    return {"experiment": "axis-noise", "runs": [
        {"controller": "PID", **simulate(config, gains, noise=noise)},
        {"controller": "LQR + Kalman", **simulate_lqg(config, noise)},
    ]}


def compare(gains: Gains = Gains(), config: AxisConfig = AxisConfig(), prefix="baseline") -> list[dict]:
    scenarios = {"nominal": config, "heavy": replace(config, mass=2 * config.mass),
                 "pulse": replace(config, pulse=3.0)}
    return [
        {"experiment_id": f"{prefix}-{name}", "scenario": name, **simulate(case, gains)}
        for name, case in scenarios.items()
    ]
