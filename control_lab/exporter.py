"""Build self-contained experiment reports without interactive plotting."""
import json
from datetime import datetime
from pathlib import Path
from threading import Lock

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

REPORTS = Path(__file__).resolve().parents[1] / "artifacts" / "reports"
RENDER_LOCK = Lock()


def _figure(directory, name, draw):
    figure = Figure(figsize=(8.5, 5.2), constrained_layout=True)
    FigureCanvasAgg(figure)
    draw(figure)
    filename = f"{name}.png"
    figure.savefig(directory / filename, dpi=130)
    return filename


def _plot_frequency(figure, result):
    magnitude, phase, poles = figure.subplots(1, 3)
    magnitude.semilogx(result["omega_rad_s"], result["magnitude_db"])
    magnitude.axhline(0, color="gray", linestyle="--")
    magnitude.set(xlabel="rad/s", ylabel="Magnitude (dB)", title="Open-loop magnitude")
    phase.semilogx(result["omega_rad_s"], result["phase_deg"])
    phase.axhline(-180, color="gray", linestyle="--")
    phase.set(xlabel="rad/s", ylabel="Phase (deg)", title="Open-loop phase")
    real, imag = np.transpose(result["closed_loop_poles"])
    angle = np.linspace(0, 2 * np.pi, 200)
    poles.plot(np.cos(angle), np.sin(angle), color="gray", linestyle="--")
    poles.scatter(real, imag, marker="x", color="tab:red")
    poles.set(xlabel="Re(z)", ylabel="Im(z)", title="Closed-loop poles", aspect="equal")


def _plot_axis(figure, result):
    position, force = figure.subplots(2, 1, sharex=True)
    for row in result["runs"]:
        label = row.get("controller", row.get("experiment_id", "axis"))
        position.plot(row["time_s"], row["position_m"], label=label)
        force.plot(row["time_s"][:len(row["force_n"])], row["force_n"], label=label)
    position.legend(fontsize=8, loc="best")
    position.set_ylabel("Position (m)")
    force.set(xlabel="Time (s)", ylabel="Force (N)")


def _plot_panda_path(figure, result):
    trace, gap = figure.subplots(2, 1)
    rows = result["samples"]
    tcp = np.asarray([row["tcp_m"] for row in rows])
    trace.plot(tcp[:, 0], tcp[:, 1], label="TCP")
    if "obstacle_m" in rows[0]:
        centers = np.asarray([row["obstacle_m"] for row in rows])
        trace.plot(centers[:, 0], centers[:, 1], label="Obstacle", linestyle="--")
    trace.set(xlabel="X (m)", ylabel="Y (m)", title="Top view")
    trace.set_aspect("equal", adjustable="datalim")
    trace.legend()
    measured = [(row["time_s"], row["clearance_m"]) for row in rows if row.get("clearance_m") is not None]
    if measured:
        whole_body = result["experiment"] in ("panda-wholebody", "panda-dynamic-pick-place")
        gap.plot(*zip(*measured), label="Full-body clearance" if whole_body else "TCP clearance")
        gap.axhline(0 if whole_body else 0.04, label="Contact" if whole_body else "Hard threshold",
                    color="tab:red", linestyle="--")
        gap.legend()
        gap.set(xlabel="Time (s)", ylabel="Net clearance (m)")
    else:
        gap.set_axis_off()


def _plot_impedance(figure, result):
    displacement, force = figure.subplots(2, 1, sharex=True)
    for run in result["runs"]:
        rows = run["samples"]
        times = [row["time_s"] for row in rows]
        displacement.plot(times, [row["displacement_m"] for row in rows],
                          label=f"Kp={run['kp_n_m']:g}, Kd={run['kd_n_s_m']:g}")
    force.step(times, [row["push_n"] for row in rows], where="post")
    displacement.legend()
    displacement.set_ylabel("TCP Y offset (m)")
    force.set(xlabel="Time (s)", ylabel="External push (N)")


def _plot_torque(figure, result):
    error, force, clearance = figure.subplots(3, 1, sharex=True)
    for run in result["runs"]:
        rows = run["samples"]
        times = [row["time_s"] for row in rows]
        label = f"Mass model {run['mass_scale']:.0%}"
        error.plot(times, [row["state_error"] for row in rows], label=label)
        force.plot(times, np.max(np.abs([row["torque_nm"] for row in rows]), axis=1))
        clearance.plot(times, [1000 * row["clearance_m"] for row in rows])
    error.set_ylabel("Joint tracking norm (rad)")
    error.legend()
    force.set_ylabel("Peak joint torque (N m)")
    clearance.axhline(0, color="red", linestyle="--")
    clearance.set(xlabel="Time (s)", ylabel="Min clearance (mm)")


def _plot_cartpole(figure, result):
    track, pole, force, timing = figure.subplots(4, 1, sharex=True)
    for run in result["runs"]:
        rows = run["samples"]
        t = [row["time_s"] for row in rows]
        track.plot(t, [row["x_m"] for row in rows], label=run["controller"].upper())
        pole.plot(t, np.rad2deg([row["angle_rad"] for row in rows]))
        force.plot(t, [row["force_n"] for row in rows])
        if "qp_ms" in rows[0]:
            timing.plot(t, [row["qp_ms"] for row in rows])
    limit = result["runs"][0]["config"]["rail_m"]
    for line in (-limit, limit):
        track.axhline(line, color="red", alpha=.6, linestyle="--")
    track.set_ylabel("Cart (m)")
    track.legend()
    pole.set_ylabel("Pole (deg)")
    force.set_ylabel("Force (N)")
    timing.set(xlabel="Time (s)", ylabel="QP (ms)")


def _panda_frames(result):
    import mujoco

    from .panda.scene import MovingObstacle, Obstacle, build_scene

    name = result["experiment"]
    settings = result["parameters"].get("obstacle")
    obstacle = None
    if settings:
        if name == "panda-dynamic-pick-place":
            from .panda.carry import CarryObstacle

            obstacle = CarryObstacle(**settings)
        else:
            obstacle = MovingObstacle(**settings) if name in ("panda-cbf", "panda-wholebody", "panda-torque-control") else Obstacle(**settings)
    impedance = name == "panda-impedance"
    if name == "panda-torque-control":
        from .panda.torque_ctrl import torque_scene

        scene = torque_scene(obstacle)
    else:
        scene = build_scene(obstacle, torque_mode=impedance)
    groups = [run["samples"] for run in result["runs"]] if "runs" in result else [result["samples"]]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.46, 0, 0.32]
    camera.distance = 1.43
    camera.azimuth = 139
    camera.elevation = -25
    frames = []
    with RENDER_LOCK, mujoco.Renderer(scene.model, height=360, width=640) as renderer:
        for rows in groups:
            indices = np.linspace(0, len(rows) - 1, min(12, len(rows)), dtype=int)
            for index in indices:
                row = rows[index]
                scene.data.qpos[:] = row["qpos"]
                if scene.obstacle_mocap is not None:
                    scene.data.mocap_pos[scene.obstacle_mocap] = row["obstacle_m"]
                mujoco.mj_forward(scene.model, scene.data)
                renderer.update_scene(scene.data, camera=camera)
                frames.append(renderer.render().copy())
    return frames


def _format(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.6g}"
    return json.dumps(value, ensure_ascii=False).replace("|", "\\|")


def _report_table(entries):
    rows = ["| 条目 | 值 |", "|---|---|"]
    for key, value in entries.items():
        rows.append(f"| {key} | {_format(value)} |")
    return rows


def _report_details(result):
    parameters = dict(result.get("parameters") or result.get("config") or {})
    if "gains" in result:
        parameters["PID"] = result["gains"]
    metrics = {}
    for key in ("status", "reason", "gain_margin_db", "phase_margin_deg", "closed_loop_poles",
                "correction_count", "max_correction_m_s", "goal_error_m", "min_accepted_clearance_m",
                "cube_lift_m", "target_dwell_s", "bilateral_grasp", "min_full_body_clearance_m",
                "collision_free", "closest_link", "position_rmse_mm", "velocity_rmse_m_s",
                "min_payload_clearance_m", "max_grasp_slip_m", "payload_protected_cycles"):
        if key in result:
            metrics[key] = result[key]
    for index, run in enumerate(result.get("runs", [])):
        label = run.get("controller", run.get("experiment_id", run.get("group", str(index + 1))))
        if "mass_scale" in run:
            label = f"质量模型 {run['mass_scale']:.0%}"
        for key in ("config", "noise", "gains", "lqg", "kp_n_m", "kd_n_s_m"):
            if key in run:
                parameters[f"{label} · {key}"] = run[key]
        for key, value in run.get("metrics", {}).items():
            metrics[f"{label} · {key}"] = value
        for key in ("peak_yield_m", "final_error_m", "joint_error_rmse_rad", "terminal_error_rad",
                    "peak_torques_nm", "collision_free", "min_full_body_clearance_m", "cbf_corrections",
                    "peak_x_m", "rail_violations", "terminal_angle_rad", "qp_median_ms", "qp_failures"):
            if key in run:
                metrics[f"{label} · {key}"] = run[key]
    return parameters, metrics


def export_experiment(result, root=REPORTS):
    """Export recorded curves and replayed MuJoCo states to a timestamped directory."""
    experiment = result.get("experiment", "axis-compare")
    if experiment == "axis-frequency":
        plot = _plot_frequency
    elif experiment.startswith("axis-") and result.get("runs"):
        plot = _plot_axis
    elif experiment == "panda-impedance" and result.get("runs"):
        plot = _plot_impedance
    elif experiment == "panda-torque-control" and result.get("runs"):
        plot = _plot_torque
    elif experiment.startswith("cartpole-") and result.get("runs"):
        plot = _plot_cartpole
    elif experiment in ("panda-static", "panda-cbf", "panda-wholebody", "panda-dynamic-pick-place") and result.get("samples"):
        plot = _plot_panda_path
    else:
        raise ValueError("该结果缺少可导出的曲线")
    directory = Path(root) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=False)
    chart = _figure(directory, "curves", lambda fig: plot(fig, result))
    (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False),
                                           encoding="utf-8")
    parameters, metrics = _report_details(result)
    lines = [f"# {experiment}", "", "## 参数", "", *_report_table(parameters),
             "", "## 指标", "", *_report_table(metrics),
             "", "## 曲线", "", f"![实验曲线]({chart})", "", "[原始结果](result.json)"]
    if experiment.startswith("panda-"):
        frames = _panda_frames(result)
        lines.extend(["", "## MuJoCo 离屏渲染", ""])
        try:
            import imageio.v2 as imageio
        except ImportError:
            for index, frame in enumerate(frames):
                filename = f"frame-{index:03d}.png"
                Image.fromarray(frame).save(directory / filename)
                lines.append(f"- [关键帧 {index + 1}]({filename})")
            if frames:
                lines.extend(["", "![首个关键帧](frame-000.png)"])
        else:
            imageio.mimsave(directory / "motion.gif", frames, duration=150, loop=0)
            lines.append("![实验动图](motion.gif)")
    report = directory / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
