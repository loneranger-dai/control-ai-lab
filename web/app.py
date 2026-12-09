"""Local Streamlit interface for the slider and Panda experiments."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from math import cos, pi, sin
from pathlib import Path
from uuid import uuid4

import plotly.graph_objects as go
import streamlit as st

from control_lab import llm_client
from control_lab.axis_llm import LIMITS, run_ai
from control_lab.exporter import export_experiment
from control_lab.panda.advanced import ImpedanceSettings
from control_lab.panda.clearance import MINIMUM, WARN
from control_lab.panda.runner import demo
from control_lab.panda.scene import BLOCKING_OBSTACLE, MovingObstacle, Obstacle
from control_lab.panda.task import plan_from_instruction, preset_plan
from control_lab.single_axis import AxisConfig, Gains, MeasurementNoise, compare, compare_noise, frequency_analysis

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"nominal": "名义", "heavy": "重载", "pulse": "脉冲扰动"}
STATUSES = {"running": "运行中", "completed": "搬运完成", "paused": "保护暂停",
            "cancelled": "已取消", "grasp_failed": "搬运未达到验收指标", "error": "执行失败",
            "timed_out": "到达时限", "collision": "检测到连杆碰撞"}
PANDA_MODES = {"静态硬停": "panda-static", "动态 CBF 绕障": "panda-cbf", "末端柔顺阻抗": "panda-impedance"}


def status_text(result):
    if result["status"] == "completed":
        return {"panda-cbf": "末端已到达目标", "panda-wholebody": "末端已到达目标", "panda-impedance": "柔顺实验完成"}.get(
            result.get("experiment"), STATUSES["completed"])
    return STATUSES[result["status"]]


def read_report(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def show_panda_result(result, key_prefix="panda"):
    st.write(status_text(result))
    if result.get("reason"):
        st.caption(result["reason"])
    if result.get("experiment") == "panda-impedance":
        _impedance_charts(result)
        return
    cols = st.columns(3)
    carry = result.get("experiment") == "panda-dynamic-pick-place"
    whole_body = carry or result.get("experiment") == "panda-wholebody"
    if carry:
        fields = [("最小全身净距", "min_full_body_clearance_m", "m"),
                  ("最小载荷净距", "min_payload_clearance_m", "m"),
                  ("目标区停留", "target_dwell_s", "s")]
        st.caption("阶段 " + " → ".join(result.get("events", [])) if result.get("events") else result["phase"])
    elif whole_body:
        fields = [("QP 修正次数", "correction_count", ""), ("最小全身净距", "min_full_body_clearance_m", "m"),
                  ("目标误差", "goal_error_m", "m")]
    elif result.get("experiment") == "panda-cbf":
        fields = [("CBF 修正次数", "correction_count", ""), ("最小净距", "min_accepted_clearance_m", "m"),
                  ("目标误差", "goal_error_m", "m")]
    else:
        fields = [("方块抬升", "cube_lift_m", "m"), ("最小净距", "min_accepted_clearance_m", "m"),
                  ("目标区停留", "target_dwell_s", "s")]
    for col, (label, key, unit) in zip(cols, fields):
        value = result.get(key)
        col.metric(label, f"{value:.3f} {unit}" if value is not None else "—")
    if result.get("current_clearance_m") is not None and "speed_scale" in result:
        st.caption(f"当前净距 {result['current_clearance_m']:.3f} m · 推进比例 {result['speed_scale']:.0%}")
    if result.get("clearance_events"):
        st.dataframe(result["clearance_events"], hide_index=True)
    if result.get("samples"):
        _panda_path_charts(result["samples"], key_prefix=key_prefix, whole_body=whole_body)


def _panda_path_charts(rows, *, key_prefix, whole_body):
    trajectory = go.Figure()
    for name, field in (("TCP", "tcp_m"), ("方块", "cube_m"), ("球体真值（评分）", "obstacle_m"),
                        ("视觉估计", "obstacle_estimate_m")):
        points = [row[field] for row in rows if row.get(field) is not None]
        if points:
            x, y, z = zip(*points)
            trajectory.add_scatter3d(x=x, y=y, z=z, mode="lines", name=name)
    trajectory.update_layout(scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
                                       aspectmode="data"), height=390)
    st.plotly_chart(trajectory, width="stretch", key=f"{key_prefix}.trajectory")
    available = [row for row in rows if row.get("clearance_m") is not None]
    if available:
        gap = go.Figure(go.Scatter(x=[row["time_s"] for row in available],
                                   y=[row["clearance_m"] for row in available],
                                   name="实际净距", mode="lines"))
        if whole_body:
            gap.add_hline(y=0., line_dash="dash", line_color="#C33C54", annotation_text="几何接触")
        else:
            gap.add_hline(y=MINIMUM, line_dash="dash", line_color="#C33C54", annotation_text="硬停止")
            gap.add_hline(y=WARN, line_dash="dot", line_color="#BA7B12", annotation_text="预警")
        gap.update_layout(xaxis_title="时间 (s)", yaxis_title="全身净距 (m)" if whole_body else "净距 (m)", height=280)
        st.plotly_chart(gap, width="stretch", key=f"{key_prefix}.gap")


def _impedance_charts(result):
    displacement, force = go.Figure(), go.Figure()
    measurements = []
    for run in result.get("runs", []):
        label = "低刚度" if run["group"] == "low" else "高刚度"
        times = [row["time_s"] for row in run["samples"]]
        displacement.add_scatter(x=times, y=[row["displacement_m"] for row in run["samples"]],
                                 mode="lines", name=label)
        force.add_scatter(x=times, y=[row["push_n"] for row in run["samples"]],
                          mode="lines", line_shape="hv", name=label)
        if "peak_yield_m" in run:
            measurements.append({"刚度组": label, "峰值退让 (mm)": 1000 * run["peak_yield_m"],
                                 "最终误差 (mm)": 1000 * run["final_error_m"]})
    for figure, title, key in ((displacement, "TCP Y 偏移 (m)", "offset"), (force, "外力 (N)", "force")):
        figure.update_layout(xaxis_title="时间 (s)", yaxis_title=title, height=260)
        st.plotly_chart(figure, width="stretch", key=f"panda.impedance.{key}")
    if measurements:
        st.dataframe(measurements, hide_index=True)


def report_button(result, key):
    if st.button("导出实验报告", key=key):
        try:
            path = export_experiment(result)
            st.success(f"已保存 {path.relative_to(ROOT)}")
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"导出失败：{exc}")


def start_panda(plan, obstacle):
    folder = ROOT / "artifacts" / "web" / uuid4().hex
    folder.mkdir(parents=True)
    plan_path = folder / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return _spawn_panda(folder, ["--plan", str(plan_path), "--viewer", "--viewer-hold",
                                 "--sphere", *map(str, (*obstacle.center, obstacle.radius))])


def _spawn_panda(folder, arguments):
    folder.mkdir(parents=True, exist_ok=True)
    output, progress, cancel = (folder / name for name in ("result.json", "progress.json", "cancel"))
    command = [sys.executable, "-m", "control_lab", "panda", "--output", str(output),
               "--progress", str(progress), "--cancel-file", str(cancel), *arguments]
    with (folder / "worker.log").open("wb") as log:
        child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"},
                                 stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return child, output, progress, cancel


@st.fragment(run_every=0.4)
def watch_worker():
    job = st.session_state.get("panda_worker")
    if job is None:
        return
    child, output, progress, cancel = job
    if child.poll() is None:
        show_panda_result(read_report(progress) or {"status": "running"})
        if st.button("停止实验", key="panda.cancel", disabled=cancel.exists()):
            cancel.touch()
        return
    st.session_state.panda_result = read_report(output) or {"status": "error",
                                                           "reason": f"查看 {output.parent / 'worker.log'}"}
    del st.session_state.panda_worker
    st.rerun()


def axis_tab(settings):
    cols = st.columns(3)
    values = [col.number_input(name.upper(), min_value=0.0, max_value=float(maximum),
                               value=getattr(Gains(), name), step=1.0, key=f"axis.{name}")
              for col, (name, maximum) in zip(cols, LIMITS.items())]
    mass = st.number_input("名义质量 (kg)", 0.1, 5.0, 1.0, step=0.1)
    goal = st.text_input("调参目标", "缩短调节时间并控制超调", max_chars=400)
    config = AxisConfig(mass=mass)
    gains = Gains(*values)
    actions = st.columns(2)
    if actions[0].button("运行三工况", key="axis.run"):
        st.session_state.axis_result = {"runs": compare(gains, config)}
    if actions[1].button("AI 推荐并仿真", key="axis.ai"):
        try:
            with st.spinner("正在提交候选并仿真"):
                st.session_state.axis_result = run_ai(settings, goal, config, gains)
        except (llm_client.OllamaError, ValueError) as exc:
            st.error(f"{exc}。可继续使用手动参数。")
    _axis_v2(config, gains)
    result = st.session_state.get("axis_result")
    if not result:
        return
    if "explanation" in result:
        note = result["explanation"]
        st.write(f"{note['experiment_id']} · {note['comment']}")
    options = list(dict.fromkeys(row["experiment_id"].rsplit("-", 1)[0] for row in result["runs"]))
    experiment = st.selectbox("参数组", options)
    shown = [row for row in result["runs"] if row["experiment_id"].startswith(experiment + "-")]
    for field, unit in (("position_m", "位置 (m)"), ("force_n", "控制力 (N)")):
        fig = go.Figure()
        for row in shown:
            samples = row[field]
            fig.add_scatter(x=row["time_s"][:len(samples)], y=samples,
                            mode="lines", name=LABELS[row["scenario"]])
        fig.update_layout(xaxis_title="时间 (s)", yaxis_title=unit, height=300)
        st.plotly_chart(fig, width="stretch", key=f"axis.chart.{field}")
    st.dataframe([{"工况": LABELS[r["scenario"]], **r["metrics"]} for r in shown], hide_index=True)
    report_button(result, "axis.compare.export")


def _axis_v2(config, gains):
    with st.expander("频域 Bode 与闭环极点"):
        if st.button("计算频域响应", key="axis.frequency"):
            st.session_state.axis_frequency_result = {"experiment": "axis-frequency", **frequency_analysis(config, gains)}
        frequency = st.session_state.get("axis_frequency_result")
        if frequency:
            gain, phase = st.columns(2)
            for col, name, key, unit in (
                (gain, "增益裕度", "gain_margin_db", "dB"), (phase, "相位裕度", "phase_margin_deg", "°"),
            ):
                value = frequency[key]
                col.metric(name, f"{value:.2f} {unit}" if value is not None else "无有限交越值")
            for key, label in (("magnitude_db", "幅值 (dB)"), ("phase_deg", "相位 (°)")):
                plot = go.Figure(go.Scatter(x=frequency["omega_rad_s"], y=frequency[key], mode="lines"))
                plot.update_layout(xaxis_type="log", xaxis_title="角频率 (rad/s)", yaxis_title=label, height=250)
                st.plotly_chart(plot, width="stretch", key=f"axis.frequency.{key}")
            pole_plot = go.Figure()
            theta = [2 * pi * i / 180 for i in range(181)]
            pole_plot.add_scatter(x=[cos(x) for x in theta], y=[sin(x) for x in theta],
                                  mode="lines", name="单位圆", line=dict(dash="dash"))
            real, imag = zip(*frequency["closed_loop_poles"])
            pole_plot.add_scatter(x=real, y=imag, mode="markers", name="极点",
                                  marker=dict(symbol="x", size=11))
            pole_plot.update_layout(xaxis_title="Re(z)", yaxis_title="Im(z)", height=320)
            pole_plot.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(pole_plot, width="stretch", key="axis.poles")
            report_button(frequency, "axis.frequency.export")
    with st.expander("重载与噪声 · PID 对比 LQR+Kalman"):
        cols = st.columns(2)
        noise = cols[0].number_input("位移噪声标准差 (mm)", 0.0, 50.0, 3.0, step=0.5)
        seed = cols[1].number_input("随机种子", 0, 2**32 - 1, 42, step=1)
        st.caption(f"比较质量 {2 * config.mass:g} kg，两组使用同一位移噪声序列。")
        if st.button("对比两种控制器", key="axis.noise"):
            st.session_state.axis_noise_result = compare_noise(
                replace(config, mass=2 * config.mass), gains, MeasurementNoise(noise / 1000, int(seed)))
        result = st.session_state.get("axis_noise_result")
        if result:
            for field, unit in (("position_m", "位置 (m)"), ("force_n", "控制力 (N)")):
                fig = go.Figure()
                for row in result["runs"]:
                    series = row[field]
                    fig.add_scatter(x=row["time_s"][:len(series)], y=series, mode="lines", name=row["controller"])
                fig.update_layout(xaxis_title="时间 (s)", yaxis_title=unit, height=280)
                st.plotly_chart(fig, width="stretch", key=f"axis.noise.{field}")
            table = []
            for row in result["runs"]:
                metric = row["metrics"]
                table.append({"控制器": row["controller"], "跟踪 RMSE (mm)": 1000 * metric["tracking_rmse_m"],
                              "力变化率 RMS (N/s)": metric["force_rate_rms_n_s"],
                              "累计绝对机械功 (J)": metric["absolute_mechanical_work_j"]})
            st.dataframe(table, hide_index=True)
            report_button(result, "axis.noise.export")


def panda_tab(settings):
    busy = st.session_state.get("panda_worker") is not None
    mode = st.radio("实验模式", tuple(PANDA_MODES), horizontal=True, disabled=busy, key="panda.mode")
    experiment = PANDA_MODES[mode]
    if experiment != "panda-static":
        _panda_advanced(experiment, busy)
        return
    blocked = st.checkbox("将障碍球置于搬运路线", key="panda.blocked")
    default = BLOCKING_OBSTACLE if blocked else Obstacle()
    coordinates = [col.number_input(label, -2.0, 2.0, value=float(value), step=0.01,
                                    key=f"panda.{blocked}.{label}")
                   for col, label, value in zip(st.columns(3), ("X (m)", "Y (m)", "Z (m)"), default.center)]
    radius = st.number_input("球半径 (m)", 0.005, 0.20, default.radius, step=0.005, format="%.3f")
    obstacle = Obstacle(tuple(coordinates), radius)
    instruction = st.text_input("Panda 任务", "把桌上的方块移到右侧目标区", max_chars=400)
    planning = st.columns(2)
    if planning[0].button("选择搬运预设", key="panda.preset", disabled=busy):
        st.session_state.panda_plan = preset_plan()
    if planning[1].button("生成动作预览", key="panda.ai", disabled=busy):
        st.session_state.pop("panda_plan", None)
        try:
            st.session_state.panda_plan, _ = plan_from_instruction(instruction, settings)
        except (llm_client.OllamaError, ValueError) as exc:
            st.error(f"{exc}。可选择搬运预设。")
    plan = st.session_state.get("panda_plan")
    if plan:
        st.dataframe(plan["steps"], hide_index=True)
    viewer = st.checkbox("打开 MuJoCo 3D 视窗", key="panda.viewer", disabled=busy)
    if st.button("执行搬运", key="panda.run", disabled=busy or plan is None):
        try:
            if viewer:
                st.session_state.panda_worker = start_panda(plan, obstacle)
                st.rerun()
            else:
                st.session_state.panda_result = demo("pick-place", obstacle=obstacle)
        except (OSError, ValueError) as exc:
            st.session_state.panda_result = {"status": "error", "reason": str(exc)}
    if busy:
        watch_worker()
    else:
        _last_panda_result(experiment)


def _last_panda_result(experiment):
    result = st.session_state.get("panda_result")
    if result and result.get("experiment", experiment) == experiment:
        show_panda_result(result)
        if result.get("samples") or result.get("runs"):
            report_button(result, f"{experiment}.export")


def _panda_advanced(experiment, busy):
    if experiment == "panda-cbf":
        defaults = MovingObstacle()
        endpoints = []
        for label, coordinates in (("起点", defaults.start), ("终点", defaults.end)):
            endpoints.append([col.number_input(f"{label} {axis} (m)", -2., 2., value=value, step=0.01,
                                               disabled=busy, key=f"moving.{label}.{axis}")
                              for col, axis, value in zip(st.columns(3), "XYZ", coordinates)])
        cols = st.columns(2)
        speed = cols[0].number_input("往复速度 (m/s)", .001, .4, defaults.speed, step=.01, disabled=busy)
        radius = cols[1].number_input("移动球半径 (m)", .005, .20, defaults.radius, step=.005, disabled=busy)
        args = ["--demo", "cbf", "--obstacle-start", *map(str, endpoints[0]), "--obstacle-end",
                *map(str, endpoints[1]), "--obstacle-speed", str(speed), "--obstacle-radius", str(radius)]
    else:
        defaults = ImpedanceSettings()
        columns = st.columns(4)
        gains = [col.number_input(label, lo, hi, getattr(defaults, key), step=step, disabled=busy)
                 for col, (label, key, lo, hi, step) in zip(columns, (
                     ("低刚度 Kp (N/m)", "low_kp", 30., 799., 10.),
                     ("高刚度 Kp (N/m)", "high_kp", 31., 800., 10.),
                     ("低组 Kd (N·s/m)", "low_kd", 8., 90., 1.),
                     ("高组 Kd (N·s/m)", "high_kd", 8., 90., 1.),
                 ))]
        columns = st.columns(3)
        pulse = [columns[0].number_input("脉冲外力 (N)", .1, 12., defaults.pulse_n, step=.5, disabled=busy),
                 columns[1].number_input("起始时间 (s)", 0., 1., defaults.pulse_start_s, step=.05, disabled=busy),
                 columns[2].number_input("脉冲时长 (s)", .02, .5, defaults.pulse_duration_s, step=.02, disabled=busy)]
        flags = ("--low-kp", "--high-kp", "--low-kd", "--high-kd", "--pulse-n", "--pulse-start", "--pulse-duration")
        args = ["--demo", "impedance"]
        for flag, value in zip(flags, gains + pulse):
            args.extend([flag, str(value)])

    if st.button("运行实验", key="panda.advanced.run", disabled=busy):
        try:
            if experiment == "panda-cbf":
                MovingObstacle(tuple(endpoints[0]), tuple(endpoints[1]), speed, radius)
            else:
                ImpedanceSettings(*gains, *pulse)
            folder = ROOT / "artifacts" / "web" / uuid4().hex
            st.session_state.panda_worker = _spawn_panda(folder, [*args, "--realtime"])
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    if busy:
        watch_worker()
    else:
        _last_panda_result(experiment)


def panda_research_panel():
    with st.expander("V3 全身 QP-CBF 与 RGB-D 感知"):
        from control_lab.panda.benchmark import scenario_for
        from control_lab.panda.scene import build_scene
        from control_lab.panda.whole_body import run_trial

        cols = st.columns(3)
        backend = cols[0].selectbox("感知后端", ("ground_truth", "rgbd_perception"), key="v3.backend")
        seed = int(cols[1].number_input("对抗场景种子", 0, 29, 0, step=1, key="v3.seed"))
        case = scenario_for(seed)
        sigma = cols[2].number_input("深度噪声标准差 (mm)", 0., 30., round(case.depth_noise_std_m * 1000, 3),
                                    step=.25, key=f"v3.noise.{seed}",
                                    disabled=backend == "ground_truth")
        st.caption(f"速度 {case.obstacle.speed:.3f} m/s · 高度 {case.crossing_height_m:.3f} m · 入射角 {case.crossing_angle_deg:.1f}°")
        if st.button("运行 V3 场景", key="v3.run", disabled=st.session_state.get("panda_worker") is not None):
            method = "v3_ground_truth" if backend == "ground_truth" else "v3_rgbd"
            try:
                with st.spinner("正在运行无头仿真"):
                    st.session_state.v3_result = run_trial(build_scene(case.obstacle), method,
                                                           noise_std=sigma / 1000., seed=seed)
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(str(exc))
        result = st.session_state.get("v3_result")
        if result:
            show_panda_result(result, key_prefix="v3")
            if result["position_rmse_mm"] is not None:
                st.write(f"定位 RMSE {result['position_rmse_mm']:.2f} mm · 速度 RMSE {result['velocity_rmse_m_s']:.3f} m/s")
            report_button(result, "v3.export")
        benchmark_root = ROOT / "artifacts" / "v3-benchmark"
        for summary in sorted(benchmark_root.glob("round-*/summary.json"), reverse=True):
            data = read_report(summary)
            if data and len(data.get("seeds", [])) == 30:
                st.caption(f"30 种子消融 · {summary.parent.name}")
                st.dataframe([{"配置": method, "完成": f"{row['completed']}/{row['n']}",
                               "零碰撞": f"{row['collision_free']}/{row['n']}",
                               "死锁": row["deadlocks"], "净距 P05 (mm)": row["clearance_p05_mm"]}
                              for method, row in data["methods"].items()], hide_index=True)
                break


def panda_v4_panel():
    from control_lab.panda.carry import dynamic_pick_place

    with st.expander("V4 动态抓放与独立盲测"):
        cols = st.columns(2)
        backend = cols[0].selectbox("动态抓放感知", ("rgbd_perception", "ground_truth"), key="v4.backend")
        noise = cols[1].number_input("搬运深度噪声 (mm)", 0., 30., 4., step=.5,
                                    disabled=backend == "ground_truth", key="v4.noise")
        if st.button("运行动态抓放", key="v4.carry", disabled=st.session_state.get("panda_worker") is not None):
            try:
                with st.spinner("正在执行无头抓放"):
                    st.session_state.v4_carry = dynamic_pick_place(
                        visual=backend == "rgbd_perception", noise_std=noise / 1000.)
            except (RuntimeError, ValueError, OSError) as exc:
                st.error(str(exc))
        run = st.session_state.get("v4_carry")
        if run:
            show_panda_result(run, key_prefix="v4")
            st.caption(f"抓持最大滑移 {run['max_grasp_slip_m'] * 1000:.1f} mm · 携带期间 QP 修正 {run['carrying_corrections']} 次")
            report_button(run, "v4.export")
        benchmark = ROOT / "artifacts" / "v4-benchmark"
        for folder, title in (("ood", "独立盲测 · seed 100–129"), ("single-factor", "单因素消融 · seed 0–29"),
                              ("escape", "逃逸复验 · seed 7、21、23、28")):
            data = read_report(benchmark / folder / "summary.json")
            if data:
                st.markdown(f"**{title}**")
                st.dataframe([
                    {"配置": method, "完成": f"{row['completed']}/{row['n']}",
                     "零碰撞": f"{row['collision_free']}/{row['n']}",
                     "P05 (mm)": round(row["clearance_p05_mm"], 2), "死锁": row["deadlocks"]}
                    for method, row in data["groups"].items()
                ], hide_index=True)


def main():
    st.set_page_config(page_title="本地控制实验室", layout="wide")
    st.title("本地控制实验室")
    configured = llm_client.current_settings().model
    model = st.sidebar.selectbox("本地模型", llm_client.ALLOWED_MODELS,
                                 index=llm_client.ALLOWED_MODELS.index(configured), key="model")
    settings = llm_client.Settings(model)
    try:
        current = llm_client.version()
        st.sidebar.caption(f"Ollama {current} · {model}")
    except llm_client.OllamaError:
        st.sidebar.caption("Ollama 离线 · 手动控制与搬运预设仍可用")
    workspace = st.sidebar.radio("实验工作区", ("基础实验", "V5 高级实验"), key="lab.workspace")
    if workspace == "V5 高级实验":
        from web.v5_panels import blackbox_panel, cartpole_panel

        controls, replay = st.tabs(["倒立摆 MPC 实验室", "黑匣子复盘与 AI 助教"])
        with controls:
            cartpole_panel()
        with replay:
            blackbox_panel()
    else:
        axis, panda = st.tabs(["单轴滑台", "Panda 搬运"])
        with axis:
            axis_tab(settings)
        with panda:
            panda_tab(settings)
            panda_research_panel()
            panda_v4_panel()


if __name__ == "__main__":
    main()
