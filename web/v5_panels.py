"""Headless-capable Streamlit views for the V5 control experiments."""
import json
from math import cos, sin
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from control_lab.cartpole import experiment
from control_lab.telemetry import FIELDS, diagnose_window, load_tracks

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
LABELS = {
    "state_error": "状态误差", "min_clearance_m": "最小几何净距 (m)",
    "jacobian_condition": "雅可比条件数", "manipulability": "可操作度",
    "qp_active": "QP 激活约束", "qp_slack": "QP 松弛", "qp_ms": "QP 耗时 (ms)",
    "force_n": "推力 (N)", "torque_peak_nm": "峰值关节力矩 (N·m)", "x_m": "位置 (m)",
    "angle_rad": "摆角 (rad)", "disturbance_nm": "外扰 (N·m)",
}


def _cartpole_frame(run, key):
    samples = run["samples"]
    index = st.slider("起摆帧", 0, len(samples) - 1, 0, key=key)
    row = samples[index]
    x, theta = row["state"][:2]
    tip = x + .56 * sin(theta), .235 + .56 * cos(theta)
    figure = go.Figure()
    figure.add_scatter(x=[-1.8, 1.8], y=[.12, .12], mode="lines", name="轨道")
    figure.add_scatter(x=[x, tip[0]], y=[.235, tip[1]], mode="lines+markers",
                       line={"width": 6, "color": "#da7823"}, name="摆杆")
    figure.add_shape(type="rect", x0=x - .11, x1=x + .11, y0=.13, y1=.23,
                     fillcolor="#347baf", line_color="#347baf")
    figure.update_xaxes(range=[-1.9, 1.9], title="位置 (m)")
    figure.update_yaxes(range=[-.40, .88], scaleanchor="x")
    figure.update_layout(height=310, showlegend=False,
                         title=f"t = {row['time_s']:.2f} s · {row['phase'].upper()}")
    st.plotly_chart(figure, key=f"{key}.plot")


def cartpole_panel():
    st.subheader("倒立摆 MPC 实验室")
    scenario = st.selectbox("实验工况", ("compare", "swingup", "disturbance"),
                            format_func={"compare": "LQR 对比 MPC", "swingup": "能量起摆与自动稳摆",
                                         "disturbance": "LQR 稳摆抗冲击"}.get, key="v5.cartpole.scenario")
    cache = st.session_state.setdefault("v5.cartpole.results", {})
    if st.button("运行倒立摆实验", key="v5.cartpole.run"):
        with st.spinner("正在积分 MuJoCo 模型"):
            cache[scenario] = experiment(scenario)
    result = cache.get(scenario)
    path = ARTIFACTS / f"cartpole-{scenario}.json"
    if result is None and path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
    if result is None:
        return
    if scenario == "swingup":
        first, second = st.columns(2)
        gif = ARTIFACTS / "demos" / "cartpole-swingup.gif"
        if gif.exists():
            first.image(str(gif), caption="MuJoCo 离屏起摆录像")
        with second:
            _cartpole_frame(result["runs"][0], "v5.swing.frame")
    data = []
    for run in result["runs"]:
        data.append({"控制器": run["controller"].upper(), "位置峰值 (m)": run["peak_x_m"],
                     "越界物理采样": run["rail_violations"], "力峰值 (N)": run["peak_force_n"],
                     "QP P95 (ms)": run["qp_p95_ms"]})
    st.dataframe(data, hide_index=True)
    fields = (("x_m", "车辆位置 (m)"), ("angle_rad", "摆角 (rad)"),
              ("force_n", "推力 (N)"), ("qp_ms", "优化耗时 (ms)"))
    columns = [*st.columns(2), *st.columns(2)]
    for col, (field, label) in zip(columns, fields):
        figure = go.Figure()
        for run in result["runs"]:
            rows = [row for row in run["samples"] if field in row]
            if rows:
                figure.add_scatter(x=[row["time_s"] for row in rows],
                                   y=[row[field] for row in rows], name=run["controller"].upper())
        if field == "x_m":
            rail = result["runs"][0]["config"]["rail_m"]
            for sign in (-1, 1):
                figure.add_hline(y=sign * rail, line_dash="dash", line_color="#ca3d53")
        if figure.data:
            figure.update_layout(xaxis_title="时间 (s)", yaxis_title=label, height=280)
            col.plotly_chart(figure, key=f"v5.cartpole.{field}")


def _artifact_choices():
    names = ("cartpole-*.json", "axis-*.json", "panda-*.json")
    telemetry = list((ARTIFACTS / "telemetry").glob("*.jsonl"))
    raw = [path for pattern in names for path in ARTIFACTS.glob(pattern)]
    return sorted(telemetry) + sorted(raw)


def blackbox_panel():
    st.subheader("黑匣子复盘与 AI 助教")
    files = _artifact_choices()
    if not files:
        st.info("运行一个 CLI 实验以生成轨迹。")
        return
    chosen = st.selectbox("轨迹文件", files, format_func=lambda item: item.relative_to(ARTIFACTS).as_posix(),
                          key="v5.blackbox.file")
    try:
        groups = load_tracks(chosen)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        st.warning(f"当前文件无法读取为轨迹。{exc}")
        return
    if not groups:
        st.info("当前文件没有逐帧遥测。")
        return
    name = st.selectbox("实验分组", tuple(groups), key="v5.blackbox.track")
    frames = groups[name]
    idx = st.slider("时间轴采样帧", 0, len(frames) - 1, 0,
                    key=f"v5.blackbox.frame.{chosen.name}.{name}") if len(frames) > 1 else 0
    selected = frames[idx]
    st.caption(f"t = {selected['time_s']:.3f} s · {selected.get('phase') or name}")
    columns = st.columns([1, 1])
    columns[0].dataframe([{"控制量": LABELS[key], "测量值": "—" if selected.get(key) is None else f"{selected[key]:.6g}"}
                          for key in FIELDS], hide_index=True)
    with columns[1]:
        st.json({key: selected.get(key) for key in ("state", "torque_nm", "rail_limit_m", "force_limit_n")})
        field = st.selectbox("时间曲线", [key for key in FIELDS if any(f.get(key) is not None for f in frames)] or ["state_error"],
                             format_func=LABELS.get, key="v5.blackbox.metric")
        curve = go.Figure(go.Scatter(x=[f["time_s"] for f in frames], y=[f.get(field) for f in frames], mode="lines"))
        curve.add_vline(x=selected["time_s"], line_dash="dash")
        curve.update_layout(xaxis_title="时间 (s)", yaxis_title=LABELS[field], height=285)
        st.plotly_chart(curve, key="v5.blackbox.trace")

    signature = str(chosen), name, idx
    if st.button("用本地 qwen3:8b 诊断当前时间窗口", key="v5.blackbox.ai"):
        with st.spinner("正在读取 ±0.2 s 的测量摘要"):
            st.session_state.v5_diagnosis = signature, diagnose_window(frames, idx)
    stored = st.session_state.get("v5_diagnosis")
    help_result = stored[1] if stored and stored[0] == signature else diagnose_window(frames, idx, use_ai=False)
    st.caption("本地 qwen3:8b 选取诊断重点" if help_result["mode"] == "qwen3:8b" else "确定性规则诊断")
    for item in help_result["diagnoses"]:
        st.write(item["text"])
