"""Aligned, deterministic control traces and a measured-evidence tutor."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import llm_client

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SCHEMA = "control-lab/telemetry-v1"
FIELDS = ("state_error", "min_clearance_m", "jacobian_condition", "manipulability",
          "qp_active", "qp_slack", "qp_ms", "force_n", "torque_peak_nm", "x_m",
          "angle_rad", "disturbance_nm")


def _number(value):
    if value is None:
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _frame(row, *, rail=None, force_limit=None):
    torques = row.get("torque_nm")
    normalized = {field: _number(row.get(field)) for field in FIELDS}
    normalized["min_clearance_m"] = _number(row.get("clearance_m", row.get("min_clearance_m")))
    normalized["state_error"] = _number(row.get("state_error", row.get("goal_error_m")))
    normalized["torque_peak_nm"] = max(map(abs, torques)) if torques else None
    return {"time_s": float(row["time_s"]), **normalized, "torque_nm": torques,
            "state": row.get("state", row.get("joint_position_rad", row.get("qpos", row.get("tcp_m")))),
            "phase": row.get("phase"), "rail_limit_m": rail, "force_limit_n": force_limit}


def _axis_samples(run):
    reference = run["config"]["target"]
    forces = run.get("force_n", [])
    for index, (time, position) in enumerate(zip(run["time_s"], run["position_m"])):
        yield {"time_s": time, "state": [position], "state_error": abs(reference - position),
               "x_m": position, "force_n": forces[index] if index < len(forces) else None}


def tracks(payload):
    """Accept current experiment JSON and older axis/Panda traces."""
    experiment = payload.get("experiment", "axis-compare")
    output = {}
    for number, run in enumerate(payload.get("runs") or [payload]):
        config = run.get("config", {})
        if run.get("samples"):
            source = run["samples"]
        elif "time_s" in run and "position_m" in run and "target" in config:
            source = _axis_samples(run)
        else:
            continue
        label = run.get("experiment_id") or run.get("controller") or run.get("group")
        if "mass_scale" in run:
            label = f"CTC mass {run['mass_scale']:.0%}"
        label = str(label or experiment)
        if label in output:
            label = f"{label} · {number+1}"
        output[label] = [_frame(row, rail=config.get("rail_m"),
                                 force_limit=config.get("force_n", config.get("force_limit"))) for row in source]
    return output


def write_telemetry(payload, source, directory=ARTIFACTS / "telemetry"):
    streams = tracks(payload)
    if not streams:
        return None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{Path(source).stem}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for label, samples in streams.items():
            for frame in samples:
                entry = {"schema": SCHEMA, "experiment": payload.get("experiment", "axis-compare"),
                         "track": label, **frame}
                handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    return path


def load_tracks(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        groups = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("schema") != SCHEMA:
                raise ValueError("无法识别的遥测版本")
            groups.setdefault(row["track"], []).append(row)
        return groups
    return tracks(json.loads(path.read_text(encoding="utf-8-sig")))


def window_summary(frames, index, radius=.2):
    center = frames[index]["time_s"]
    selected = [frame for frame in frames if abs(frame["time_s"] - center) <= radius + 1e-9]
    measured = {}
    for key in FIELDS:
        values = [frame[key] for frame in selected if frame.get(key) is not None]
        if values:
            measured[key] = {"first": round(values[0], 8), "last": round(values[-1], 8),
                             "min": round(min(values), 8), "max": round(max(values), 8)}
    return {"center_s": round(center, 8), "start_s": round(selected[0]["time_s"], 8),
            "end_s": round(selected[-1]["time_s"], 8), "samples": len(selected),
            "rail_limit_m": frames[index].get("rail_limit_m"),
            "force_limit_n": frames[index].get("force_limit_n"), "measured": measured}


def rule_diagnostics(summary):
    values = summary["measured"]
    rules = []
    if (gap := values.get("min_clearance_m")):
        conclusion = ("发生几何接触或穿透" if gap["min"] <= 0 else
                      "该窗口内几何净距始终为正")
        rules.append(("clearance", f"{conclusion}。最低 {1000 * gap['min']:.2f} mm。"))
    if (cart := values.get("x_m")) and summary["rail_limit_m"] is not None:
        limit = summary["rail_limit_m"]
        peak = max(abs(cart["min"]), abs(cart["max"]))
        rules.append(("rail", f"车体最大偏移 {peak:.4f} m，轨道限值 ±{limit:g} m。"
                              + ("记录到越界。" if peak > limit else "窗口内保持在边界内。")))
    if (rows := values.get("qp_active")):
        rules.append(("active", f"最多 {int(rows['max'])} 条约束绑定。该数值表示优化解贴近约束边界。"))
    if (slack := values.get("qp_slack")) and slack["max"] > 0:
        rules.append(("slack", f"最大松弛量 {slack['max']:.5g}。正松弛代表部分安全不等式被软化。"))
    if (err := values.get("state_error")):
        direction = "下降" if err["last"] < err["first"] else "上升" if err["last"] > err["first"] else "持平"
        rules.append(("error", f"状态误差从 {err['first']:.5g} 到 {err['last']:.5g}，在窗口两端比较为{direction}。"))
    if (cond := values.get("jacobian_condition")):
        rules.append(("conditioning", f"雅可比最大条件数 {cond['max']:.3g}。较大条件数会放大相应方向的速度求逆误差。"))
    if (timing := values.get("qp_ms")):
        rules.append(("timing", f"QP 计算耗时峰值 {timing['max']:.3f} ms。该值仅对应数值求解计时。"))
    if (torque := values.get("torque_peak_nm")):
        rules.append(("torque", f"单关节力矩幅值峰值 {torque['max']:.3f} N·m。"))
    if (force := values.get("force_n")):
        peak = max(abs(force["min"]), abs(force["max"]))
        limit = summary["force_limit_n"]
        suffix = f"，记录的推力限值为 ±{limit:g} N" if limit is not None else ""
        rules.append(("force", f"推力幅值峰值 {peak:.3f} N{suffix}。"))
    return dict(rules)


def diagnose_window(frames, index, *, use_ai=True):
    summary = window_summary(frames, index)
    evidence = rule_diagnostics(summary)
    selected = list(evidence)[:4]
    mode = "rules"
    if use_ai and evidence:
        schema = {"type": "object", "required": ["focus"], "additionalProperties": False,
                  "properties": {"focus": {"type": "array", "minItems": 1, "maxItems": min(4, len(evidence)),
                                           "uniqueItems": True, "items": {"enum": list(evidence)}}}}
        messages = [
            {"role": "system", "content": "只从给定实测摘要与已核实解释选择诊断重点。"
                                          "只返回 focus ID，按教学重要性排序。不可生成新事实或猜测。"},
            {"role": "user", "content": json.dumps({"window": summary, "verified_explanations": evidence},
                                                  ensure_ascii=False, sort_keys=True)},
        ]
        try:
            if llm_client.version() == "0.40.19":
                answer, _ = llm_client.chat(messages, schema, llm_client.Settings("qwen3:8b"), max_tokens=160)
                selected = answer["focus"]
                mode = "qwen3:8b"
        except (llm_client.OllamaError, ValueError):
            pass
    return {"mode": mode, "window": summary,
            "diagnoses": [{"id": key, "text": evidence[key]} for key in selected]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--track", type=int, default=0)
    parser.add_argument("--llm", action="store_true")
    args = parser.parse_args()
    groups = list(load_tracks(args.input).values())
    if not 0 <= args.track < len(groups) or not 0 <= args.frame < len(groups[args.track]):
        parser.error("轨迹或帧索引无效")
    print(json.dumps(diagnose_window(groups[args.track], args.frame, use_ai=args.llm),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
