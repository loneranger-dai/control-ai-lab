import json
from math import isfinite

from . import llm_client
from .single_axis import AxisConfig, Gains, compare

LIMITS = {"kp": 160, "ki": 180, "kd": 30}
METRIC_LABELS = {
    "overshoot_pct": ("超调", "%"),
    "settling_s": ("调节时间", " s"),
    "tail_mean_abs_error_m": ("末段平均绝对误差", " m"),
    "saturation_fraction": ("饱和时间占比", ""),
    "recovery_s": ("扰动恢复时间", " s"),
}
CANDIDATE_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": 3, "items": {
        "type": "object", "additionalProperties": False, "required": list(LIMITS),
        "properties": {name: {"type": "number", "minimum": 0, "maximum": limit}
                       for name, limit in LIMITS.items()},
    },
}


def run_ai(settings, goal="兼顾调节时间和超调", config=AxisConfig(), gains=Gains()):
    baseline = compare(gains, config)
    candidates, timings = llm_client.chat([
        {"role": "system", "content": "给单轴滑台推荐1到3组不同的PID候选。只输出符合给定结构的JSON。"},
        {"role": "user", "content": f"目标：{goal[:400]}。参考 PID={gains}，对象：{config}。"},
    ], CANDIDATE_SCHEMA, settings)
    if not 1 <= len(candidates) <= 3:
        raise llm_client.OllamaError("PID 候选数量越界")
    runs = list(baseline)
    for index, candidate in enumerate(candidates, 1):
        for name, limit in LIMITS.items():
            value = candidate[name]
            if isinstance(value, bool) or not isfinite(value) or not 0 <= value <= limit:
                raise llm_client.OllamaError(f"{name} 超出有效范围")
        runs.extend(compare(Gains(**candidate), config, prefix=f"candidate-{index}"))
    measured = {
        run["experiment_id"]: {k: round(v, 6) if v is not None else None
                               for k, v in run["metrics"].items()}
        for run in runs
    }
    schema = {"type": "object", "additionalProperties": False,
              "required": ["experiment_id", "focus"],
              "properties": {"experiment_id": {"enum": list(measured)},
                             "focus": {"type": "array", "minItems": 1, "maxItems": 3,
                                       "uniqueItems": True, "items": {"enum": list(METRIC_LABELS)}}}}
    explanation, interpretation_timing = llm_client.chat([
        {"role": "system", "content": "选择一个候选实验ID，挑出最值得与同工况基线比较的1到3项指标。跳过空值。"},
        {"role": "user", "content": json.dumps(measured, ensure_ascii=False)},
    ], schema, settings)
    if explanation["experiment_id"] not in measured:
        raise llm_client.OllamaError("解读引用了未知实验")
    chosen = next(run for run in runs if run["experiment_id"] == explanation["experiment_id"])
    reference = next(run for run in baseline if run["scenario"] == chosen["scenario"])
    observations = []
    for key in explanation["focus"]:
        name, unit = METRIC_LABELS[key]
        value, prior = chosen["metrics"][key], reference["metrics"][key]
        if value is None or prior is None:
            observations.append(f"{name}缺少可比较结果。")
            continue
        direction = "相同" if value == prior else ("更低" if value < prior else "更高")
        observations.append(f"{name}为 {value:.4g}{unit}，基线为 {prior:.4g}{unit}，{direction}。")
    explanation["comment"] = "".join(observations)
    return {"runs": runs, "candidates": candidates, "explanation": explanation,
            "model": llm_client.model_metadata(settings),
            "timings": {"candidates": timings, "explanation": interpretation_timing}}
