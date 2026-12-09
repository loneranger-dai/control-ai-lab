"""Paired Monte Carlo experiments on deterministic, adversarial Panda crossings."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .scene import MovingObstacle, build_scene
from .whole_body import METHODS, QPPolicy, run_trial

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


@dataclass(frozen=True)
class Scenario:
    seed: int
    obstacle: MovingObstacle
    depth_noise_std_m: float
    crossing_height_m: float
    crossing_angle_deg: float


def scenario_for(seed):
    rng = np.random.default_rng(seed)
    speed = float(rng.uniform(.105, .23))
    height = float(rng.uniform(.402, .660))
    # Include near-frontal and oblique directions while keeping the initial pose outside the obstacle.
    angle = float(rng.uniform(-44., 44.))
    cross = np.array([.51, rng.uniform(-.070, .075), height])
    heading = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.])
    origin = cross + rng.uniform(.195, .275) * heading
    far = cross - rng.uniform(.155, .205) * heading
    noise = float(rng.uniform(.002, .008))
    return Scenario(seed, MovingObstacle(tuple(map(float, origin)), tuple(map(float, far)), speed),
                    noise, height, angle)


def _success(row):
    return row["task_completed"] and row["collision_free"]


def summarize(rows):
    groups = {}
    for method in METHODS:
        trials = [row for row in rows if row["method"] == method]
        if not trials:
            continue
        margins = np.array([r["min_full_body_clearance_m"] for r in trials]) * 1000.
        position = [r["position_rmse_mm"] for r in trials if r["position_rmse_mm"] is not None]
        velocity = [r["velocity_rmse_m_s"] for r in trials if r["velocity_rmse_m_s"] is not None]
        groups[method] = {
            "n": len(trials), "completed": sum(r["task_completed"] for r in trials),
            "collision_free": sum(r["collision_free"] for r in trials),
            "safe_completed": sum(_success(r) for r in trials),
            "deadlocks": sum(r["deadlock"] and r["status"] in ("timed_out", "paused") for r in trials),
            "clearance_min_mm": float(np.min(margins)), "clearance_p05_mm": float(np.quantile(margins, .05)),
            "clearance_median_mm": float(np.median(margins)),
            "time_mean_s": float(np.mean([r["time_s"] for r in trials])),
            "wall_mean_s": float(np.mean([r["wall_s"] for r in trials])),
            "position_rmse_mean_mm": float(np.mean(position)) if position else None,
            "velocity_rmse_mean_m_s": float(np.mean(velocity)) if velocity else None,
        }
    pairs = {}
    visual_by_seed = {r["seed"]: r for r in rows if r["method"] == "v3_rgbd"}
    for reference in ("v1_hard_stop", "v2_tcp_cbf"):
        matches = [(visual_by_seed[r["seed"]], r) for r in rows
                   if r["method"] == reference and r["seed"] in visual_by_seed]
        wins = sum(_success(v) and not _success(r) for v, r in matches)
        losses = sum(_success(r) and not _success(v) for v, r in matches)
        pairs[reference] = {"matches": len(matches), "wins": wins, "losses": losses,
                            "p_value_two_sided": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.}
    return {"methods": groups, "paired_safe_completion_visual": pairs}


CSV_FIELDS = (
    "seed", "method", "status", "task_completed", "collision_free", "deadlock", "min_full_body_clearance_m",
    "closest_link", "closest_time_s", "hard_stop_s", "goal_error_m", "time_s", "wall_s", "correction_count",
    "max_slack_m_s", "qp_failures", "max_actual_joint_speed_rad_s", "position_rmse_mm", "velocity_rmse_m_s",
    "rgbd_frames", "rgbd_detections", "crossing_height_m", "crossing_angle_deg", "obstacle_speed_m_s",
    "depth_noise_std_m", "reason",
)


def benchmark(directory, seeds=range(30), *, policy=QPPolicy(), baseline=None):
    cases = [scenario_for(seed) for seed in seeds]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    prior = {}
    if baseline:
        raw = (Path(baseline) / "runs.jsonl").read_text(encoding="utf-8")
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        prior = {(r["seed"], r["method"]): r for r in records if not r["method"].startswith("v3_")}
    (directory / "scenarios.json").write_text(json.dumps([asdict(c) for c in cases], indent=2), encoding="utf-8")
    rows = []
    with (directory / "runs.jsonl").open("w", encoding="utf-8") as log, (
        directory / "runs.csv"
    ).open("w", newline="", encoding="utf-8") as table:
        writer = csv.DictWriter(table, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            for method in METHODS:
                cached = prior.get((case.seed, method))
                if cached is not None:
                    if cached["scenario"] != json.loads(json.dumps(asdict(case))):
                        raise ValueError("缓存基线工况和当前种子不一致")
                    row = cached
                else:
                    trial = run_trial(build_scene(case.obstacle), method, noise_std=case.depth_noise_std_m,
                                      seed=case.seed, policy=policy)
                    row = {**trial, "seed": case.seed, "crossing_height_m": case.crossing_height_m,
                           "crossing_angle_deg": case.crossing_angle_deg, "scenario": asdict(case),
                           "obstacle_speed_m_s": case.obstacle.speed, "depth_noise_std_m": case.depth_noise_std_m}
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                log.flush()
                writer.writerow(row)
                table.flush()
            print(f"seed {case.seed}: " + " | ".join(
                f"{r['method']}={r['status']}/{1000*r['min_full_body_clearance_m']:.1f}mm" for r in rows[-4:]),
                flush=True)
    summary = {**summarize(rows), "policy": asdict(policy), "seeds": [c.seed for c in cases],
               "reused_baselines": str(baseline) if baseline else None}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def plot_history(directory):
    """Plot completed rounds and the final empirical distribution without a GUI."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directory = Path(directory)
    summaries = []
    for path in sorted(directory.glob("round-*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["seeds"] == list(range(30)):
            summaries.append((int(path.parent.name.split("-")[-1]), path.parent, data["methods"]))
    if not summaries:
        raise ValueError("缺少完整的 30 种子轮次")
    summaries.sort()
    display = dict(zip(METHODS, ("V1 hard stop", "V2 TCP CBF", "V3 QP truth", "V3 QP RGB-D")))
    figure = Figure(figsize=(9, 4.4), constrained_layout=True)
    FigureCanvasAgg(figure)
    axs = figure.subplots(1, 2)
    rounds = [r for r, _, _ in summaries]
    for axis, field, title in zip(axs, ("completed", "collision_free"),
                                 ("Task completion", "Full-body collision-free")):
        for method in METHODS:
            y = [100 * data[method][field] / data[method]["n"] for _, _, data in summaries]
            axis.plot(rounds, y, marker="o", label=display[method],
                      linestyle="--" if not method.startswith("v3") else "-")
        axis.set(title=title, xlabel="Tuning round", ylabel="Trials (%)", xticks=rounds, ylim=(-3, 105))
        axis.grid(alpha=.3)
    axs[1].legend(loc="lower right", fontsize=8)
    chart = directory / "iteration-history.png"
    figure.savefig(chart, dpi=150)

    closeness = Figure(figsize=(7.3, 4.5), constrained_layout=True)
    FigureCanvasAgg(closeness)
    axes = closeness.subplots()
    logs = [json.loads(line) for line in (summaries[-1][1] / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    for method in METHODS:
        values = np.sort([1000 * row["min_full_body_clearance_m"] for row in logs if row["method"] == method])
        axes.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=display[method])
    axes.axvline(0, color="gray", linestyle="--", label="Contact")
    axes.set(xlabel="Minimum signed clearance (mm)", ylabel="Empirical cumulative probability",
             title="Full-body clearance on 30 paired seeds")
    axes.legend(fontsize=8)
    axes.grid(alpha=.25)
    cdf = directory / "clearance-cdf.png"
    closeness.savefig(cdf, dpi=150)
    return chart, cdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30)))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--standoff", type=float, default=QPPolicy.standoff_m)
    parser.add_argument("--alpha", type=float, default=QPPolicy.alpha)
    parser.add_argument("--tangent", type=float, default=QPPolicy.tangent_speed)
    parser.add_argument("--vision-buffer", type=float, default=QPPolicy.vision_extra_m)
    parser.add_argument("--upward-bias", type=float, default=QPPolicy.upward_bias)
    parser.add_argument("--palm-wings", action="store_true")
    args = parser.parse_args()
    if args.round < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("轮次应为正值，种子编号须非负且互异")
    policy = QPPolicy(standoff_m=args.standoff, alpha=args.alpha, tangent_speed=args.tangent,
                      vision_extra_m=args.vision_buffer, upward_bias=args.upward_bias, palm_wings=args.palm_wings)
    path = ARTIFACTS / "v3-benchmark" / f"round-{args.round}"
    summary = benchmark(path, args.seeds, policy=policy, baseline=args.baseline)
    if args.seeds == list(range(30)):
        plot_history(path.parent)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
