"""Frozen-policy OOD testing and matched single-factor V4 ablations."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .benchmark import ARTIFACTS, scenario_for
from .scene import MovingObstacle, build_scene
from .whole_body import DEFAULT_POLICY, run_trial

OUTPUT = ARTIFACTS / "v4-benchmark"
FROZEN = ARTIFACTS / "v3-benchmark" / "round-2"
BASELINES = ("v2_tcp_cbf", "v3_ground_truth", "v3_rgbd")


@dataclass(frozen=True)
class OODCase:
    seed: int
    obstacle: MovingObstacle
    depth_noise_std_m: float
    angle_deg: float
    occlusions: tuple[tuple[float, float], ...]


def ood_case(seed):
    rng = np.random.default_rng(seed)
    speed = float(rng.uniform(.235, .37))
    height = rng.uniform(.397, .68)
    angle = float(rng.choice([-1, 1]) * rng.uniform(22, 71))
    cross = np.array([.51, rng.uniform(-.085, .085), height])
    heading = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.])
    start = cross + rng.uniform(.26, .38) * heading
    end = cross - rng.uniform(.17, .23) * heading
    # The camera outage schedule is generated once, independently of the feedback.
    begins = [rng.uniform(.64, 1.68)]
    if rng.integers(0, 2):
        begins.append(rng.uniform(2.05, 3.70))
    windows = tuple((float(t), float(t + rng.uniform(.15, .30))) for t in begins)
    return OODCase(seed, MovingObstacle(tuple(map(float, start)), tuple(map(float, end)), speed),
                   float(rng.uniform(.003, .010)), angle, windows)


def validate_frozen():
    known = json.loads((FROZEN / "summary.json").read_text(encoding="utf-8"))["policy"]
    if known != asdict(DEFAULT_POLICY):
        raise ValueError("V3 默认参数偏离已验收的冻结参数")
    return known


def _group(rows):
    n = len(rows)
    clearance = 1000 * np.array([r["min_full_body_clearance_m"] for r in rows])
    errors = [r["position_rmse_mm"] for r in rows if r["position_rmse_mm"] is not None]
    return {"n": n, "completed": sum(r["task_completed"] for r in rows),
            "collision_free": sum(r["collision_free"] for r in rows),
            "deadlocks": sum(r["deadlock"] for r in rows),
            "clearance_min_mm": float(np.min(clearance)), "clearance_p05_mm": float(np.quantile(clearance, .05)),
            "clearance_median_mm": float(np.median(clearance)),
            "mean_sim_s": float(np.mean([r["time_s"] for r in rows])),
            "position_rmse_mm": float(np.mean(errors)) if errors else None,
            "dropped_frames": sum(r.get("rgbd_dropped_frames") or 0 for r in rows)}


def _write_summary(folder, rows, scenarios, policy):
    (folder / "scenarios.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    groups = {name: _group([r for r in rows if r["configuration"] == name])
              for name in dict.fromkeys(r["configuration"] for r in rows)}
    (folder / "summary.json").write_text(json.dumps({"policy": policy, "groups": groups}, indent=2),
                                         encoding="utf-8")
    fields = ("seed", "configuration", "status", "task_completed", "collision_free", "deadlock",
              "min_full_body_clearance_m", "closest_link", "goal_error_m", "time_s",
              "position_rmse_mm", "velocity_rmse_m_s", "rgbd_frames", "rgbd_dropped_frames")
    with (folder / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(groups, indent=2))
    return groups


def _record(stream, rows, row, seed, label):
    saved = {"seed": seed, "configuration": label, **row}
    stream.write(json.dumps(saved, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    rows.append(saved)
    print(f"{seed}/{label}: {row['status']}, "
          f"{1000 * row['min_full_body_clearance_m']:.1f} mm", flush=True)


def blind(folder=OUTPUT / "ood"):
    policy = validate_frozen()
    folder.mkdir(parents=True, exist_ok=False)
    cases = [ood_case(seed) for seed in range(100, 130)]
    rows = []
    with (folder / "runs.jsonl").open("w", encoding="utf-8") as log:
        for case in cases:
            for name in BASELINES:
                row = run_trial(build_scene(case.obstacle), name, seed=case.seed, noise_std=case.depth_noise_std_m,
                                occlusions=case.occlusions)
                _record(log, rows, row, case.seed, name)
    return _write_summary(folder, rows, [asdict(case) for case in cases], policy)


def ablate(folder=OUTPUT / "single-factor"):
    policy = validate_frozen()
    folder.mkdir(parents=True, exist_ok=False)
    full = {row["seed"]: row for row in (
        json.loads(line) for line in (FROZEN / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    ) if row["method"] == "v3_rgbd"}
    cases = [scenario_for(seed) for seed in range(30)]
    rows = []
    with (folder / "runs.jsonl").open("w", encoding="utf-8") as log:
        for case in cases:
            reference = full[case.seed]
            if reference["scenario"] != json.loads(json.dumps(asdict(case))):
                raise ValueError("冻结基线的场景参数不一致")
            _record(log, rows, reference, case.seed, "full_frozen")
            for label, change, margin in (
                ("without_palm_wings", {"palm_wings": False}, True),
                ("without_tangent", {"tangent_speed": 0.}, True),
                ("without_visual_margin", {}, False),
            ):
                row = run_trial(build_scene(case.obstacle), "v3_rgbd",
                                seed=case.seed, noise_std=case.depth_noise_std_m,
                                policy=replace(DEFAULT_POLICY, **change), visual_margin=margin)
                _record(log, rows, row, case.seed, label)
    return _write_summary(folder, rows, [asdict(case) for case in cases], policy)


def escape_regression(folder=OUTPUT / "escape"):
    from .escape import EscapePlanner

    policy = validate_frozen()
    folder.mkdir(parents=True, exist_ok=False)
    cases = [scenario_for(seed) for seed in (7, 21, 23, 28)]
    rows = []
    with (folder / "runs.jsonl").open("w", encoding="utf-8") as log:
        for case in cases:
            for method in ("v3_ground_truth", "v3_rgbd"):
                scene = build_scene(case.obstacle)
                row = run_trial(scene, method, noise_std=case.depth_noise_std_m, seed=case.seed,
                                escape=EscapePlanner(scene))
                _record(log, rows, row, case.seed, method)
    return _write_summary(folder, rows, [asdict(case) for case in cases], policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("ood", "ablate", "escape"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name, function = {"ood": ("ood", blind), "ablate": ("single-factor", ablate),
                      "escape": ("escape", escape_regression)}[args.suite]
    function(args.output or OUTPUT / name)


if __name__ == "__main__":
    main()
