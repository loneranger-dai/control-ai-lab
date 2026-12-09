"""Paired evaluation of the frozen V4 escape planner on the existing OOD cases."""
import argparse
import hashlib
import json
from pathlib import Path

from .benchmark import ARTIFACTS
from .escape import EscapePlanner
from .scene import build_scene
from .validation_v4 import OUTPUT, _record, _write_summary, ood_case, validate_frozen
from .whole_body import run_trial

DESTINATION = ARTIFACTS / "v5-benchmark" / "ood-v4"


def run_ood(folder=DESTINATION):
    policy = validate_frozen()
    source = OUTPUT / "ood"
    cases = [ood_case(seed) for seed in range(100, 130)]
    from dataclasses import asdict

    encoded = [asdict(case) for case in cases]
    if json.loads(json.dumps(encoded)) != json.loads((source / "scenarios.json").read_text(encoding="utf-8")):
        raise ValueError("冻结的 OOD 工况不匹配")
    reference = {}
    for line in (source / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["method"].startswith("v3_"):
            reference[(row["seed"], row["method"])] = row
    if len(reference) != 60:
        raise ValueError("缺少冻结 V3 配对结果")
    folder.mkdir(parents=True, exist_ok=False)
    fingerprint = hashlib.sha256(Path(__file__).with_name("escape.py").read_bytes()).hexdigest()
    (folder / "protocol.json").write_text(json.dumps({
        "escape_source_sha256": fingerprint, "baseline": "artifacts/v4-benchmark/ood",
        "paired_seeds": list(range(100, 130)),
    }, indent=2), encoding="utf-8")
    rows, pairs = [], []
    with (folder / "runs.jsonl").open("w", encoding="utf-8") as log:
        for case in cases:
            for method in ("v3_ground_truth", "v3_rgbd"):
                prior = reference[(case.seed, method)]
                _record(log, rows, prior, case.seed, method)
                scene = build_scene(case.obstacle)
                trial = run_trial(scene, method, seed=case.seed, noise_std=case.depth_noise_std_m,
                                  occlusions=case.occlusions, escape=EscapePlanner(scene))
                label = method.replace("v3_", "v4_escape_")
                _record(log, rows, trial, case.seed, label)
                pairs.append({"seed": case.seed, "backend": method.split("_", 1)[1],
                              "v3_completed": prior["task_completed"], "v4_completed": trial["task_completed"],
                              "v3_collision_free": prior["collision_free"], "v4_collision_free": trial["collision_free"],
                              "min_clearance_delta_mm": 1000 * (trial["min_full_body_clearance_m"] -
                                                                prior["min_full_body_clearance_m"]),
                              "escape_events": len(trial["escape_events"])})
    (folder / "pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    return _write_summary(folder, rows, encoded, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    run_ood(parser.parse_args().output)


if __name__ == "__main__":
    main()
