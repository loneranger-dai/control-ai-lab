import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from .single_axis import compare


def write_result(path: Path, data: dict, *, record=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if record:
        from .telemetry import write_telemetry

        write_telemetry(data, path)


def main():
    parser = argparse.ArgumentParser(prog="control_lab")
    commands = parser.add_subparsers(dest="command", required=True)
    axis = commands.add_parser("axis")
    axis.add_argument("--scenario", choices=["compare", "frequency", "noise"], default="compare")
    axis.add_argument("--llm", action="store_true")
    axis.add_argument("--mass", type=float)
    axis.add_argument("--noise-std", type=float, default=0.003)
    axis.add_argument("--seed", type=int, default=42)
    axis.add_argument("--output", type=Path)
    panda = commands.add_parser("panda")
    panda.add_argument("--demo", choices=["load", "joints", "ik", "pick-place", "clearance", "cbf", "impedance",
                                         "whole-body", "dynamic-pick-place", "human-arm", "torque-control"],
                       default="pick-place")
    panda.add_argument("--output", type=Path)
    panda.add_argument("--viewer", action="store_true")
    panda.add_argument("--viewer-hold", action="store_true")
    panda.add_argument("--sphere", type=float, nargs=4, metavar=("X", "Y", "Z", "R"))
    panda.add_argument("--obstacle-start", type=float, nargs=3)
    panda.add_argument("--obstacle-end", type=float, nargs=3)
    panda.add_argument("--obstacle-speed", type=float)
    panda.add_argument("--obstacle-radius", type=float, default=0.035)
    panda.add_argument("--human-motion", choices=("sine", "sweep"), default="sine")
    panda.add_argument("--human-frequency", type=float, default=.285)
    panda.add_argument("--human-shoulder", type=float, nargs=3, default=(.845, .015, .475))
    panda.add_argument("--low-kp", type=float, default=140)
    panda.add_argument("--high-kp", type=float, default=520)
    panda.add_argument("--low-kd", type=float, default=25)
    panda.add_argument("--high-kd", type=float, default=48)
    panda.add_argument("--pulse-n", type=float, default=8)
    panda.add_argument("--pulse-start", type=float, default=0.5)
    panda.add_argument("--pulse-duration", type=float, default=0.2)
    panda.add_argument("--instruction")
    panda.add_argument("--llm", action="store_true")
    panda.add_argument("--plan", type=Path)
    panda.add_argument("--cancel-file", type=Path)
    panda.add_argument("--progress", type=Path)
    panda.add_argument("--realtime", action="store_true", help="以仿真时间发布无头进度")
    panda.add_argument("--perception", choices=["ground_truth", "rgbd_perception"])
    panda.add_argument("--escape", action="store_true", help="启用 V4 中继逃逸")
    panda.add_argument("--depth-noise", type=float, default=0.004)
    panda.add_argument("--perception-seed", type=int, default=0)
    cartpole = commands.add_parser("cartpole")
    cartpole.add_argument("--scenario", choices=("compare", "swingup", "disturbance"), default="compare")
    cartpole.add_argument("--output", type=Path)
    export = commands.add_parser("export")
    export.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.command == "cartpole":
        from .cartpole import experiment

        result = experiment(args.scenario)
        write_result(args.output or Path(f"artifacts/cartpole-{args.scenario}.json"), result, record=True)
        for run in result["runs"]:
            print(json.dumps({k: v for k, v in run.items() if k != "samples"}, ensure_ascii=False))
        return
    if args.command == "export":
        from .exporter import export_experiment

        try:
            result = json.loads(args.input.read_text(encoding="utf-8-sig"))
            print(export_experiment(result))
        except (OSError, ValueError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        return
    if args.command == "panda":
        from .panda.runner import demo
        from .panda.scene import Obstacle

        if bool(args.instruction) != args.llm or (args.llm and args.plan):
            parser.error("请使用 --instruction 和 --llm，或使用 --plan")

        progress_base = monotonic()
        last_time = 0.0

        def snapshot(data):
            nonlocal progress_base, last_time
            if args.realtime:
                rows = data.get("samples") or (data.get("runs") or [{}])[-1].get("samples")
                if rows:
                    current = rows[-1]["time_s"]
                    if current < last_time:
                        progress_base = monotonic() - current
                    sleep(max(0, progress_base + current - monotonic()))
                    last_time = current
            temporary = args.progress.with_suffix(".tmp")
            write_result(temporary, data)
            try:
                temporary.replace(args.progress)
            except PermissionError:
                # The UI may briefly have the previous snapshot open on Windows.
                pass

        progress = snapshot if args.progress else None
        cancelled = args.cancel_file.exists if args.cancel_file else None
        try:
            if args.demo == "torque-control":
                from .panda.torque_ctrl import torque_comparison

                if args.viewer or args.llm or args.plan:
                    parser.error("计算力矩实验使用无头 CLI")
                result = torque_comparison()
                write_result(args.output or Path("artifacts/panda-torque-control.json"), result, record=True)
                for run in result["runs"]:
                    print(json.dumps({k: v for k, v in run.items() if k != "samples"}, ensure_ascii=False))
                return
            if args.demo == "human-arm":
                from .panda.human_arm import ArmMotion, run_human_arm

                if args.viewer or args.llm or args.plan:
                    parser.error("拟人臂实验使用无头 CLI")
                result = run_human_arm(ArmMotion(mode=args.human_motion, frequency_hz=args.human_frequency,
                                                 shoulder_xyz=tuple(args.human_shoulder)))
                write_result(args.output or Path("artifacts/panda-human-arm.json"), result, record=True)
                print(json.dumps({k: v for k, v in result.items() if k != "samples"}, ensure_ascii=False))
                return
            if args.demo in ("cbf", "impedance", "whole-body", "dynamic-pick-place"):
                from .panda.advanced import ImpedanceSettings, run_cbf, run_impedance
                from .panda.scene import MovingObstacle

                if args.viewer or args.llm or args.plan or args.sphere:
                    parser.error("此演示使用无头 CLI 和各自实验参数")
                if args.demo != "impedance":
                    from .panda.carry import CarryObstacle, dynamic_pick_place

                    factory = CarryObstacle if args.demo == "dynamic-pick-place" else MovingObstacle
                    default = factory()
                    speed = default.speed if args.obstacle_speed is None else args.obstacle_speed
                    obstacle = factory(tuple(args.obstacle_start or default.start),
                                       tuple(args.obstacle_end or default.end), speed, args.obstacle_radius)
                    if args.demo == "dynamic-pick-place":
                        result = dynamic_pick_place(obstacle, visual=args.perception != "ground_truth",
                                                    noise_std=args.depth_noise, seed=args.perception_seed,
                                                    progress=progress, cancelled=cancelled)
                    elif args.demo == "whole-body":
                        from .panda.escape import EscapePlanner
                        from .panda.scene import build_scene
                        from .panda.whole_body import run_trial

                        method = "v3_rgbd" if args.perception == "rgbd_perception" else "v3_ground_truth"
                        scene = build_scene(obstacle)
                        result = run_trial(scene, method, noise_std=args.depth_noise,
                                           seed=args.perception_seed, progress=progress, cancelled=cancelled,
                                           escape=EscapePlanner(scene) if args.escape else None,
                                           record_diagnostics=True)
                    else:
                        result = run_cbf(obstacle, progress=progress, cancelled=cancelled)
                else:
                    settings = ImpedanceSettings(args.low_kp, args.high_kp, args.low_kd, args.high_kd,
                                                 args.pulse_n, args.pulse_start, args.pulse_duration)
                    result = run_impedance(settings, progress=progress, cancelled=cancelled)
                write_result(args.output or Path(f"artifacts/panda-{args.demo}.json"), result, record=True)
                summary = {key: value for key, value in result.items()
                           if key not in ("samples", "clearance_events", "runs")}
                if "runs" in result:
                    summary["runs"] = [{k: v for k, v in run.items() if k != "samples"} for run in result["runs"]]
                print(json.dumps(summary, ensure_ascii=False))
                return
            metadata = {}
            if args.llm or args.plan:
                from .llm_client import current_settings, model_metadata
                from .panda.task import plan_from_instruction, validate_plan

                if args.llm:
                    settings = current_settings()
                    plan, timing = plan_from_instruction(args.instruction, settings)
                    metadata = {"plan": plan, "model": model_metadata(settings), "timing": timing}
                else:
                    metadata = {"plan": validate_plan(json.loads(args.plan.read_text(encoding="utf-8")))}
            obstacle = Obstacle(tuple(args.sphere[:3]), args.sphere[3]) if args.sphere else None
            if (args.llm or args.plan) and obstacle is None:
                obstacle = Obstacle()
            result = demo("pick-place" if metadata else args.demo,
                          viewer=args.viewer, obstacle=obstacle, cancelled=cancelled,
                          progress=progress, hold_viewer=args.viewer_hold)
            result.update(metadata)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        if args.output:
            write_result(args.output, result, record=True)
        if result.get("scene_ok"):
            print(f"arm_joints={result['arm_joints']} finger_joints={result['finger_joints']} scene_ok")
        print(json.dumps({key: value for key, value in result.items() if key != "samples"}, ensure_ascii=False))
        return
    args.output = args.output or Path(f"artifacts/axis-{args.scenario}.json")
    if args.scenario != "compare":
        from .single_axis import AxisConfig, MeasurementNoise, compare_noise, frequency_analysis

        if args.llm:
            parser.error("--llm 仅用于 compare")
        mass = args.mass if args.mass is not None else (2.0 if args.scenario == "noise" else 1.0)
        config = AxisConfig(mass=mass)
        try:
            if args.scenario == "frequency":
                result = {"experiment": "axis-frequency", **frequency_analysis(config)}
                summary = {key: result[key] for key in ("closed_loop_poles", "gain_margin_db", "phase_margin_deg")}
            else:
                result = compare_noise(config, noise=MeasurementNoise(args.noise_std, args.seed))
                summary = {row["controller"]: row["metrics"] for row in result["runs"]}
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
        write_result(args.output, result, record=True)
        print(json.dumps(summary, ensure_ascii=False))
        print(args.output)
        return
    if args.llm:
        from .axis_llm import run_ai
        from .llm_client import OllamaError, current_settings

        try:
            result = run_ai(current_settings())
        except OllamaError as exc:
            parser.exit(1, f"{exc}\n")
    else:
        result = {"runs": compare()}
    write_result(args.output, result, record=True)
    print(json.dumps({row["experiment_id"]: row["metrics"] for row in result["runs"]}, ensure_ascii=False))
    print(args.output)


if __name__ == "__main__":
    main()
