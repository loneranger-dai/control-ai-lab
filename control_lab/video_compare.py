"""Replay recorded MuJoCo trajectories into browser-friendly, headless GIFs."""
import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .panda.carry import CarryObstacle
from .panda.scene import MovingObstacle, build_scene

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
PANEL = (480, 270)
BACKGROUND = "#0d1725"
CARD = "#152236"
INK = "#f1f5fb"
MUTED = "#9caecc"
SAFE = "#64dfbd"
ALERT = "#ff8f89"


def _font(size, bold=False):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    try:
        return ImageFont.truetype(str(fonts / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)
    except OSError:
        return ImageFont.load_default(size=size)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _camera():
    view = mujoco.MjvCamera()
    view.lookat[:] = [.43, 0., .34]
    view.distance = 1.50
    view.azimuth = 132
    view.elevation = -25
    return view


def _playback_rows(result, times):
    rows = result["samples"]
    sample_times = [row["time_s"] for row in rows]
    indices = np.clip(np.searchsorted(sample_times, times, side="right") - 1, 0, len(rows)-1)
    minima = np.minimum.accumulate([row["clearance_m"] for row in rows])
    for when, index in zip(times, indices):
        ended = when >= result["time_s"] - 1e-6
        minimum = result["min_full_body_clearance_m"] if ended else minima[index]
        state = result["status"] if ended else rows[index].get("phase", "tracking")
        yield rows[index], state, minimum


def _replay(result, times):
    spec = result["parameters"]["obstacle"]
    factory = CarryObstacle if result["experiment"] == "panda-dynamic-pick-place" else MovingObstacle
    scene = build_scene(factory(**spec))
    view = _camera()
    frames, meta = [], []
    previous = None
    last = None
    with mujoco.Renderer(scene.model, height=PANEL[1], width=PANEL[0]) as renderer:
        for row, mode, clearance in _playback_rows(result, times):
            if row is not previous:
                scene.data.qpos[:] = row["qpos"]
                scene.data.mocap_pos[scene.obstacle_mocap] = row["obstacle_m"]
                mujoco.mj_forward(scene.model, scene.data)
                renderer.update_scene(scene.data, camera=view)
                last = Image.fromarray(renderer.render()).convert("RGB")
                previous = row
            frames.append(last)
            meta.append((mode, float(clearance), row))
    return frames, meta


def _title(draw, title, subtitle):
    draw.text((24, 11), title, fill=INK, font=_font(23, True))
    draw.text((24, 41), subtitle, fill=MUTED, font=_font(14))


def _chip(draw, xy, text, color):
    x, y = xy
    font = _font(14, True)
    width = int(draw.textlength(text, font=font)) + 22
    draw.rounded_rectangle((x, y, x + width, y + 25), radius=7, fill="#26384f")
    draw.text((x + 11, y + 3), text, fill=color, font=font)


def _result_text(status, result):
    if status == "collision":
        return f"CONTACT / {result['closest_link']}"
    if status == "completed":
        return "COMPLETE"
    return status.upper().replace("_", " ")


def _save(frames, destination, fps):
    frames[0].save(destination, save_all=True, append_images=frames[1:], loop=0,
                   duration=round(1000 / fps), optimize=True)


def split_gif(baseline, whole_body, destination, *, fps=14):
    duration = max(baseline["time_s"], whole_body["time_s"])
    times = np.minimum(np.arange(int(np.ceil(duration * fps)) + 1) / fps, duration)
    left, left_meta = _replay(baseline, times)
    right, right_meta = _replay(whole_body, times)
    result = []
    width = 2 * PANEL[0] + 62
    height = PANEL[1] + 148
    for i, t in enumerate(times):
        frame = Image.new("RGB", (width, height), BACKGROUND)
        draw = ImageDraw.Draw(frame)
        _title(draw, "Panda obstacle crossing",
               f"Paired trajectory | seed {baseline['seed']} | whole-arm geometry scoring")
        for index, (images, meta, run, label) in enumerate(
            ((left, left_meta, baseline, "V2   TCP-only CBF"),
             (right, right_meta, whole_body, "V3   Whole-body QP-CBF"))
        ):
            x = 24 + index * (PANEL[0] + 14)
            status, gap, _ = meta[i]
            draw.rounded_rectangle((x - 3, 69, x + PANEL[0] + 3, height - 22), radius=8, fill=CARD)
            draw.text((x + 8, 76), label, fill=INK, font=_font(16, True))
            frame.paste(images[i], (x, 106))
            color = ALERT if status == "collision" else SAFE
            draw.text((x + 8, height - 39), f"Min gap {gap * 1000:+6.1f} mm    {_result_text(status, run)}",
                      fill=color, font=_font(14, True))
        draw.text((24, height - 18), f"SIM TIME   {t:05.2f} s", fill=MUTED, font=_font(12))
        result.append(frame)
    _save(result, destination, fps)
    return destination


def carry_gif(run, destination, *, fps=14):
    duration = run["time_s"]
    times = np.minimum(np.arange(int(np.ceil(duration * fps / 1.7)) + 1) * 1.7 / fps, duration)
    replay, meta = _replay(run, times)
    result = []
    for i, t in enumerate(times):
        frame = Image.new("RGB", (528, 396), BACKGROUND)
        draw = ImageDraw.Draw(frame)
        _title(draw, "Carry and dodge", "RGB-D obstacle tracking | physical grasp | QP payload envelope")
        frame.paste(replay[i], (24, 69))
        status, gap, row = meta[i]
        color = ALERT if status == "collision" else SAFE
        _chip(draw, (24, 348), _result_text(status, run), color)
        carry_state = "PAYLOAD ENVELOPE ACTIVE" if row["payload_active"] else "ARM ENVELOPES"
        _chip(draw, (196, 348), carry_state, SAFE if row["payload_active"] else MUTED)
        draw.text((24, 375), f"SIM {t:05.2f}s    |    ARM MIN GAP {gap*1000:5.1f} mm",
                  fill=MUTED, font=_font(13))
        result.append(frame)
    _save(result, destination, fps)
    return destination


def human_arm_gif(run, destination, *, fps=16):
    from .panda.human_arm import ArmMotion, human_scene, place_human

    motion = ArmMotion(**run["parameters"])
    scene = human_scene(motion)
    samples = run["samples"]
    times = np.minimum(np.arange(int(np.ceil(run["time_s"] * fps)) + 1) / fps, run["time_s"])
    rows = np.clip(np.searchsorted([row["time_s"] for row in samples], times, side="right") - 1,
                   0, len(samples) - 1)
    minima = np.minimum.accumulate([row["clearance_m"] for row in samples])
    frames = []
    with mujoco.Renderer(scene.model, height=304, width=540) as renderer:
        camera = _camera()
        camera.lookat[:] = [.51, .03, .39]
        camera.azimuth, camera.elevation = 112, -29
        for index, when in zip(rows, times):
            row = samples[index]
            scene.data.qpos[:] = row["qpos"]
            place_human(scene, motion, row["time_s"])
            renderer.update_scene(scene.data, camera=camera)
            frame = Image.new("RGB", (588, 424), BACKGROUND)
            draw = ImageDraw.Draw(frame)
            _title(draw, "Panda vs. moving arm", "15 robot envelopes x 6 moving spheres | joint-velocity QP-CBF")
            frame.paste(Image.fromarray(renderer.render()), (24, 66))
            failed = run["status"] == "collision" and when >= run["time_s"] - 1e-8
            state = run["status"].upper() if when >= run["time_s"] - 1e-8 else "TRACKING"
            _chip(draw, (24, 379), state, ALERT if failed else SAFE)
            _chip(draw, (170, 379), f"MIN GAP {minima[index] * 1000:+5.1f} mm", SAFE)
            _chip(draw, (392, 379), f"ACTIVE {row.get('qp_active', 0)}", MUTED)
            frames.append(frame)
    _save(frames, destination, fps)
    return destination


def cartpole_gif(run, destination, *, fps=18):
    from .cartpole import make_model

    model, data = make_model()
    samples = run["samples"]
    duration = samples[-1]["time_s"]
    times = np.minimum(np.arange(int(np.ceil(duration * fps / 3)) + 1) * 3 / fps, duration)
    frames = []
    with mujoco.Renderer(model, height=252, width=540) as renderer:
        for when in times:
            index = max(0, np.searchsorted([s["time_s"] for s in samples], when, side="right") - 1)
            row = samples[index]
            data.qpos[:] = row["state"][:2]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="side")
            frame = Image.new("RGB", (588, 372), BACKGROUND)
            draw = ImageDraw.Draw(frame)
            _title(draw, "Cart-pole swing-up", "Energy shaping | automatic capture by discrete LQR")
            frame.paste(Image.fromarray(renderer.render()), (24, 67))
            _chip(draw, (24, 332), row["phase"].upper(), SAFE)
            _chip(draw, (150, 332), f"SIM {row['time_s']:05.2f} s", MUTED)
            _chip(draw, (325, 332), f"ANGLE {np.rad2deg(row['angle_rad']):+6.1f} deg", INK)
            frames.append(frame)
    _save(frames, destination, fps)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--carry", type=Path, default=ARTIFACTS / "panda-dynamic-pick-place.json")
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "demos")
    parser.add_argument("--human-arm", type=Path)
    parser.add_argument("--cartpole", type=Path)
    args = parser.parse_args()
    if args.cartpole:
        args.output.mkdir(parents=True, exist_ok=True)
        print(cartpole_gif(_read(args.cartpole)["runs"][0], args.output / "cartpole-swingup.gif"))
        return
    if args.human_arm:
        args.output.mkdir(parents=True, exist_ok=True)
        print(human_arm_gif(_read(args.human_arm), args.output / "panda-human-arm.gif"))
        return
    benchmark = ARTIFACTS / "v3-benchmark" / "round-2" / "runs.jsonl"
    paired = {}
    for line in benchmark.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["seed"] == args.seed and row["method"] in ("v2_tcp_cbf", "v3_ground_truth"):
            paired[row["method"]] = row
    if len(paired) != 2:
        parser.error("没有找到完整的 V2/V3 配对轨迹")
    args.output.mkdir(parents=True, exist_ok=True)
    print(split_gif(paired["v2_tcp_cbf"], paired["v3_ground_truth"],
                    args.output / f"panda-cbf-seed-{args.seed:02d}.gif"))
    carry = _read(args.carry)
    if not carry["target_completed"]:
        parser.error("动态搬运未完成，不能把失败记录作为成品")
    print(carry_gif(carry, args.output / "dynamic-pick-place.gif"))


if __name__ == "__main__":
    main()
