import json

import numpy as np
import pytest

from control_lab.panda.benchmark import scenario_for
from control_lab.panda.carry import CarryObstacle, dynamic_pick_place
from control_lab.panda.escape import EscapePlanner
from control_lab.panda.perception import RGBDPerception
from control_lab.panda.runner import TASK_STEPS
from control_lab.panda.scene import MovingObstacle, build_scene
from control_lab.panda import validation_v4
from control_lab.panda.whole_body import run_trial


def test_ood_reproducible_nonoverlapping_and_frozen(tmp_path, monkeypatch):
    cases = [validation_v4.ood_case(i) for i in range(100, 130)]
    assert cases == [validation_v4.ood_case(i) for i in range(100, 130)]
    assert len({c.obstacle.start for c in cases}) == 30
    assert min(c.obstacle.speed for c in cases) > max(scenario_for(i).obstacle.speed for i in range(30))
    assert max(abs(c.angle_deg) for c in cases) > 60
    for case in cases:
        assert len(case.occlusions) in (1, 2)
        assert all(.15 <= end - begin <= .30 for begin, end in case.occlusions)
    # Use the recorded policy independently of any locally generated benchmark.
    frozen = {"standoff_m": .032, "alpha": 4., "slip_weight": 650.,
              "tangent_speed": .12, "vision_extra_m": .012, "upward_bias": -.50,
              "palm_wings": True}
    summary = tmp_path / "summary.json"
    monkeypatch.setattr(validation_v4, "FROZEN", tmp_path)
    summary.write_text(json.dumps({"policy": frozen}), encoding="utf-8")
    assert validation_v4.validate_frozen() == frozen
    frozen["tangent_speed"] += .01
    summary.write_text(json.dumps({"policy": frozen}), encoding="utf-8")
    with pytest.raises(ValueError, match="冻结参数"):
        validation_v4.validate_frozen()


def test_visual_outage_counts_missing_frames_and_expiry():
    scene = build_scene(MovingObstacle())
    sensor = RGBDPerception(scene, radius=.035, occlusions=((.05, .35),))
    try:
        assert sensor.estimate(0.) is not None
        for index in range(1, 5):
            estimate = sensor.estimate(index * .05)
            assert estimate is not None
            assert estimate.age_s == pytest.approx(index * .05)
        assert sensor.estimate(.25) is None
        assert sensor.dropped_frames == 5
        assert sensor.detections == 1
    finally:
        sensor.close()


def test_v4_visual_rejoin_finishes_seed_21_at_same_horizon():
    case = scenario_for(21)
    scene = build_scene(case.obstacle)
    result = run_trial(scene, "v3_rgbd", seed=21, noise_std=case.depth_noise_std_m,
                       escape=EscapePlanner(scene), keep_samples=False)
    assert result["collision_free"] and result["task_completed"]
    assert result["time_s"] <= 8.0 and not result["deadlock"]
    assert any(event["kind"] == "rejoin" for event in result["escape_events"])


def test_actual_dynamic_carry_with_visual_feedback_and_payload_protection():
    result = dynamic_pick_place()
    assert result["target_completed"], result["reason"]
    assert result["events"] == list(TASK_STEPS)
    assert result["bilateral_grasp"] and result["collision_free"]
    assert result["min_payload_clearance_m"] > 0
    assert result["min_full_body_clearance_m"] > 0
    assert result["target_dwell_s"] >= .5
    assert result["max_grasp_slip_m"] < .023
    assert result["payload_protected_cycles"] > 100 and result["carrying_corrections"] > 0
    assert result["parameters"]["perception"] == "rgbd_perception"
    activation = result["parameters"]["obstacle"]["activation_s"]
    assert result["phase_times_s"]["move"] < activation < result["phase_times_s"]["release"]
    crossing = [sample for sample in result["samples"] if sample["phase"] == "move" and sample["payload_active"]]
    assert np.ptp([sample["obstacle_m"][0] for sample in crossing]) > .25


def test_ball_is_parked_until_the_move_phase_releases_it():
    obstacle = CarryObstacle(activation_s=3.)
    np.testing.assert_array_equal(obstacle.sample(2.)[0], obstacle.start)
    assert np.linalg.norm(obstacle.sample(3.1)[1]) == pytest.approx(obstacle.speed)


def test_v4_web_exposes_dynamic_carry_and_preserves_v3(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from control_lab import llm_client

    monkeypatch.setattr(llm_client, "version", lambda: "0.40.19")
    app = AppTest.from_file("web/app.py", default_timeout=20).run()
    assert not app.exception
    assert app.selectbox(key="v3.backend").options == ["ground_truth", "rgbd_perception"]
    assert app.selectbox(key="v4.backend").value == "rgbd_perception"
    assert app.button(key="v4.carry").label == "运行动态抓放"
