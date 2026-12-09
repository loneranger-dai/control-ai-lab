import mujoco
import numpy as np
import pytest

from control_lab.panda.advanced import CBF_START, _place_arm
from control_lab.panda.benchmark import scenario_for, summarize
from control_lab.panda.perception import RGBDPerception, SphereTracker, project_masked_points
from control_lab.panda.scene import ARM_ENVELOPES, MovingObstacle, build_scene
from control_lab.panda.whole_body import ContactMonitor, LinkSpheres, project_joint_velocity, run_trial


def test_qp_slack_preserves_hard_joint_limits():
    nominal = np.array([.3, 0.])
    matrix = np.array([[1., 1.], [-1., 0.]])
    rhs = np.array([.18, .1])
    low, high = np.array([-.08, -.2]), np.array([.05, .2])
    speed, slack, converged = project_joint_velocity(nominal, matrix, rhs, low, high, 650.)
    assert converged
    assert np.all(speed >= low - 1e-10) and np.all(speed <= high + 1e-10)
    assert np.all(matrix @ speed + slack >= rhs - 1e-6)
    assert slack[1] > 0  # Impossible inequality at the current joint limit.


def test_multiple_link_jacobians_match_finite_difference():
    scene = build_scene(MovingObstacle())
    _place_arm(scene, CBF_START, position_servo=True)
    spheres = LinkSpheres(scene)
    points, jacobians = spheres.kinematics(scene)
    assert {"wrist", "forearm_middle", "elbow", "tcp"}.issubset({name for name, *_ in ARM_ENVELOPES})
    assert len(points) >= 4
    scene.data.qpos[scene.qpos[2]] += 1e-6
    mujoco.mj_forward(scene.model, scene.data)
    moved, _ = spheres.kinematics(scene)
    np.testing.assert_allclose((moved - points) / 1e-6, jacobians[:, :, 2], atol=1e-6)


def test_full_body_monitor_detects_contact_away_from_tcp():
    obstacle = MovingObstacle((.51, .20, .54), (.74, .20, .54))
    scene = build_scene(obstacle)
    _place_arm(scene, CBF_START, position_servo=True)
    assert np.linalg.norm(scene.data.site_xpos[scene.tcp] - obstacle.start) > .10
    monitor = ContactMonitor(scene)
    assert monitor.sample(scene) <= 0
    assert monitor.collision and monitor.closest in ("link7", "hand")
    assert len(monitor.geoms) > 4


def test_pixel_to_world_axes_and_tracker_occlusion():
    image = np.zeros((3, 3, 3), dtype=np.uint8)
    image[1, 1] = [230, 40, 25]
    depth = np.full((3, 3), 2.)
    points = project_masked_points(image, depth, np.eye(3), np.array([1., 2., 3.]), 50.)
    np.testing.assert_allclose(points, [[1, 2, 1]])
    tracker = SphereTracker()
    assert tracker.update(0., None) is None
    for i in range(8):
        time = i * .05
        current = tracker.update(time, np.array([.11 * time, 0, 0]))
    assert current.velocity[0] == pytest.approx(.11, abs=.01)
    assert tracker.predict(.40).age_s > 0
    assert tracker.predict(.70) is None


def test_real_noisy_rgbd_closes_loop_and_records_estimation_error():
    case = scenario_for(15)
    trial = run_trial(build_scene(case.obstacle), "v3_rgbd", noise_std=case.depth_noise_std_m,
                      seed=case.seed, keep_samples=False)
    assert trial["rgbd_frames"] >= 20
    assert trial["rgbd_detections"] > 0
    assert trial["position_rmse_mm"] < 12
    assert trial["velocity_rmse_m_s"] < .16
    assert trial["task_completed"] and trial["collision_free"]
    assert trial["qp_failures"] == 0


def test_reproducible_and_paired_benchmark_helpers():
    cases = [scenario_for(i) for i in range(30)]
    assert cases == [scenario_for(i) for i in range(30)]
    assert len({c.obstacle.start for c in cases}) == 30
    assert all(case.depth_noise_std_m > 0 for case in cases)
    common = {"seed": 0, "min_full_body_clearance_m": .01, "time_s": 1., "wall_s": 1., "deadlock": False,
              "position_rmse_mm": None, "velocity_rmse_m_s": None}
    rows = [dict(common, method="v1_hard_stop", task_completed=False, collision_free=False, status="collision"),
            dict(common, method="v3_rgbd", task_completed=True, collision_free=True, status="completed", deadlock=True)]
    summary = summarize(rows)
    assert summary["methods"]["v3_rgbd"]["safe_completed"] == 1
    assert summary["paired_safe_completion_visual"]["v1_hard_stop"]["wins"] == 1
    assert summary["methods"]["v3_rgbd"]["deadlocks"] == 0


def test_v3_panel_keeps_the_v2_modes_and_exposes_visual_backend(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from control_lab import llm_client

    monkeypatch.setattr(llm_client, "version", lambda: "0.40.19")
    app = AppTest.from_file("web/app.py", default_timeout=20).run()
    assert not app.exception
    assert app.radio(key="panda.mode").options == ["静态硬停", "动态 CBF 绕障", "末端柔顺阻抗"]
    backend = app.selectbox(key="v3.backend")
    assert backend.options == ["ground_truth", "rgbd_perception"]
    backend.set_value("rgbd_perception").run()
    assert not app.exception
    noise = next(item for item in app.number_input if item.label == "深度噪声标准差 (mm)")
    assert not noise.proto.disabled and noise.value > 0
