import numpy as np
import pytest

from control_lab.panda.clearance import MINIMUM, WARN, ClearanceGuard, Paused, segment_clearance, speed_scale
from control_lab.panda.runner import demo
from control_lab.panda.scene import BLOCKING_OBSTACLE, Obstacle, build_scene


def test_geometry_and_speed_thresholds():
    obstacle = Obstacle((0, 0, 0))
    assert segment_clearance(np.array([-1., 0, 0]), np.array([1., 0, 0]), obstacle) < 0
    assert speed_scale(MINIMUM) == 0
    assert speed_scale(WARN) == 1
    assert 0.2 < speed_scale(0.07) < 1


def test_initial_violation_is_latched():
    nominal = build_scene()
    guarded = build_scene(Obstacle(tuple(nominal.data.site_xpos[nominal.tcp])))
    guard = ClearanceGuard(guarded)
    snapshot = guarded.data.qpos.copy()
    with pytest.raises(Paused):
        guard.step(guarded.data.ctrl)
    assert guard.stopped and guarded.data.time == 0
    np.testing.assert_array_equal(guarded.data.qpos, snapshot)


def test_blocked_trajectory_stops_before_minimum_and_clear_path_completes():
    result = demo("clearance")
    assert result["status"] == "paused", result
    assert [event["state"] for event in result["clearance_events"]] == ["CLEAR", "SLOW", "STOP"]
    assert 0 < result["clearance_events"][1]["scale"] < 1
    assert result["rejected_clearance_m"] <= MINIMUM
    assert result["min_accepted_clearance_m"] >= MINIMUM - 1e-6
    assert demo("pick-place", obstacle=Obstacle())["status"] == "completed"


def test_rejected_next_state_keeps_integrator_state(monkeypatch):
    scene = build_scene(BLOCKING_OBSTACLE)
    guard = ClearanceGuard(scene)
    snapshot = scene.data.qpos.copy()
    monkeypatch.setattr("control_lab.panda.clearance.segment_clearance", lambda *args: 0.03)
    with pytest.raises(Paused):
        guard.step(scene.data.ctrl)
    assert scene.data.time == 0 and guard.rejected_clearance == 0.03
    np.testing.assert_array_equal(scene.data.qpos, snapshot)
