import numpy as np
import pytest

from control_lab.panda.advanced import CBF_START, ImpedanceSettings, run_cbf, run_impedance
from control_lab.panda.clearance import MINIMUM, TOOL_RADIUS, cbf_velocity, moving_swept_clearance
from control_lab.panda.scene import MovingObstacle


def test_projection_includes_obstacle_velocity_and_preserves_tangent():
    radius = .035
    position = np.array([radius + TOOL_RADIUS + MINIMUM, 0., 0.])
    velocity = np.array([-0.1, .04, 0.])
    obstacle_velocity = np.array([0.05, 0., 0.])
    projected = cbf_velocity(position, velocity, np.zeros(3), obstacle_velocity, radius)
    np.testing.assert_allclose(projected, [.05, .04, 0.], atol=1e-12)


def test_sweep_checks_interior_even_across_reversal():
    ball = MovingObstacle((0., 0., 0.), (.04, 0., 0.), .4, .01)
    tcp = np.array([.04, .08, 0.])
    assert moving_swept_clearance(tcp, tcp, ball, .09, .11) == pytest.approx(.08 - .01 - TOOL_RADIUS)


def test_moving_obstacle_activates_cbf_and_reaches_goal_with_clearance():
    run = run_cbf()
    assert run["correction_count"] > 0, {k: v for k, v in run.items() if k != "samples"}
    assert run["min_accepted_clearance_m"] >= MINIMUM - 1e-6
    assert run["status"] == "completed", {k: v for k, v in run.items() if k != "samples"}
    assert run["goal_error_m"] < .010
    assert any(abs(s["tcp_m"][0] - CBF_START[0]) > .02 for s in run["samples"])


def test_cbf_respects_initial_hard_stop():
    run = run_cbf(MovingObstacle(CBF_START, (.78, .20, .42)))
    assert run["status"] == "paused"
    assert run["min_accepted_clearance_m"] is None
    assert run["samples"][0]["time_s"] == 0


def test_cartesian_impedance_is_compliant_and_returns():
    result = run_impedance(ImpedanceSettings())
    low, high = result["runs"]
    assert low["peak_yield_m"] > high["peak_yield_m"] > 0.004
    assert all(run["final_error_m"] < .002 for run in result["runs"])
    assert set(sample["push_n"] for sample in low["samples"]) == {0, 8}
