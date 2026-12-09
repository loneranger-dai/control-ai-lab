import numpy as np
import pytest

from control_lab.panda.human_arm import ArmMotion, run_human_arm


@pytest.mark.parametrize("mode", ["sine", "sweep"])
def test_sphere_chain_velocities_match_kinematic_derivatives(mode):
    motion = ArmMotion(mode=mode)
    time = .65
    points, speed, radii, *_ = motion.kinematics(time)
    plus = motion.kinematics(time + 1e-6)[0]
    minus = motion.kinematics(time - 1e-6)[0]
    assert points.shape == speed.shape == (6, 3)
    assert np.min(radii) > 0
    np.testing.assert_allclose(speed, (plus - minus) / 2e-6, atol=1e-7)


def test_multi_obstacle_qp_activates_simultaneous_constraints_and_reaches_goal():
    result = run_human_arm()
    assert result["status"] == "completed"
    assert result["min_full_body_clearance_m"] > 0
    assert result["qp_max_active"] >= 2 and result["qp_max_rows"] < 90
    assert result["qp_failed"] == 0
    assert 0 < result["qp_median_ms"] <= result["qp_p95_ms"]
    assert result["samples"][0]["pairs"] == 90
