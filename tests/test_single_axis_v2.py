import numpy as np
import pytest

from control_lab.single_axis import AxisConfig, Gains, MeasurementNoise, compare_noise, frequency_analysis


def test_sampled_pid_frequency_margins_and_stable_poles():
    result = frequency_analysis()
    assert len(result["closed_loop_poles"]) == 3
    assert all(np.hypot(*pole) < 1 for pole in result["closed_loop_poles"])
    assert 0 < result["phase_margin_deg"] < 180
    assert 1 < result["gain_margin"] < 1e4
    assert np.isfinite(result["magnitude_db"]).all()
    assert np.isfinite(result["phase_deg"]).all()
    assert 0 < result["gain_cross_rad_s"] < np.pi / AxisConfig().dt


def test_noisy_heavy_lqg_converges_with_smoother_effort_and_same_noise():
    config, noise = AxisConfig(mass=2), MeasurementNoise(0.003, 91)
    result = compare_noise(config, Gains(kd=22), noise)
    pid, lqg = result["runs"]
    np.testing.assert_allclose(np.asarray(pid["measurement_m"]) - pid["position_m"],
                               np.asarray(lqg["measurement_m"]) - lqg["position_m"], atol=1e-15)
    assert lqg["metrics"]["tail_mean_abs_error_m"] < 0.002
    assert lqg["metrics"]["settling_s"] is not None
    assert lqg["metrics"]["force_rate_rms_n_s"] < 0.35 * pid["metrics"]["force_rate_rms_n_s"]
    for run in pid, lqg:
        assert max(map(abs, run["force_n"])) <= 8
        assert run["metrics"]["tracking_rmse_m"] > 0
        assert run["metrics"]["absolute_mechanical_work_j"] > 0
    assert compare_noise(config, Gains(kd=22), noise) == result


@pytest.mark.parametrize("std", [-1, float("nan"), 0.2])
def test_reject_invalid_noise(std):
    with pytest.raises(ValueError, match="噪声"):
        MeasurementNoise(std)
