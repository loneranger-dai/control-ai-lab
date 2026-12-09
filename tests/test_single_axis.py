from dataclasses import replace

import pytest

from control_lab.single_axis import AxisConfig, Gains, compare, simulate


def test_comparison_meets_nominal_target_and_identifies_cases():
    nominal, heavy, pulse = compare()
    assert compare() == [nominal, heavy, pulse]
    assert nominal["metrics"]["tail_mean_abs_error_m"] <= 0.002
    assert nominal["metrics"]["settling_s"] is not None
    assert heavy["config"]["mass"] == 2
    assert pulse["external_n"].count(3.0) == 50
    assert pulse["position_m"] != nominal["position_m"]
    assert pulse["metrics"]["recovery_s"] is not None
    assert all(abs(force) <= 8 for row in (nominal, heavy, pulse) for force in row["force_n"])


def test_anti_windup_and_unreachable_settling():
    result = simulate(replace(AxisConfig(), target=10.0), Gains(100, 200, 0))
    assert set(result["force_n"]) == {8}
    assert set(result["integral_force_n"]) == {0}
    assert result["metrics"]["settling_s"] is None


@pytest.mark.parametrize("mass", [0, -1, float("nan"), float("inf")])
def test_rejects_invalid_mass(mass):
    with pytest.raises(ValueError):
        simulate(AxisConfig(mass=mass))
