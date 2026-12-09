import numpy as np

from control_lab.panda.torque_ctrl import TORQUE_LIMITS, arm_dynamics, model_with_mass_scale, OBSTACLE
from control_lab.panda.torque_ctrl import torque_comparison, torque_scene


def test_pure_motors_and_inertia_model():
    scene = torque_scene()
    plant = scene.model
    ids = scene.actuators
    assert np.all(plant.body_gravcomp == 0)
    np.testing.assert_array_equal(plant.actuator_ctrlrange[ids, 1], TORQUE_LIMITS)
    np.testing.assert_array_equal(plant.actuator_forcerange[ids, 0], -TORQUE_LIMITS)
    assert (plant.actuator_biasprm[ids] == 0).all()
    real, h = arm_dynamics(scene, scene.data.qpos.copy(), scene.data.qvel.copy())
    wrong = model_with_mass_scale(1.2, OBSTACLE)
    est, adjusted = arm_dynamics(wrong, scene.data.qpos, scene.data.qvel)
    assert np.linalg.eigvalsh(real).min() > 0 and np.linalg.eigvalsh(est).min() > 0
    np.testing.assert_allclose(adjusted, 1.2 * h, atol=1e-9)
    assert not np.allclose(real, est)


def test_mismatched_torque_control_stays_bounded_and_clear():
    runs = torque_comparison()["runs"]
    assert [row["mass_scale"] for row in runs] == [1., .8, 1.2]
    for row in runs:
        assert row["collision_free"] and row["status"] == "completed"
        assert np.all(np.asarray(row["peak_torques_nm"]) <= TORQUE_LIMITS + 1e-9)
        assert row["min_full_body_clearance_m"] > .02
        assert row["terminal_error_rad"] < .10
        assert row["cbf_corrections"] > 0 and row["qp_failures"] == 0
    assert runs[0]["terminal_error_rad"] < min(r["terminal_error_rad"] for r in runs[1:])
