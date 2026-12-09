import numpy as np

from control_lab.cartpole import experiment, local_dynamics, make_model


def test_linearized_upright_is_unstable_and_lqr_is_schur_stable():
    model, _ = make_model()
    a, b, gain, _ = local_dynamics(model)
    assert max(abs(np.linalg.eigvals(a))) > 1.
    assert max(abs(np.linalg.eigvals(a - np.outer(b, gain)))) < 1.


def test_energy_swingup_captures_and_lqr_rejects_real_push():
    swing = experiment("swingup")["runs"][0]
    disturbed = experiment("disturbance")["runs"][0]
    assert swing["samples"][0]["angle_rad"] > 3
    assert swing["switch_times_s"] and swing["status"] == "completed"
    assert swing["samples"][-1]["phase"] == "lqr"
    assert swing["rail_violations"] == 0 and abs(swing["terminal_angle_rad"]) < .01
    assert max(s["disturbance_nm"] for s in disturbed["samples"]) > 0
    assert disturbed["status"] == "completed" and abs(disturbed["terminal_angle_rad"]) < .02


def test_hard_mpc_constraints_bound_nonlinear_plant_where_lqr_leaves_rail():
    lqr, mpc = experiment("compare")["runs"]
    rail = mpc["config"]["rail_m"]
    assert lqr["peak_x_m"] > rail and lqr["rail_violations"] > 0
    assert mpc["status"] == "completed"
    assert mpc["peak_x_m"] <= rail and mpc["rail_violations"] == 0
    assert mpc["peak_force_n"] <= mpc["config"]["force_n"]
    assert mpc["qp_failures"] == 0 and 0 < mpc["qp_median_ms"] <= mpc["qp_p95_ms"]
    for frame in mpc["samples"]:
        assert frame["predicted_peak_x_m"] <= rail - .014 + 1e-6
