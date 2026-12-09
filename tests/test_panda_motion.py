import pytest

from control_lab.panda.motion import inverse_kinematics, validate_joints
from control_lab.panda.runner import TASK_STEPS, demo
from control_lab.panda.scene import build_scene


def test_load_and_joint_tracking():
    assert demo("load") == {"scene_ok": True, "arm_joints": 7, "finger_joints": 2}
    assert demo("joints")["max_joint_error_rad"] <= 0.05


def test_ik_and_rejection():
    scene = build_scene()
    assert demo("ik")["tcp_error_m"] <= 0.02
    with pytest.raises(ValueError, match="工作空间"):
        inverse_kinematics(scene, [2, 3, 4])
    with pytest.raises(ValueError, match="七关节"):
        validate_joints(scene, [100] * 7)


def test_pick_place_uses_contacts_and_stays_in_target():
    result = demo("pick-place")
    assert result["status"] == "completed", result
    assert result["bilateral_grasp"]
    assert result["cube_lift_m"] >= 0.05
    assert result["target_dwell_s"] >= 0.5
    assert result["events"] == list(TASK_STEPS)
