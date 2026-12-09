import pytest

from control_lab import llm_client
from control_lab.panda.task import plan_from_instruction, preset_plan, validate_plan


@pytest.mark.parametrize("invalid", ["coordinate", "verb", "order", "object", "unsupported"])
def test_refuses_invalid_plan(invalid):
    plan = preset_plan()
    if invalid == "coordinate":
        plan["steps"][0]["target_xyz"] = [1, 2, 3]
    elif invalid == "verb":
        plan["steps"][0]["action"] = "launch"
    elif invalid == "order":
        plan["steps"].reverse()
    elif invalid == "object":
        plan["steps"][0]["object"] = "target_right"
    else:
        plan = {"task": "unsupported", "steps": []}
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_instruction_reuses_validated_plan(monkeypatch):
    monkeypatch.setattr(llm_client, "chat", lambda *a, **kw: (preset_plan(), {"tokens_per_s": 20}))
    plan, timing = plan_from_instruction("把桌上的方块移到右侧目标区", llm_client.Settings())
    assert plan == preset_plan()
    assert timing["tokens_per_s"] == 20
