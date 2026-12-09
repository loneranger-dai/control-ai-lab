import pytest

from control_lab import axis_llm, llm_client
from control_lab.single_axis import compare, Gains


def test_ai_recomputes_metrics_and_references_result(monkeypatch):
    replies = iter([([{"kp": 50, "ki": 60, "kd": 5}], {}),
                    ({"experiment_id": "candidate-1-heavy", "focus": ["overshoot_pct"]}, {})])
    monkeypatch.setattr(llm_client, "chat", lambda *a, **k: next(replies))
    monkeypatch.setattr(llm_client, "model_metadata", lambda *a: {})
    result = axis_llm.run_ai(llm_client.Settings())
    assert result["runs"][4]["metrics"] == compare(Gains(50, 60, 5))[1]["metrics"]
    assert result["explanation"]["experiment_id"] == result["runs"][4]["experiment_id"]
    assert "超调" in result["explanation"]["comment"]


@pytest.mark.parametrize("kp", [1e10, float("nan"), float("inf")])
def test_bad_gain_never_reaches_simulator(monkeypatch, kp):
    monkeypatch.setattr(llm_client, "chat", lambda *a, **k: ([{"kp": kp, "ki": 1, "kd": 1}], {}))
    with pytest.raises(llm_client.OllamaError):
        axis_llm.run_ai(llm_client.Settings())
    assert len(compare()) == 3
