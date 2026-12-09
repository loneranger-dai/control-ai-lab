from urllib.error import URLError
from unittest.mock import Mock

import pytest

from control_lab import llm_client as llm

SCHEMA = {"type": "integer"}


@pytest.mark.parametrize("output", ["broken", "NaN", '"not a number"'])
def test_rejects_bad_model_output(monkeypatch, output):
    monkeypatch.setattr(llm, "ensure_service", lambda: None)
    monkeypatch.setattr(llm, "_request", lambda *a, **k: {"message": {"content": output}})
    with pytest.raises(llm.OllamaError, match="JSON"):
        llm.chat([], SCHEMA, llm.Settings())


def test_request_parameters_and_output(monkeypatch):
    monkeypatch.setattr(llm, "ensure_service", lambda: None)
    request = Mock(return_value={"message": {"content": "3"}, "eval_duration": 100000000, "eval_count": 5})
    monkeypatch.setattr(llm, "_request", request)
    assert llm.chat([], SCHEMA, llm.Settings())[1]["tokens_per_s"] == 50
    payload = request.call_args.args[1]
    assert (payload["model"], payload["options"]["num_ctx"], payload["stream"], payload["think"]) == (
        "qwen3:8b", 4096, False, False)


@pytest.mark.parametrize("error", [TimeoutError("timed out"), URLError("connection refused")])
def test_http_failure(monkeypatch, error):
    monkeypatch.setattr(llm, "build_opener", lambda *_: Mock(open=Mock(side_effect=error)))
    with pytest.raises(llm.OllamaError):
        llm._request("/api/version")
