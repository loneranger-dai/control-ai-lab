import json

from control_lab import llm_client, telemetry


def synthetic():
    return {"experiment": "panda-human-arm", "samples": [
        {"time_s": tick / 10, "clearance_m": .045 - .005 * tick,
         "state_error": .1 + .01 * tick, "qp_active": tick,
         "torque_nm": [2., -3. + tick / 10]}
        for tick in range(9)
    ]}


def test_schema_roundtrip_does_not_fabricate_missing_measurements(tmp_path):
    data = synthetic()
    out = telemetry.write_telemetry(data, "robot.json", tmp_path)
    rows = next(iter(telemetry.load_tracks(out).values()))
    assert rows[0]["schema"] == telemetry.SCHEMA
    assert rows[0]["torque_peak_nm"] == 3
    assert rows[0]["qp_active"] == 0 and rows[0]["force_n"] is None
    assert rows[0]["jacobian_condition"] is None
    summary = telemetry.window_summary(rows, 4)
    assert summary["samples"] == 5
    assert (summary["start_s"], summary["end_s"]) == (.2, .6)
    assert "force_n" not in summary["measured"]
    assert summary["measured"]["state_error"]["min"] == .12


def test_offline_model_yields_repeatable_measured_rule_summary(monkeypatch):
    frames = next(iter(telemetry.tracks(synthetic()).values()))

    def offline():
        raise llm_client.OllamaError("offline")

    monkeypatch.setattr(llm_client, "version", offline)
    response = telemetry.diagnose_window(frames, 4)
    assert response == telemetry.diagnose_window(frames, 4, use_ai=False)
    assert response["mode"] == "rules"
    assert response["diagnoses"][0]["id"] == "clearance"


def test_tutor_sends_only_the_local_window_and_restricts_citations(monkeypatch):
    frames = next(iter(telemetry.tracks(synthetic()).values()))
    monkeypatch.setattr(llm_client, "version", lambda: "0.40.19")

    def chat(messages, schema, settings, **kwargs):
        payload = json.loads(messages[1]["content"])
        allowed = schema["properties"]["focus"]["items"]["enum"]
        assert settings.model == "qwen3:8b"
        assert set(payload) == {"window", "verified_explanations"}
        assert payload["window"]["center_s"] == .4 and payload["window"]["samples"] == 5
        assert "force" not in allowed and "active" in allowed
        return {"focus": ["active"]}, {}

    monkeypatch.setattr(llm_client, "chat", chat)
    result = telemetry.diagnose_window(frames, 4)
    assert result["mode"] == "qwen3:8b"
    assert result["diagnoses"] == [{"id": "active", "text": "最多 6 条约束绑定。该数值表示优化解贴近约束边界。"}]


def test_v5_workspaces_use_new_tabs_and_present_a_trace(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from web import v5_panels

    monkeypatch.setattr(llm_client, "version", lambda: "0.40.19")
    monkeypatch.setattr(v5_panels, "ARTIFACTS", tmp_path)
    (tmp_path / "panda-sample.json").write_text(json.dumps(synthetic()), encoding="utf-8")
    app = AppTest.from_file("web/app.py", default_timeout=20).run()
    assert [tab.label for tab in app.tabs] == ["单轴滑台", "Panda 搬运"]
    app.radio(key="lab.workspace").set_value("V5 高级实验").run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["倒立摆 MPC 实验室", "黑匣子复盘与 AI 助教"]
    assert app.button(key="v5.blackbox.ai")
    app.button(key="v5.cartpole.run").click().run()
    assert not app.exception
    assert app.session_state["v5.cartpole.results"]["compare"]["runs"][1]["rail_violations"] == 0
