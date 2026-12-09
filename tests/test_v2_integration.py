from PIL import Image
from streamlit.testing.v1 import AppTest

from control_lab import llm_client
from control_lab.exporter import export_experiment
from control_lab.panda.advanced import run_cbf
from control_lab.single_axis import frequency_analysis


def test_v2_axis_and_panda_tab_modes(monkeypatch):
    monkeypatch.setattr(llm_client, "version", lambda: "0.40.19")
    app = AppTest.from_file("web/app.py", default_timeout=20).run()
    app.button(key="axis.frequency").click().run()
    assert not app.exception
    assert app.session_state.axis_frequency_result["phase_margin_deg"] > 0
    app.button(key="axis.noise").click().run()
    assert not app.exception
    assert len(app.session_state.axis_noise_result["runs"]) == 2
    mode = app.radio(key="panda.mode")
    assert mode.options == ["静态硬停", "动态 CBF 绕障", "末端柔顺阻抗"]
    mode.set_value("动态 CBF 绕障").run()
    assert not app.exception
    assert any(item.label == "往复速度 (m/s)" for item in app.number_input)
    app.radio(key="panda.mode").set_value("末端柔顺阻抗").run()
    assert not app.exception
    assert any(item.label == "脉冲外力 (N)" for item in app.number_input)


def test_frequency_report_includes_metrics_and_chart(tmp_path):
    path = export_experiment({"experiment": "axis-frequency", **frequency_analysis()}, tmp_path)
    assert path.is_file()
    assert "gain_margin_db" in path.read_text(encoding="utf-8")
    with Image.open(path.parent / "curves.png") as image:
        image.verify()


def test_cbf_report_has_real_offscreen_frames(tmp_path):
    path = export_experiment(run_cbf(), tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "MuJoCo 离屏渲染" in text and "min_accepted_clearance_m" in text
    animation = path.parent / "motion.gif"
    frames = sorted(path.parent.glob("frame-*.png"))
    if animation.is_file():
        with Image.open(animation) as image:
            assert image.n_frames >= 2
    else:
        assert len(frames) == 12
        with Image.open(frames[0]) as first, Image.open(frames[-1]) as last:
            assert first.size == last.size == (640, 360)
            assert first.tobytes() != last.tobytes()
