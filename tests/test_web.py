import pytest
from streamlit.testing.v1 import AppTest

from control_lab import llm_client
from web.app import status_text


def test_shared_model_and_offline_presets(monkeypatch):
    def offline():
        raise llm_client.OllamaError("offline")

    monkeypatch.setattr(llm_client, "version", offline)
    app = AppTest.from_file("web/app.py", default_timeout=20).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["单轴滑台", "Panda 搬运"]
    assert app.selectbox(key="model").value == "qwen3:8b"
    app.button(key="axis.run").click().run()
    assert len(app.dataframe) >= 1
    app.button(key="panda.preset").click().run()
    app.button(key="panda.run").click().run()
    assert not app.exception
    assert any(item.value == "搬运完成" for item in app.markdown)


@pytest.mark.parametrize(("status", "text"), [("running", "运行中"),
                                               ("paused", "保护暂停"),
                                               ("cancelled", "已取消")])
def test_status_mapping(status, text):
    assert status_text({"status": status}) == text
