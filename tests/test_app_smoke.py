"""Smoke test for the Streamlit UI: it renders, and asking a question answers."""
from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_without_an_exception():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "مساعد المستندات العربية"
    assert app.chat_input


def test_suggestion_button_answers_the_question():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception
    rendered = " ".join(element.value for element in app.markdown)
    assert "21" in rendered
    assert "الإجازة السنوية" in rendered
