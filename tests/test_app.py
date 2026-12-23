"""The Streamlit app renders every event and checkpoint without an exception."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

if not list((ROOT / "predictions").glob("*/*/*.json")):
    pytest.skip("no predictions to show", allow_module_level=True)


LABELS = {"pre_weekend": "Before the weekend (Thursday)", "post_practice": "After practice (Friday)",
          "post_quali": "After qualifying (Saturday)"}


def test_every_event_and_checkpoint_renders():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    events = at.sidebar.selectbox[0].options
    for ev in events:
        at.sidebar.selectbox[0].select(ev).run()
        assert not at.exception, ev
        labels = at.sidebar.radio[0].options  # shown as labels; set_value takes the value
        for cp in [k for k, v in LABELS.items() if v in labels]:
            at.sidebar.radio[0].set_value(cp).run()
            assert not at.exception, (ev, cp)
            assert at.title[0].value.split(" ", 1)[1] in ev
