"""The Streamlit labeller, driven headless with streamlit.testing (synthetic articles only)."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from tests.gold_helpers import approved, unapproved
from typer.testing import CliRunner

from fearindex import cli
from fearindex.cli_gold import APP_PATH
from fearindex.gold import workspace
from fearindex.gold.labels import current, load_labels
from fearindex.gold_config import load_gold_config

TIMEOUT = 30
runner = CliRunner()


@pytest.fixture
def app(data_dir: Path, monkeypatch: pytest.MonkeyPatch):
    runner.invoke(cli.app, ["gold", "draw"])
    cfg = approved(load_gold_config())
    real = workspace.open_workspace
    monkeypatch.setattr(workspace, "open_workspace", lambda _c, _d, p: real(cfg, data_dir, p))
    st.cache_resource.clear()
    at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    yield at.run(), data_dir
    st.cache_resource.clear()


def labels_of(data_dir: Path):
    return current(load_labels(data_dir / "gold" / "labels_v1.jsonl"), "first")


def button(at: AppTest, key: str):
    """Label buttons carry the article id in their key (btn_fear_<id>); Back doesn't."""
    return next(b for b in at.button if b.key == key or b.key.startswith(f"{key}_"))


def new_session() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT).run()


def test_shows_an_article_without_date_or_model_scores(app) -> None:
    at, _ = app
    assert not at.exception
    assert at.markdown[0].value.startswith("### Synthetic headline")
    caption = at.caption[0].value
    assert "dev" in caption and "20" not in caption.split("·")[-1]  # no date shown
    assert "0 / 30" in at.get("progress")[0].proto.text


def test_click_saves_a_label_and_moves_on(app) -> None:
    at, data_dir = app
    first = at.markdown[0].value
    at.checkbox[0].check()
    at.text_input[0].input("slowdown framing")
    button(at, "btn_fear").click()
    at.run()
    saved = labels_of(data_dir)
    assert len(saved) == 1
    assert saved.loc[0, "stance"] == "fear" and bool(saved.loc[0, "unsure"])
    assert at.markdown[0].value != first
    assert "1 / 30" in at.get("progress")[0].proto.text


def test_note_quoting_the_article_is_refused(app) -> None:
    at, data_dir = app
    headline = at.markdown[0].value.removeprefix("### ")
    at.text_input[0].input(headline)
    button(at, "btn_not_relevant").click()
    at.run()
    assert "own words" in at.warning[0].value
    assert labels_of(data_dir).empty


def test_back_shows_the_last_label_for_correction(app) -> None:
    at, data_dir = app
    first = at.markdown[0].value
    button(at, "btn_no_fear").click()
    at.run()
    button(at, "btn_back").click()
    at.run()
    assert at.markdown[0].value == first
    assert "no_fear" in at.info[0].value
    button(at, "btn_neutral_mixed").click()
    at.run()
    assert labels_of(data_dir).loc[0, "stance"] == "neutral_mixed"


def test_unapproved_guide_stops_the_app(data_dir: Path, monkeypatch) -> None:
    real = workspace.open_workspace
    monkeypatch.setattr(
        workspace,
        "open_workspace",
        lambda _c, _d, p: real(unapproved(load_gold_config()), data_dir, p),
    )
    st.cache_resource.clear()
    at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT).run()
    assert "not approved" in at.error[0].value
    st.cache_resource.clear()


def test_lan_mode_needs_the_access_code(app, monkeypatch) -> None:
    monkeypatch.setenv("FEARINDEX_GOLD_CODE", "s3cret-code")
    st.cache_resource.clear()
    locked = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT).run()
    assert "Access code" in locked.error[0].value
    assert not locked.markdown  # no article shown
    opened = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT)
    opened.query_params["code"] = "s3cret-code"
    opened.run()
    assert opened.markdown[0].value.startswith("### Synthetic headline")


def test_stale_click_from_a_second_device_is_ignored(app) -> None:
    phone, data_dir = app
    pc = new_session()
    shown = phone.markdown[0].value
    assert pc.markdown[0].value == shown  # both devices show the same article
    button(pc, "btn_fear").click()
    pc.run()
    button(phone, "btn_no_fear").click()  # the phone still shows the article the PC labelled
    phone.run()
    saved = labels_of(data_dir)
    assert len(saved) == 1 and saved.loc[0, "stance"] == "fear"  # no blind label on the next one
    assert "already labelled" in phone.warning[0].value


def test_back_walks_back_and_restores_unsure_and_note(app) -> None:
    at, data_dir = app
    first = at.markdown[0].value
    at.checkbox[0].check()
    at.text_input[0].input("weak hiring framing")
    button(at, "btn_fear").click()
    at.run()
    first_id = labels_of(data_dir).loc[0, "article_id"]
    second = at.markdown[0].value
    button(at, "btn_not_relevant").click()
    at.run()
    button(at, "btn_back").click()
    at.run()
    assert at.markdown[0].value == second
    button(at, "btn_back").click()
    at.run()
    assert at.markdown[0].value == first  # a second Back goes one further
    assert at.checkbox[0].value is True
    assert at.text_input[0].value == "weak hiring framing"
    button(at, "btn_no_fear").click()  # correcting keeps the restored flag and note
    at.run()
    row = labels_of(data_dir).set_index("article_id").loc[first_id]
    assert row["stance"] == "no_fear" and bool(row["unsure"])
    assert row["note"] == "weak hiring framing"


def test_relabel_pass_is_blind_to_first_labels(app, monkeypatch) -> None:
    at, data_dir = app
    button(at, "btn_fear").click()
    at.run()
    first_id = labels_of(data_dir).loc[0, "article_id"]
    relabel = pd.DataFrame({"relabel_order": [1], "article_id": [first_id]})
    relabel.to_parquet(data_dir / "gold" / "relabel_v1.parquet")
    monkeypatch.setattr(sys, "argv", ["labeller_app.py", "--relabel"])
    monkeypatch.setattr(workspace, "now_utc", lambda: datetime.now(UTC) + timedelta(days=8))
    st.cache_resource.clear()
    blind = new_session()
    assert "relabel pass: 0 / 1" in blind.get("progress")[0].proto.text
    assert not blind.info  # the first-pass label is not shown
