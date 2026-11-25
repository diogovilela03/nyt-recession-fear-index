"""Gold labels, queues, agreement, workspace and CLI (synthetic texts only)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError
from tests.gold_helpers import approved, unapproved
from typer.testing import CliRunner

from fearindex import cli, cli_gold
from fearindex.gold import agreement as agr
from fearindex.gold import workspace as workspace_module
from fearindex.gold.labeller_access import ACCESS_CODE_ENV, access_allowed
from fearindex.gold.labels import (
    LabelError,
    LabelEvent,
    append_label,
    check_note,
    current,
    load_labels,
    quotes_article,
    torn_lines,
)
from fearindex.gold.queue import RelabelNotReady, relabel_opens_at, select_relabel
from fearindex.gold.workspace import WorkspaceError, open_workspace
from fearindex.gold_config import load_gold_config

T0 = datetime(2026, 11, 1, 12, tzinfo=UTC)


def ev(i: int, relevant: bool = True, stance: str | None = "fear", **kw) -> LabelEvent:
    base = dict(
        article_id=f"{i:016x}",
        pass_="first",
        relevant=relevant,
        stance=stance if relevant else None,
        guide_version="v1",
        annotator="human",
        labelled_at=T0 + timedelta(minutes=i),
    )
    return LabelEvent(**(base | kw))


# --- events and the log ---------------------------------------------------------------


def test_stance_required_iff_relevant() -> None:
    with pytest.raises(ValidationError):
        ev(1, relevant=True, stance=None)
    with pytest.raises(ValidationError):
        LabelEvent(**(ev(1).model_dump() | {"relevant": False}))
    with pytest.raises(ValidationError):
        ev(1, labelled_at=datetime(2026, 1, 1))  # naive timestamp
    with pytest.raises(ValidationError):
        ev(1, article_id="not-an-id")


def test_append_load_roundtrip_and_latest_wins(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_label(path, ev(1, stance="fear"))
    append_label(path, ev(2, relevant=False))
    append_label(path, ev(1, stance="no_fear", labelled_at=T0 + timedelta(hours=1)))
    labels = load_labels(path)
    assert len(labels) == 3  # nothing is overwritten
    now = current(labels, "first").set_index("article_id")
    assert now.loc[f"{1:016x}", "stance"] == "no_fear"
    assert current(labels, "relabel").empty


def test_corrupt_line_fails_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_label(path, ev(1))
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"article_id": "zz"}\n')
    with pytest.raises(LabelError, match="line 2"):
        load_labels(path)


def test_torn_last_line_is_skipped_and_the_next_append_stays_intact(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_label(path, ev(1))
    with path.open("ab") as fh:
        fh.write(b'{"article_id": "00000000000')  # crash mid-write: no newline
    assert len(load_labels(path)) == 1  # reader tolerates the unterminated tail
    append_label(path, ev(2))  # starts on a fresh line, so it is not glued to the fragment
    assert load_labels(path)["article_id"].tolist() == [f"{1:016x}", f"{2:016x}"]
    assert torn_lines(path) == 1


def test_latest_is_file_order_not_the_clock(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_label(path, ev(1, stance="fear", labelled_at=T0 + timedelta(hours=5)))
    append_label(path, ev(1, stance="no_fear", labelled_at=T0))  # clock stepped back
    assert current(load_labels(path), "first").loc[0, "stance"] == "no_fear"


def test_missing_log_is_empty(tmp_path: Path) -> None:
    assert load_labels(tmp_path / "none.jsonl").empty


def test_notes_that_quote_the_article_are_refused() -> None:
    text = "Factory output fell for a third month as orders dried up across the region."
    assert quotes_article("I think output fell for a third month as orders slowed", text, 6)
    assert not quotes_article("manufacturing weakening, framed as a warning", text, 6)
    with pytest.raises(LabelError, match="own words"):
        check_note("output fell for a third month as orders", text, 280, 6)
    with pytest.raises(LabelError, match="limit is 10"):
        check_note("a note that is far too long", text, 10, 6)
    assert check_note("  slowdown   framing ", text, 280, 6) == "slowdown framing"


# --- queues -------------------------------------------------------------------------------


def test_relabel_set_needs_enough_labels_and_opens_after_min_days() -> None:
    first = pd.DataFrame([ev(i).model_dump() for i in range(5)])
    with pytest.raises(RelabelNotReady, match="label 9 articles first"):
        select_relabel(first, n=9, seed=1)
    ids = [f"{i:016x}" for i in (0, 3)]
    assert relabel_opens_at(first, ids, min_days=7) == T0 + timedelta(days=7, minutes=3)


def test_relabel_set_is_random_and_fixed_by_the_seed() -> None:
    first = pd.DataFrame([ev(i).model_dump() for i in range(10)])
    chosen = select_relabel(first, n=4, seed=1)
    pd.testing.assert_frame_equal(chosen, select_relabel(first.iloc[::-1], n=4, seed=1))
    assert set(chosen["article_id"]) <= set(first["article_id"])
    assert sorted(chosen["relabel_order"]) == [1, 2, 3, 4]
    assert set(select_relabel(first, n=4, seed=2)["article_id"]) != set(chosen["article_id"])


# --- agreement ------------------------------------------------------------------------------


def test_cohen_kappa_known_cases() -> None:
    assert agr.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert agr.cohen_kappa(list("abc"), list("abc")) == pytest.approx(1.0)
    assert agr.cohen_kappa([1, 1], [1, 1]) is None
    assert agr.cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        agr.cohen_kappa([1], [1, 2])


def _frame(events: list[LabelEvent]) -> pd.DataFrame:
    return pd.DataFrame([e.model_dump() for e in events])


def test_agreement_views_and_disagreement_log() -> None:
    a = _frame([ev(1), ev(2, stance="no_fear"), ev(3, relevant=False), ev(4)])
    b = _frame([ev(1), ev(2, stance="fear"), ev(3, relevant=False), ev(4, relevant=False)])
    result = agr.agreement(a, b)
    assert result["n"] == 4 and result["stance_n"] == 2
    assert result["class_agreement"] == pytest.approx(0.5)
    log = agr.disagreements(a, b)
    assert log["article_id"].tolist() == [f"{2:016x}", f"{4:016x}"]
    assert set(log.columns) == {"article_id", "class_a", "class_b"}  # ids + labels only
    assert not agr.meets_target(result, 0.7, required_n=4)
    good = {"n": 50, "relevance_kappa": 0.8, "stance_kappa": 0.71}
    assert agr.meets_target(good, 0.7, required_n=50)
    assert not agr.meets_target(good | {"n": 10}, 0.7, required_n=50)  # pass not finished


# --- workspace and CLI ----------------------------------------------------------------------


runner = CliRunner()


def test_cli_draw_once_then_refuses(data_dir: Path) -> None:
    result = runner.invoke(cli.app, ["gold", "draw"])
    assert result.exit_code == 0, result.output
    draw = pd.read_parquet(data_dir / "gold" / "draw_v1.parquet")
    assert len(draw) == 40
    assert not {"headline", "abstract", "text"} & set(draw.columns)  # ids and design only
    assert json.loads((data_dir / "gold" / "draw_v1.json").read_text())["rows"] == 40
    again = runner.invoke(cli.app, ["gold", "draw"])
    assert again.exit_code == 1 and "never redone" in again.output


def test_workspace_records_clicks_and_blocks_quotes(data_dir: Path) -> None:
    runner.invoke(cli.app, ["gold", "draw"])
    cfg = approved(load_gold_config())
    ws = open_workspace(cfg, data_dir, "first")
    queue = ws.queue()
    assert len(queue) == 30
    ws.record(queue[0], "fear", unsure=True, note="slowdown framing")
    ws.record(queue[1], "not_relevant", unsure=False, note="")
    with pytest.raises(LabelError):
        ws.record(queue[2], "fear", False, ws.items.at[queue[2], "headline"])
    assert ws.queue()[0] == queue[2]
    saved = (data_dir / "gold" / "labels_v1.jsonl").read_text(encoding="utf-8")
    assert "Synthetic headline" not in saved  # no article text in the label log
    with pytest.raises(WorkspaceError, match="relabel-set"):
        open_workspace(cfg, data_dir, "relabel").queue()


def test_workspace_refuses_until_guide_is_approved(data_dir: Path) -> None:
    locked = unapproved(load_gold_config())
    with pytest.raises(WorkspaceError, match="not approved"):
        open_workspace(locked, data_dir, "first")
    with pytest.raises(WorkspaceError, match="gold draw"):
        open_workspace(approved(locked), data_dir, "first")


def test_cli_status_relabel_set_and_agreement(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(cli.app, ["gold", "draw"])
    status = runner.invoke(cli.app, ["gold", "status"])
    assert status.exit_code == 0 and "approved: True" in status.output
    ws = open_workspace(approved(load_gold_config()), data_dir, "first")
    for article_id in ws.queue()[:6]:
        ws.record(article_id, "fear", False, "")
    fixed = runner.invoke(cli.app, ["gold", "relabel-set"])  # the set can be fixed at once
    assert fixed.exit_code == 0 and "opens on" in fixed.output
    assert runner.invoke(cli.app, ["gold", "relabel-set"]).exit_code == 1  # fixed once
    relabel = open_workspace(approved(load_gold_config()), data_dir, "relabel")
    with pytest.raises(WorkspaceError, match="opens on"):  # ...but opens only after 7 days
        relabel.queue()
    later = datetime.now(UTC) + timedelta(days=8)
    monkeypatch.setattr(workspace_module, "now_utc", lambda: later)
    for article_id in relabel.queue():
        relabel.record(article_id, "fear", False, "")
    result = runner.invoke(cli.app, ["gold", "agreement"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["n"] == 5
    assert (data_dir / "gold" / "disagreements_v1.csv").exists()


def test_cli_status_without_draw_fails(data_dir: Path) -> None:
    assert runner.invoke(cli.app, ["gold", "status"]).exit_code == 1


def test_cli_label_starts_streamlit_on_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(
        cli_gold.subprocess, "call", lambda args, env: seen.append((args, env)) or 0
    )
    result = runner.invoke(cli.app, ["gold", "label", "--relabel"])
    assert result.exit_code == 0
    args, env = seen[0]
    assert "streamlit" in args and "--server.address=localhost" in args
    assert args[-1] == "--relabel"
    assert ACCESS_CODE_ENV not in env  # localhost: no code needed


def test_cli_label_lan_serves_on_the_network_with_a_fresh_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict] = []
    seen_args: list[list[str]] = []

    def fake_call(args: list[str], env: dict) -> int:
        seen.append(env)
        seen_args.append(args)
        return 0

    monkeypatch.setattr(cli_gold.subprocess, "call", fake_call)
    monkeypatch.setattr(cli_gold, "lan_ip", lambda: "192.168.1.20")
    first = runner.invoke(cli.app, ["gold", "label", "--lan"])
    runner.invoke(cli.app, ["gold", "label", "--lan"])
    code = seen[0][ACCESS_CODE_ENV]
    assert f"http://192.168.1.20:8501/?code={code}" in first.output
    assert "--server.address=0.0.0.0" not in " ".join(seen_args[0])  # LAN address only
    assert len(code) >= 12 and seen[1][ACCESS_CODE_ENV] != code  # new code every start


def test_access_code_check() -> None:
    assert access_allowed({}, None)  # localhost mode
    assert not access_allowed({ACCESS_CODE_ENV: "abc"}, None)
    assert not access_allowed({ACCESS_CODE_ENV: "abc"}, "abd")
    assert access_allowed({ACCESS_CODE_ENV: "abc"}, "abc")


def test_lan_ip_returns_an_ipv4_address() -> None:
    assert cli_gold.lan_ip().count(".") == 3
