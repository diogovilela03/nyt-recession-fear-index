"""Adjudication: queue, blind options, final gold labels, app view and CLI (synthetic data)."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from tests.gold_helpers import approved
from typer.testing import CliRunner

from fearindex import cli, cli_gold
from fearindex.gold import reference as ref
from fearindex.gold import workspace
from fearindex.gold.adjudication import blind_options, disagreement_queue
from fearindex.gold.labels import LabelEvent, current, final_labels, load_labels
from fearindex.gold.workspace import open_workspace
from fearindex.gold_config import load_gold_config

runner = CliRunner()
T0 = datetime(2026, 11, 20, 12, tzinfo=UTC)


def frame(pairs: dict[int, tuple[bool, str | None]], pass_: str = "first") -> pd.DataFrame:
    rows = [
        LabelEvent(
            article_id=f"{i:016x}",
            pass_=pass_,
            relevant=rel,
            stance=stance,
            guide_version="v1",
            annotator="human",
            labelled_at=T0,
        ).model_dump()
        | {"seq": i}
        for i, (rel, stance) in pairs.items()
    ]
    return pd.DataFrame(rows)


def test_queue_lists_disagreements_in_draw_order_minus_waiting() -> None:
    yours = frame({1: (True, "fear"), 2: (False, None), 3: (True, "no_fear"), 4: (False, None)})
    model = frame({1: (True, "fear"), 2: (True, "fear"), 3: (False, None), 4: (True, "no_fear")})
    order = pd.Series({f"{i:016x}": 10 - i for i in range(1, 5)})
    ids = disagreement_queue(yours, model, order, waiting={f"{3:016x}"})
    assert ids == [f"{4:016x}", f"{2:016x}"]  # 1 agrees, 3 waits for its blind re-label


def test_blind_options_are_stable_and_both_orders_occur() -> None:
    picks = [blind_options(f"{i:016x}", "mine", "model") for i in range(40)]
    assert picks == [blind_options(f"{i:016x}", "mine", "model") for i in range(40)]
    assert {p[0] for p in picks} == {"mine", "model"}


def test_final_labels_apply_adjudication_over_the_first_pass() -> None:
    labels = pd.concat(
        [
            frame({1: (True, "fear"), 2: (False, None)}),
            frame({1: (True, "no_fear")}, pass_="relabel"),  # re-labels never enter the gold set
            frame({2: (True, "neutral_mixed")}, pass_="adjudicate"),
        ],
        ignore_index=True,
    )
    gold = final_labels(labels).set_index("article_id")
    assert gold.loc[f"{1:016x}", "stance"] == "fear" and gold.loc[f"{1:016x}", "source"] == "first"
    assert gold.loc[f"{2:016x}", "stance"] == "neutral_mixed"
    assert gold.loc[f"{2:016x}", "source"] == "adjudicated"


# --- with a real workspace ------------------------------------------------------------------


@pytest.fixture
def adj(data_dir: Path, monkeypatch: pytest.MonkeyPatch):
    """6 first labels (all fear) and reference labels that disagree on 3 of them."""
    runner.invoke(cli.app, ["gold", "draw"])
    cfg = approved(load_gold_config())
    first = open_workspace(cfg, data_dir, "first")
    ids = first.queue()[:6]
    for a in ids:
        first.record(a, "fear", False, "")
    prompt = ref.load_prompt(cfg.reference)
    save = ref.save_reference(data_dir / "gold" / "reference_v1.jsonl")
    for i, a in enumerate(ids):
        relevant = i % 2 == 0  # ids 1, 3, 5 disagree (reference: not relevant)
        save(
            ref.ReferenceEvent(
                article_id=a,
                relevant=relevant,
                stance="fear" if relevant else None,
                model=cfg.reference.model,
                model_rev=cfg.reference.model_rev,
                provider=cfg.reference.provider,
                prompt_ver=prompt.version,
                prompt_sha=prompt.sha,
                labelled_at=T0,
            )
        )
    return cfg, data_dir, ids


def test_workspace_queue_waits_for_relabel_then_records_decisions(adj, monkeypatch) -> None:
    cfg, data_dir, ids = adj
    ws = open_workspace(cfg, data_dir, "adjudicate")
    assert ws.queue() == [ids[1], ids[3], ids[5]]
    relabel = pd.DataFrame({"relabel_order": [1], "article_id": [ids[3]]})
    relabel.to_parquet(data_dir / "gold" / "relabel_v1.parquet")
    assert ws.queue() == [ids[1], ids[5]]  # ids[3] waits for its blind re-label
    monkeypatch.setattr(workspace, "now_utc", lambda: datetime.now(UTC) + timedelta(days=8))
    open_workspace(cfg, data_dir, "relabel").record(ids[3], "fear", False, "")
    assert ws.queue() == [ids[1], ids[3], ids[5]]
    assert set(ws.options(ids[1])) == {"fear", "not_relevant"}
    ws.record(ids[1], "not_relevant", False, "reference right on relevance")
    gold = final_labels(load_labels(data_dir / "gold" / "labels_v1.jsonl")).set_index("article_id")
    assert gold.loc[ids[1], "source"] == "adjudicated" and not gold.loc[ids[1], "relevant"]
    assert len(gold) == 6


def test_app_adjudication_view_hides_who_said_what(adj, monkeypatch) -> None:
    cfg, data_dir, _ = adj
    real = workspace.open_workspace
    monkeypatch.setattr(workspace, "open_workspace", lambda _c, _d, p: real(cfg, data_dir, p))
    monkeypatch.setattr(sys, "argv", ["labeller_app.py", "--adjudicate"])
    st.cache_resource.clear()
    at = AppTest.from_file(str(cli_gold.APP_PATH), default_timeout=30).run()
    shown = " ".join(m.value for m in at.markdown)
    assert "Option A:" in shown and "Option B:" in shown
    assert "Relevant · fear" in shown and "Not relevant" in shown
    assert "yours" not in shown.lower() and "llama" not in shown.lower()
    assert "adjudicate pass: 0 / 3" in at.get("progress")[0].proto.text
    next(b for b in at.button if b.key.startswith("btn_no_fear_")).click()
    at.run()
    decided = current(load_labels(data_dir / "gold" / "labels_v1.jsonl"), "adjudicate")
    assert decided["stance"].tolist() == ["no_fear"]  # a third label is allowed
    st.cache_resource.clear()


def test_cli_label_adjudicate_flag(monkeypatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(cli_gold.subprocess, "call", lambda args, env: seen.append(args) or 0)
    assert runner.invoke(cli.app, ["gold", "label", "--adjudicate"]).exit_code == 0
    assert seen[0][-1] == "--adjudicate"
    both = runner.invoke(cli.app, ["gold", "label", "--relabel", "--adjudicate"])
    assert both.exit_code == 1 and "choose one" in both.output


def test_status_reports_the_gold_set(adj) -> None:
    result = runner.invoke(cli.app, ["gold", "status"])
    assert result.exit_code == 0 and "gold set" in result.output and "'first': 6" in result.output
